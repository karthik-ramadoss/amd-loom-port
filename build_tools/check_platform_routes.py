# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Flag literal model geometry in Loom platform dispatch predicates."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

PLATFORMS = Path("lib/platforms")
SYMBOL = r"%[\w.$]+"
NUMBER = r"[0-9]+"
DECLARATION = re.compile(
    r"(?m)^(?:template|kernel|func|config)\.def\b[^\n]*?(@[\w.]+)\("
)
WHERE = re.compile(r"\bwhere\s*\[([^\]]*)\]")
PREDICATE = re.compile(
    rf"\b(eq|range)\s*\(\s*({SYMBOL})\s*,\s*({NUMBER})(?:\s*,\s*({NUMBER}))?\s*\)"
)
CONSTANT = re.compile(rf"({SYMBOL})\s*=\s*(?:index|scalar)\.constant\s+({NUMBER})\b")
COMPARE = re.compile(
    rf"\b(?:index\.cmp|scalar\.cmpi)\s+eq\s*,\s*({SYMBOL})\s*,\s*({SYMBOL})"
)
ALLOW = re.compile(r"//\s*loom-route-lint: allow\s+(.+?)\s+--\s+\S")


@dataclass
class Finding:
    line: int
    owner: str
    predicate: str

    @property
    def key(self):
        return self.owner, self.predicate


def suspicious(symbol, lower, upper):
    name = symbol[1:].split("$", 1)[0]
    if any(
        part in {"tile", "wave", "subgroup", "workgroup", "packet"}
        for part in name.lower().split("_")
    ):
        return False
    if re.fullmatch(
        r"[gudqkvow]b|(?:\w+_)?(?:bytes|byte_size|byte_count)", name.lower()
    ):
        return lower >= 4096 and (upper is None or upper == lower)
    experts = name in {"X", "expert_count", "experts", "n_experts", "num_experts"}
    geometry = (
        experts
        or name in {"C", "D", "E", "F", "H", "K", "N"}
        or re.fullmatch(
            r"(?:\w+_)?(?:width|height|hidden|hidden_size|capacity|rows|columns|ffn|vocabulary)",
            name,
        )
    )
    if not geometry:
        return False
    if upper is None:
        return lower >= (32 if experts else 512)
    if experts:
        return lower >= 32 and 0 <= upper - lower <= 128
    return 512 <= lower <= upper <= 32768 and upper <= lower * 3


def findings(source):
    lines = source.splitlines()
    # Mask comments and strings without moving source positions.
    masked = re.sub(r'//[^\n]*|"(?:\\.|[^"\\\n])*"', lambda m: " " * len(m[0]), source)
    definitions = list(DECLARATION.finditer(masked))
    for i, definition in enumerate(definitions):
        base = definition.start()
        end = definitions[i + 1].start() if i + 1 < len(definitions) else len(source)
        fragment = masked[base:end]
        candidates = []
        for where in WHERE.finditer(fragment):
            for match in PREDICATE.finditer(where[1]):
                op, symbol, lo, hi = match.groups()
                if (op == "eq") == (hi is None):
                    candidates.append(
                        (
                            where.start(1) + match.start(),
                            op,
                            symbol,
                            int(lo),
                            int(hi) if hi else None,
                        )
                    )
        constants = {m[1]: int(m[2]) for m in CONSTANT.finditer(fragment)}
        for match in COMPARE.finditer(fragment):
            for value, literal in (match.groups(), match.groups()[::-1]):
                if value not in constants and literal in constants:
                    candidates.append(
                        (match.start(), "eq", value, constants[literal], None)
                    )
        for at, op, symbol, lo, hi in sorted(candidates):
            if suspicious(symbol, lo, hi):
                suffix = f", {hi}" if hi is not None else ""
                predicate = f"{op}({symbol}, {lo}{suffix})"
                line = source.count("\n", 0, base + at) + 1
                allow = ALLOW.search(lines[line - 1])
                if not allow or allow[1] != predicate:
                    yield Finding(line, definition[1], predicate)


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--staged", type=Path, help="materialized Git index")
    parser.add_argument("--base", help="compare new findings against this revision")
    args = parser.parse_args()
    if bool(args.staged) != bool(args.base):
        parser.error("--staged and --base must be supplied together")
    scan = args.staged or args.root
    changed = (
        (
            Path(path)
            for path in git(
                args.root, "diff", "--cached", "--name-only", "-z", "--", str(PLATFORMS)
            ).split("\0")
            if path
        )
        if args.staged
        else (path.relative_to(scan) for path in (scan / PLATFORMS).rglob("*.loom"))
    )
    failed = False
    for path in sorted(changed):
        filename = scan / path
        if path.suffix != ".loom" or "testing" in path.parts or not filename.is_file():
            continue
        old = Counter()
        if args.base:
            revision_path = f"{args.base}:{path.as_posix()}"
            exists = subprocess.run(
                ["git", "-C", str(args.root), "cat-file", "-e", revision_path],
                capture_output=True,
            )
            if exists.returncode == 0:
                old.update(
                    f.key for f in findings(git(args.root, "show", revision_path))
                )
        for item in findings(filename.read_text(encoding="utf-8")):
            if old[item.key]:
                old[item.key] -= 1
                continue
            failed = True
            print(
                f"{path}:{item.line}: {item.owner}: suspicious route {item.predicate}"
            )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
