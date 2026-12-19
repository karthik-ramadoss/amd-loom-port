# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Generated epoch ABI, guarded state capture and native timing fixtures."""

import ast
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from statistics import median

if __package__:
    from .packs import require
else:
    from packs import require

SPIRV_OFFLINE_TARGET = "spirv:vulkan1.3+bda+subgroup32+reductions+hal"
GIB = 1024**3
MUTABLE = (1, 4, 6)
PACKET = (2, 3, 5)
ROOT = "model_bench.sequence"
BENCHMARK = "model_bench.full"


def kernel_journal(*arguments):
    result = subprocess.run(
        ["journalctl", "--dmesg", "--no-pager", "--output=cat", *arguments],
        capture_output=True,
        text=True,
        timeout=10,
    )
    require(
        result.returncode == 0, f"Cannot read kernel journal: {result.stderr.strip()}"
    )
    return result.stdout


def amdgpu_reset(message):
    return (
        re.search(
            r"amdgpu.*(?:ring .*?(?:timeout|timed out)|GPU reset)",
            message,
            re.IGNORECASE,
        )
        is not None
    )


def header(length):
    text = repr({"descr": "|i1", "fortran_order": False, "shape": (length,)})
    text += " " * ((64 - (10 + len(text) + 1) % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode()


def save(path, data):
    with Path(path).open("xb") as f:
        f.write(header(len(data)))
        f.write(data)


def npy_length(path):
    with Path(path).open("rb") as f:
        if f.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError("Expected byte NPY v1")
        meta = ast.literal_eval(f.read(int.from_bytes(f.read(2), "little")).decode())
        if meta["descr"] != "|i1" or meta["fortran_order"] or len(meta["shape"]) != 1:
            raise ValueError("Expected dense rank-one i8 NPY")
        length = meta["shape"][0]
        if Path(path).stat().st_size != f.tell() + length:
            raise ValueError("NPY length mismatch")
        return length


def load(path):
    with Path(path).open("rb") as f:
        if f.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError("Expected native rank-one byte NPY v1")
        meta = ast.literal_eval(f.read(int.from_bytes(f.read(2), "little")).decode())
        if meta["descr"] != "|i1" or meta["fortran_order"] or len(meta["shape"]) != 1:
            raise ValueError("Expected dense i8 NPY")
        data = f.read()
    if len(data) != meta["shape"][0]:
        raise ValueError("NPY length mismatch")
    return data


def facts(path):
    text = Path(path).read_text()
    return {
        key: int(value)
        for key, value in re.findall(
            r"config.def @([\w.]+) = (-?\d+) : (?:index|offset|i32)", text
        )
    }


def metadata(l, rows, position, selected=True):
    data = bytearray([79]) * l["sizes"][1]
    struct.pack_into(
        "<8i",
        data,
        0,
        rows,
        1,
        int(selected),
        rows,
        position,
        0,
        0,
        0 if selected else -1,
    )
    for offset, value in (
        (1292, rows - 1),
        (1320, 0),
        (1548, 0),
        (1552, 0),
        (2060, l["eos"]),
    ):
        struct.pack_into("<i", data, offset, value)
    return data


COPY = """
kernel.def @model_bench.copy(%length0:index) {
  %length = index.assume %length0 [range(%length0, 1, 2147483647)] : index
  %lanes = index.constant 256 : index
  %one = index.constant 1 : index
  %bias = index.constant 255 : index
  %rounded = index.add %length,%bias : index
  %groups = index.div %rounded,%lanes : index
  kernel.launch.config workgroups(%groups,%one,%one) workgroup_size(%lanes,%one,%one) : index
} launch(%length1:index,%source_offset:offset,%target_offset:offset,%source:buffer,%target:buffer) {
  %length = index.assume %length1 [range(%length1, 1, 2147483647)] : index
  %group = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %lanes2 = index.constant 256 : index
  %base = index.mul %group,%lanes2 : index
  %i = index.add %base,%lane : index
  %valid = index.cmp ult, %i, %length : index
  scf.if %valid {
    %src = buffer.view %source[%source_offset] : buffer -> view<[%length]xi8>
    %dst = buffer.view %target[%target_offset] : buffer -> view<[%length]xi8>
    %v = view.load %src[%i] : view<[%length]xi8> -> i8
    view.store %v,%dst[%i] : i8,view<[%length]xi8>
  }
  kernel.return
}
"""
TRACE = """() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one,%one,%one) workgroup_size(%one,%one,%one) : index
} launch(%capacity0:index,%slot:index,%input_index:index,%ids:buffer,%output:buffer,%trace:buffer) {
  %capacity = index.assume %capacity0 [range(%capacity0, 1, 8192)] : index
  %z = index.constant 0 : offset
  %idsv = buffer.view %ids[%z] : buffer -> view<128xi32>
  %outv = buffer.view %output[%z] : buffer -> view<16xi32>
  %tv = buffer.view %trace[%z] : buffer -> view<[%capacity]xi32>
  %in = view.load %idsv[%input_index] : view<128xi32> -> i32
  %out = view.load %outv[0] : view<16xi32> -> i32
  %two = index.constant 2 : index
  %oneidx = index.constant 1 : index
  %i = index.mul %slot,%two : index
  %j = index.add %i,%oneidx : index
  view.store %in,%tv[%i] : i32,view<[%capacity]xi32>
  view.store %out,%tv[%j] : i32,view<[%capacity]xi32>
  kernel.return
}
"""


def initial_buffer(path, length, first, last):
    """Write a sparse zero-filled arena with guards at both ends."""
    with path.open("xb") as stream:
        npy_header = header(length)
        stream.write(npy_header)
        stream.write(first)
        stream.seek(len(npy_header) + length - len(last))
        stream.write(last)


def epoch_roots(path, *, prefix=None):
    declarations = {}
    pattern = (
        r"^command\.def [^@\n]*@(generated\.[\w.-]+_epoch)\(\) launch\(([^\n]*)\) \{"
    )
    for name, arguments in re.findall(pattern, path.read_text(), flags=re.MULTILINE):
        types = [part.rsplit(":", 1)[-1].strip() for part in arguments.split(",")]
        declarations[name] = types
    candidates = [
        (name.removesuffix("_decode_epoch") + "_epoch", name)
        for name in declarations
        if name.endswith("_decode_epoch")
    ]
    pairs = [
        (prefill, decode)
        for prefill, decode in candidates
        if declarations.get(prefill) == declarations[decode] == ["buffer"] * 7
        and (prefix is None or prefill == f"generated.{prefix}_epoch")
    ]
    if len(pairs) != 1:
        raise ValueError(
            "Expected one generated seven-buffer prefill/decode epoch pair; "
            f"found {len(pairs)} among {sorted(declarations)}"
        )
    return dict(zip(("prefill", "decode"), pairs[0], strict=True))


def generated_layout(path, context, chunk):
    fields = {
        (
            key.replace("loom_port.", "loomify.", 1)
            if key.startswith("loom_port.")
            else key
        ): value
        for key, value in facts(path).items()
    }
    get = fields.__getitem__
    if (
        get("loomify.attention.cache_capacity"),
        get("loomify.attention.pool_capacity"),
        get("loomify.serving.token_capacity"),
    ) != (context, context, chunk):
        raise ValueError("Generated fixed storage geometry differs from recipe")
    base = get("loomify.attention.cache_base")
    map_origin = get("loomify.attention.map_origin")
    state_length = fields.get("loomify.serving.recurrent_bytes", 0)
    state_begin = (
        fields.get(
            "loomify.shortconv.history_base",
            fields.get("loomify.serving.recurrent_origin", base),
        )
        if state_length > 4 or "loomify.shortconv.history_base" in fields
        else base
    )
    if not 0 <= state_begin <= base or (
        state_length > 4 and state_begin + state_length > base
    ):
        raise ValueError("Generated recurrent state exceeds the private arena")

    def geometry(suffix):
        values = {value for key, value in fields.items() if key.endswith(suffix)}
        if len(values) > 1:
            raise ValueError(
                f"Ambiguous emitted geometry for {suffix}: {sorted(values)}"
            )
        return next(iter(values), None)

    # An explicit arena covers padded/hybrid per-layer layouts. Otherwise the
    # exported KV stride or the ordinary attention plane geometry owns sizing.
    padded = geometry(".model.cache_bytes")
    kv_stride = geometry(".model.target_kv_token_bytes")
    if padded is not None:
        arena = padded
    elif kv_stride is not None:
        arena = base + context * kv_stride
    else:
        # Ordinary preparation allocates physical state slots. A repeated
        # layer can share weights while owning separate KV planes per visit.
        layers = fields.get("loomify.serving.layer_count")
        kv_size = fields.get("loomify.serving.kv_size")
        if layers is None or kv_size is None:
            raise ValueError("Generated metadata omits serving KV geometry")
        arena = base + context * 4 * layers * kv_size
    residual_capacity = geometry(".model.hidden_capacity_bytes")
    mapped_recurrent = "qwen.model.gdn_recurrent_bytes" in fields or (
        kv_stride is not None and residual_capacity is not None and state_length > 4
    )
    if arena < base or map_origin < 32:
        raise ValueError("Generated KV arena or page-map geometry is incompatible")
    return {
        "context": context,
        "prefill": chunk,
        "vocabulary": get("loomify.model.vocabulary_size"),
        "eos": 0 if mapped_recurrent else get("loomify.publication.terminal_id"),
        "terminal": [
            get(f"loomify.publication.stop_{i}")
            for i in range(get("loomify.publication.stop_count"))
        ],
        "state_begin": state_begin,
        "kv_begin": base,
        "recurrent": state_begin < base,
        "mapped_recurrent": mapped_recurrent,
        "map_origin": map_origin,
        "sizes": (
            max(chunk * get("loomify.model.hidden_size") * 4, residual_capacity or 0)
            + 256,
            (4192 if mapped_recurrent else 2064) + 64,
            map_origin + 4 * (context // 64) + 64,
            arena + 256,
            4 * chunk + 64,
            80,
        ),
    }


def fixture(
    root,
    paths,
    output,
    benchmark=None,
    readonly=(0, 3, 7, 8),
    declare_target=True,
    expected_outputs=None,
):
    sizes = [npy_length(p) for p in paths]
    declarations = ",".join(f"%a{i}:buffer" for i in range(len(paths)))
    types = ",".join(f"tensor<{n}xi8>" for n in sizes)
    text = f"command.decl @{root}() launch({declarations})\n" if declare_target else ""
    text += f"func.def @model_bench.noop({declarations}) {{ func.return }}\ncheck.scenario @model_bench.scenario {{\n check.trial[1](%trial:index,%entropy:check.entropy) {{\n"
    for i, (p, n) in enumerate(zip(paths, sizes)):
        text += f"  %a{i} = check.file.read.npy path({json.dumps(str(Path(p).resolve()))}) : tensor<{n}xi8>\n"
    for i, path in (expected_outputs or {}).items():
        if (
            type(i) is not int
            or not 0 <= i < len(paths)
            or npy_length(path) != sizes[i]
        ):
            raise ValueError("Expected-output buffer shape mismatch")
        text += f"  %gold{i} = check.file.read.npy path({json.dumps(str(Path(path).resolve()))}) : tensor<{sizes[i]}xi8>\n"
    text += f'  check.compare<@{root},@model_bench.noop>({",".join(f"%a{i}" for i in range(len(paths)))}) : ({types}) -> () {{\n'
    for i in readonly:
        if i < len(paths):
            text += f"   check.expect.bitwise actual(%a{i}) expected(%a{i}) : tensor<{sizes[i]}xi8>\n"
    for i in expected_outputs or {}:
        text += f"   check.expect.bitwise actual(%a{i}) expected(%gold{i}) : tensor<{sizes[i]}xi8>\n"
    text += "  }\n }\n check.return\n}\n"
    if benchmark:
        text += f"check.benchmark<@model_bench.scenario> @{benchmark}\n"
    Path(output).write_text(text)


def pack_bank(table, gguf, output, length):
    """Copy actual reflected GGUF byte ranges with bounded host working memory."""
    rows = []
    keys = set()
    ranges = []
    size = Path(gguf).stat().st_size
    for line in Path(table).read_text().splitlines():
        key, offset, count, root, source = line.split("\t")
        offset, count, root, source = map(int, (offset, count, root, source))
        require(
            key not in keys
            and root == 0
            and count > 0
            and offset >= 0
            and source >= 0
            and offset + count <= length
            and source + count <= size,
            "Invalid reflected tensor range",
        )
        keys.add(key)
        ranges.append((offset, offset + count))
        rows.append((offset, count, source))
    require(rows, "Empty parameter bank")
    ordered = sorted(ranges)
    require(
        all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])),
        "Overlapping reflected named tensors",
    )
    with Path(output).open("xb") as target, Path(gguf).open("rb") as original:
        npy_header = header(length)
        target.write(npy_header)
        target.truncate(len(npy_header) + length)
        for offset, count, source in rows:
            target.seek(len(npy_header) + offset)
            original.seek(source)
            while count:
                data = original.read(min(count, 1024 * 1024))
                require(data, "Short GGUF tensor read")
                target.write(data)
                count -= len(data)


# Use the same byte range grid as the copy kernel, without reading the source.
POISON = COPY.replace("@model_bench.copy(", "@model_bench.poison(").replace(
    "%v = view.load %src[%i] : view<[%length]xi8> -> i8",
    "%v = scalar.constant -91 : i8",
)


def stage_packets(path, packets, dependent=False):
    sizes = tuple(map(len, packets[0]))
    data = bytearray()
    for index, packet in enumerate(packets):
        require(tuple(map(len, packet)) == sizes, "Packet geometry changed")
        metadata, origins, tokens = packet
        data.extend(metadata)
        data.extend(origins)
        data.extend(b"\xff" * 4 + tokens[4:] if dependent and index else tokens)
    save(path, data)
    return sizes


def sequence_source(
    root,
    sizes,
    packet_sizes,
    steps,
    width,
    decode,
    *,
    trace=False,
    poison=False,
    selected=None,
):
    """Stage step packets and carry feedback. Restores are only used for proofs."""
    declaration = ",".join(f"%a{i}:buffer" for i in range(7))
    args = ",".join(f"%a{i}:buffer" for i in range(10))
    operands = ",".join(f"%a{i}" for i in range(7))
    types = ",".join(["buffer"] * 7)
    lines = [f"command.decl @{root}() launch({declaration})", COPY]
    if poison:
        lines.append(POISON)
    if trace:
        lines.append(
            ("kernel.def @model_bench.trace" + TRACE).replace("128xi32", f"{width}xi32")
        )
    lines.append(f"command.def public @{ROOT}() launch({args}) {{")
    current = 0

    def constant(value, kind):
        nonlocal current
        current += 1
        ref = f"%c{current}"
        lines.append(f"  {ref} = index.constant {value} : {kind}")
        return ref

    def copy(source, target, length, at=0, kernel="copy"):
        for offset in range(0, length, GIB):
            count = constant(min(GIB, length - offset), "index")
            left = constant(at + offset, "offset")
            right = constant(offset, "offset")
            lines.append(
                f"  kernel.launch @model_bench.{kernel}[{count}]({count},{left},{right},%a{source},%a{target}) : [index](index,offset,offset,buffer,buffer)"
            )

    if poison:
        for index in MUTABLE:
            copy(index, index, sizes[index - 1], kernel="poison")
    offset = 0
    for index, size in enumerate(sizes, 1):
        copy(7, index, size, offset)
        offset += size
    offset = 0
    for step in range(steps):
        for index, size in zip(PACKET, packet_sizes, strict=True):
            copy(8, index, size, offset)
            offset += size
        if decode and step:
            copy(6, 5, 4)
        lines.append(f"  command.launch @{root}({operands}) : ({types})")
        if trace:
            capacity = constant(2 * steps, "index")
            slot = constant(step, "index")
            token_index = constant(0 if decode else (selected or width) - 1, "index")
            lines.append(
                f"  kernel.launch @model_bench.trace({capacity},{slot},{token_index},%a5,%a6,%a9) : (index,index,index,buffer,buffer,buffer)"
            )
    lines.extend(("  command.return", "}"))
    return "\n".join(lines) + "\n"


def available_memory():
    fields = Path("/proc/meminfo").read_text().splitlines()
    host = next(
        int(line.split()[1]) * 1024
        for line in fields
        if line.startswith("MemAvailable:")
    )
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            group = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
            for directory in (group, *group.parents):
                limit = directory / "memory.max"
                if limit.is_file() and (maximum := limit.read_text().strip()) != "max":
                    used = int((directory / "memory.current").read_text())
                    memory = dict(
                        line.split()
                        for line in (directory / "memory.stat").read_text().splitlines()
                    )
                    used = max(0, used - int(memory.get("inactive_file", 0)))
                    host = min(host, max(0, int(maximum) - used))
    return host


def binding_ring(bank, state, host, device=None):
    """Cap weights/staging residency conservatively; unknown device uses one set."""
    if bank > 10 * GIB or device is None:
        return 1
    return 3 if 6 * bank + 12 * state + 2 * GIB <= min(host, device) else 1


def _reserve(directory, count):
    require(
        shutil.disk_usage(directory).free >= count + GIB,
        f"Insufficient disk space under {directory} for {count} staging bytes",
    )


def _snapshot(path, inputs):
    lengths = [npy_length(source) for source in inputs]
    _reserve(
        path.parent,
        sum(
            min(n, source.stat().st_blocks * 512 + 8192)
            for n, source in zip(lengths, inputs, strict=True)
        ),
    )
    with path.open("xb") as out:
        out.write(header(sum(lengths)))
        for source, length in zip(inputs, lengths, strict=True):
            with source.open("rb") as stream:
                stream.seek(8)
                stream.seek(10 + int.from_bytes(stream.read(2), "little"))
                remaining = length
                while remaining:
                    chunk = stream.read(min(1024**2, remaining))
                    require(chunk, f"Short state snapshot: {source}")
                    if chunk.count(0) != len(chunk):
                        out.write(chunk)
                    else:
                        out.seek(len(chunk), os.SEEK_CUR)
                    remaining -= len(chunk)
        out.truncate(out.tell())


def _run(command, directory, label, env=None):
    with (
        (directory / f"{label}.stdout").open("wb") as out,
        (directory / f"{label}.stderr").open("wb") as err,
    ):
        process = subprocess.Popen(
            list(map(str, command)),
            cwd=directory,
            env={**(os.environ if env is None else env), "TMPDIR": str(directory)},
            stdout=out,
            stderr=err,
        )
        try:
            status = process.wait(timeout=600)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if status:
        error = (directory / f"{label}.stderr").read_text(errors="replace")[-4000:]
        raise ValueError(f"{label} exited {status}: {error.strip()}")
    return directory / f"{label}.stdout"


class NativeModel:
    """One generated model export with reusable prefix checkpoints."""

    def __init__(self, opts, gguf, directory, context, *, transform_export=None):
        self.opts, self.directory = opts, directory
        self.chunk = opts.prefill_capacity
        self.device = [f"--device={opts.device}"]
        # The generic offline SPIR-V profile is sufficient for reflection.
        # Baking it into runtime products would erase live cooperative rows.
        self.link_target = opts.target
        if opts.device.split(":")[0] == "vulkan":
            self.device.append("--vulkan_validation_layers=false")
            self.link_target = getattr(opts, "runtime_target", None)
        if self.link_target:
            self.device.append(f"--target={self.link_target}")
        self.roots, self.modules, self.banks, self.requirements = {}, {}, {}, {}
        module = directory / "model.loombc"
        config = directory / "config"
        self.run(
            [
                opts.loom_port,
                f"--gguf={gguf}",
                f"--platform={opts.platform}",
                f"--context-capacity={context}",
                f"--prefill-capacity={self.chunk}",
                "--format=bc",
                f"--output={module}",
                f"--configuration-output={config}",
            ],
            directory,
            "export",
        )
        if transform_export:
            module = transform_export(self, config / "numeric.loom")
        source = directory / "model.loom"
        self.merge(module, source, directory, "inspect")
        self.roots = epoch_roots(source)
        self.layout = generated_layout(config / "numeric.loom", context, self.chunk)
        banks = {}
        for phase, root in self.roots.items():
            product = directory / f"{phase}.loombc"
            self.link(module, root, product, directory, phase)
            table, length, transient, _ = self.reflect(
                root, product, directory, phase, gguf
            )
            key = length, table.read_bytes()
            if key not in banks:
                _reserve(directory, length)
                self.admit(length, sum(self.layout["sizes"]) + transient)
                bank = directory / f"{phase}-bank.npy"
                pack_bank(table, gguf, bank, length)
                banks[key] = bank
            self.modules[phase], self.banks[phase] = product, banks[key]
            self.requirements[phase] = transient
        size = self.layout["sizes"]
        initial = [
            self.banks["prefill"],
            *(directory / f"input-{i}.npy" for i in range(1, 7)),
        ]
        self.guards = {
            1: struct.pack("<f", -31.0) * 64,
            4: b"[" * 256,
            6: struct.pack("<16i", *(-99 - 7 * i for i in range(4, 20))),
        }
        initial_buffer(initial[1], size[0], b"", self.guards[1])
        initial_buffer(
            initial[4], size[3], b"[" * self.layout["state_begin"], self.guards[4]
        )
        save(initial[6], struct.pack("<20i", *(-99 - 7 * i for i in range(20))))
        for i, data in zip(PACKET, self.packet([0] * self.chunk, 0), strict=True):
            save(initial[i], data)
        self.prefixes = {0: initial}
        self.oracle_sources = {}

    @staticmethod
    def run(command, directory, label, env=None):
        return _run(command, directory, label, env)

    def run_device(self, command, directory, label):
        if not getattr(self.opts, "check_amdgpu_resets", False):
            return self.run(command, directory, label)
        cursor = re.search(
            r"^-- cursor: (.+)$", kernel_journal("--lines=1", "--show-cursor"), re.M
        )
        require(cursor, "Cannot establish a kernel journal cursor")
        output = self.run(command, directory, label)
        for message in kernel_journal(f"--after-cursor={cursor[1]}").splitlines():
            if amdgpu_reset(message):
                raise ValueError(f"VK_ERROR_DEVICE_LOST: {message}; sample discarded")
        return output

    def admit(self, bank, state, rings=1):
        required = rings * (2 * bank + 4 * state) + 2 * GIB
        require(
            required <= available_memory(),
            f"Insufficient memory for {rings} binding set(s), need {required} bytes",
        )
        if self.opts.device_memory_gib is not None:
            require(
                rings * (bank + 2 * state) <= self.opts.device_memory_gib * GIB,
                "Weights and state exceed declared device memory budget",
            )

    def merge(self, source, output, directory, label):
        sources = source if isinstance(source, list) else [source]
        self.run(
            [
                self.opts.loom_link,
                "--mode=merge",
                "--to=bc" if output.suffix == ".loombc" else "--to=text",
                f"--output={output}",
                *sources,
            ],
            directory,
            label,
        )

    def link(self, library, root, output, directory, label, source=None):
        parts = [library] if source is None else [source, f"--library={library}"]
        self.run(
            [
                self.opts.loom_link,
                "--mode=link",
                "--to=bc",
                *([f"--target={self.link_target}"] if self.link_target else []),
                f"--root=@{root}",
                f"--output={output}",
                *parts,
            ],
            directory,
            label,
        )

    def reflect(self, root, module, directory, label, gguf=None):
        env = dict(
            os.environ,
            PARAMETER_TARGET=self.opts.target,
            PARAMETER_EXECUTION_UNITS=str(self.opts.execution_units),
        )
        env.pop("VERIFY_PACKED_NPY", None)
        env.pop("PARAMETER_GGUF", None)
        if gguf is not None:
            env["PARAMETER_GGUF"] = str(gguf)
        table = self.run(
            [self.opts.reflect_parameters, root, module],
            directory,
            f"reflect-{label}",
            env,
        )
        detail = (directory / f"reflect-{label}.stderr").read_text()
        lengths = re.findall(
            r"^ROOT 0 length=(\d+) alignment=\d+$", detail, re.MULTILINE
        )
        transient = re.search(
            r"^TRANSIENT length=(\d+) alignment=\d+ fixed_buffers=1"
            r"(?: launch_count_binding=4294967295)?$",
            detail,
            re.MULTILINE,
        )
        dispatches = re.search(
            r"^COMMANDS total=\d+ dispatches=(\d+)$", detail, re.MULTILINE
        )
        require(
            (gguf is None or len(lengths) == 1) and transient and dispatches,
            f"Unsupported native requirements for {root}: {detail.strip()}",
        )
        return (
            table,
            int(lengths[0]) if lengths else 0,
            int(transient[1]),
            int(dispatches[1]),
        )

    def packet(self, ids, position):
        layout = self.layout
        origins = bytearray([83]) * layout["sizes"][2]
        base = layout["state_begin"]
        struct.pack_into(
            "<4q",
            origins,
            0,
            base,
            base,
            layout["kv_begin"],
            0 if layout["mapped_recurrent"] else 11,
        )
        pages = layout["context"] // 64
        struct.pack_into(f"<{pages}i", origins, layout["map_origin"], *range(pages))
        tokens = struct.pack(f"<{len(ids)}i", *ids)
        fill = b"\0" if layout["recurrent"] else b"\xff"
        return (
            metadata(layout, len(ids), position),
            origins,
            tokens + fill * (4 * (self.chunk - len(ids))) + b"G" * 64,
        )

    def check(self, module, root, inputs, directory, *, expected=None, outputs=()):
        directory.mkdir()
        subject = directory / "test.loom"
        fixture(root, inputs, subject, readonly=(), expected_outputs=expected)
        if outputs:
            _reserve(directory, 2 * sum(npy_length(inputs[i]) for i in outputs))
            text = subject.read_text()
            marker = "  }\n }\n check.return"
            require(text.count(marker) == 1, "Unexpected capture fixture schema")
            writes = "".join(
                f'   check.file.write.npy value(%a{i}) path("arg{i}.npy") mode(always) : tensor<{npy_length(inputs[i])}xi8>\n'
                for i in outputs
            )
            subject.write_text(text.replace(marker, writes + marker))
        bank = npy_length(inputs[0])
        self.admit(bank, sum(npy_length(path) for path in inputs[1:]))
        log = self.run_device(
            [
                self.opts.loom_test,
                subject,
                f"--library={module}",
                "--case=@model_bench.scenario",
                *self.device,
                f"--file-output-root={directory / 'capture'}",
            ],
            directory,
            "check",
        )
        report = json.loads(log.read_text())
        require(
            report["trial_count"] == 1
            and report["trials"][0]["passed"]
            and not any(
                report[k]
                for k in (
                    "failed_trial_count",
                    "skipped_scenario_count",
                    "planning_issue_count",
                )
            ),
            "Native correctness proof failed",
        )
        if not outputs:
            return report
        (actual,) = (directory / "capture").glob("*/configuration-0/trial-0-0/actual")
        shutil.rmtree(actual.parent / "expected", ignore_errors=True)
        result = {i: actual / f"arg{i}.npy" for i in outputs}
        for i, path in result.items():
            require(npy_length(path) == npy_length(inputs[i]), "Capture extent changed")
            if i in self.guards:
                guard = self.guards[i]
                with path.open("rb") as stream:
                    stream.seek(-len(guard), os.SEEK_END)
                    require(stream.read() == guard, f"Guard clobber in binding {i}")
            if path.stat().st_blocks * 512 > 256 * 1024**2:
                subprocess.run(
                    ["fallocate", "--dig-holes", path], check=True, timeout=180
                )
        return result

    def prefill(self, previous, ids, position, directory):
        directory.mkdir()
        inputs = [self.banks["prefill"], *previous[1:]]
        for index, data in zip(PACKET, self.packet(ids, position), strict=True):
            inputs[index] = directory / f"input-{index}.npy"
            save(inputs[index], data)
        result = self.check(
            self.modules["prefill"],
            self.roots["prefill"],
            inputs,
            directory / "oracle",
            outputs=MUTABLE,
        )
        after = inputs.copy()
        for i, path in result.items():
            after[i] = path
        return inputs, after

    def prefix(self, ids, position):
        at = max(x for x in self.prefixes if x <= position)
        state = self.prefixes[at]
        previous = None
        while at < position:
            folder = self.directory / f"prefix-{position}-at-{at}"
            _, state = self.prefill(
                state, ids[at : min(at + self.chunk, position)], at, folder
            )
            if previous is not None:
                shutil.rmtree(previous)
            previous = folder
            at += self.chunk
        self.prefixes[position] = state
        return state

    @staticmethod
    def token(state):
        return struct.unpack("<i", load(state[6])[:4])[0]

    def wrapper(
        self,
        phase,
        directory,
        packet_sizes,
        steps,
        *,
        trace=False,
        sizes=(),
        poison=False,
        selected=None,
    ):
        source, product = directory / "wrapper.loom", directory / "wrapper.loombc"
        source.write_text(
            sequence_source(
                self.roots[phase],
                sizes,
                packet_sizes,
                steps,
                self.chunk,
                phase == "decode",
                trace=trace,
                poison=poison,
                selected=selected,
            )
        )
        self.link(self.modules[phase], ROOT, product, directory, "wrapper", source)
        return product

    def decode_oracle(self, before, packets, directory):
        state = before
        traces = []
        rolling = None
        for at in range(0, len(packets), 8):
            folder = directory / f"oracle-{at}"
            folder.mkdir()
            block = list(packets[at : at + 8])
            meta, origins, tokens = block[0]
            seed = self.token(state)
            block[0] = meta, origins, struct.pack("<i", seed) + tokens[4:]
            packed, trace, dummy = (
                folder / f"{k}.npy" for k in ("packets", "trace", "dummy")
            )
            packet_sizes = stage_packets(packed, block, dependent=True)
            save(trace, b"u" * (8 * len(block) + 64))
            save(dummy, b"\0")
            key = packet_sizes, len(block)
            if key not in self.oracle_sources:
                root_dir = self.directory / f"oracle-wrapper-{len(self.oracle_sources)}"
                root_dir.mkdir()
                self.oracle_sources[key] = self.wrapper(
                    "decode", root_dir, packet_sizes, len(block), trace=True
                )
            bound = [self.banks["decode"], *state[1:], dummy, packed, trace]
            captured = self.check(
                self.oracle_sources[key],
                ROOT,
                bound,
                folder / "check",
                outputs=(*MUTABLE, 9),
            )
            trace_data = load(captured[9])
            require(trace_data[-64:] == b"u" * 64, "Decode trace guard changed")
            values = list(struct.iter_unpack("<ii", trace_data[:-64]))
            require(
                values[0][0] == seed
                and all(a[1] == b[0] for a, b in zip(values, values[1:])),
                "Decode oracle did not carry feedback",
            )
            traces.extend(values)
            state = bound[:7]
            for i in MUTABLE:
                state[i] = captured[i]
            if rolling is not None:
                shutil.rmtree(rolling)
            rolling = folder
        return state, traces

    def score(self, row, ids):
        if row.decode or row.count <= self.chunk:
            return self.score_epoch(row, ids)

        # Keep the original logical sequence and cache positions. Each
        # fragment retires independently, so it gets its own watchdog budget.
        chunks = []
        for position in range(row.position, row.prompt, self.chunk):
            length = min(self.chunk, row.prompt - position)
            epoch = replace(
                row,
                name=f"{row.name}-chunk-{position}",
                position=position,
                count=length,
            )
            chunks.append(self.score_epoch(epoch, ids))

        return {
            **chunks[-1],
            "ms": sum(chunk["ms"] for chunk in chunks),
            "windows": [window for chunk in chunks for window in chunk["windows"]],
            "timed_state_restore_dispatches": sum(
                chunk["timed_state_restore_dispatches"] for chunk in chunks
            ),
            "prefill_chunk_count": len(chunks),
        }

    def score_epoch(self, row, ids):
        directory = self.directory / row.name
        directory.mkdir()
        phase = "decode" if row.decode else "prefill"
        before = self.prefix(ids, row.position)
        if row.decode:
            seed = self.token(before)
            packets = [self.packet([seed], row.position + i) for i in range(row.count)]
            final, trace_values = self.decode_oracle(before, packets, directory)
            bound = [self.banks[phase], *before[1:]]
        else:
            prompt = ids[row.position : row.position + row.count]
            packets = [self.packet(prompt, row.position)]
            bound, final = self.prefill(
                before, prompt, row.position, directory / "prefill"
            )
            trace_values = [(prompt[-1], self.token(final))]
            self.prefixes[row.position + row.count] = final
        packed, snapshot, trace, gold, dummy = (
            directory / f"{k}.npy"
            for k in ("packets", "snapshot", "trace", "expected-trace", "dummy")
        )
        sizes = stage_packets(packed, packets, dependent=row.decode)
        live_sizes = [npy_length(p) for p in before[1:]]
        _snapshot(snapshot, before[1:])
        payload = b"".join(struct.pack("<ii", *pair) for pair in trace_values)
        save(trace, b"u" * (len(payload) + 64))
        save(gold, payload + b"u" * 64)
        save(dummy, b"\0")
        proof_folder = directory / "proof-wrapper"
        proof_folder.mkdir()
        proof = self.wrapper(
            phase,
            proof_folder,
            sizes,
            len(packets),
            trace=True,
            sizes=live_sizes,
            poison=True,
            selected=None if row.decode else row.count,
        )
        reference = {i: final[i] for i in MUTABLE}
        self.check(
            proof,
            ROOT,
            [*bound, snapshot, packed, trace],
            directory / "dirty-reset",
            expected={**reference, 9: gold},
        )
        snapshot.unlink()
        proof_hashes = {i: _digest(path) for i, path in reference.items()}
        if row.decode:
            score_dir = directory / "timed-wrapper"
            score_dir.mkdir()
            score = self.wrapper(phase, score_dir, sizes, len(packets))
            root, operands = ROOT, [*bound, dummy, packed, dummy]
        else:
            score, root, operands = self.modules[phase], self.roots[phase], bound
        windows = self.measure(score, root, operands, reference, directory)
        times = [
            item["measurement"]["operation_timing_ns"]["p50"]
            for window in windows
            for item in window["work_items"]
        ]
        tokens = [after for _, after in trace_values]
        if row.decode:
            tokens.insert(0, trace_values[0][0])
            for capture in directory.glob("oracle-*"):
                shutil.rmtree(capture)
        require(
            all(0 <= t < self.layout["vocabulary"] for t in tokens),
            "Token outside exported vocabulary",
        )
        return dict(
            ms=median(times) / 1e6 / (row.count if row.decode else 1),
            tokens=tokens,
            windows=windows,
            timed_state_restore_dispatches=0,
            dirty_reset=dict(
                passed=True,
                poison_byte="0xa5",
                output_sha256=proof_hashes,
                trace_sha256=_digest(gold),
            ),
        )

    def measure(self, source, root, operands, expected, directory):
        subject, product = directory / "measure.loom", directory / "measure.loombc"
        fixture(root, operands, subject, BENCHMARK, readonly=())
        self.merge([source, subject], product, directory, "measure-merge")
        _, _, transient, dispatches = self.reflect(root, product, directory, "measure")
        bank = npy_length(operands[0])
        state = sum(npy_length(p) for p in operands[1:]) + transient
        device = (
            None
            if self.opts.device_memory_gib is None
            else self.opts.device_memory_gib * GIB
        )
        rings = binding_ring(bank, state, available_memory(), device)
        runs = []
        for i in range(3 if rings == 1 else 1):
            self.check(
                source, root, operands, directory / f"warm-{i}", expected=expected
            )
            self.admit(bank, state, rings)
            report = directory / f"measure-{i}.json"
            self.run_device(
                [
                    self.opts.loom_benchmark,
                    product,
                    f"--benchmark=@{BENCHMARK}",
                    *self.device,
                    "--measure=dispatch_complete",
                    "--warmup-iterations=0",
                    "--warmup-time-ms=0",
                    f"--iterations={rings}",
                    "--batch-size=1",
                    "--min-time-ms=0",
                    f"--max-batches={rings}",
                    "--stable-p90-to-p50-ppm=0",
                    f"--input-ring-count={rings}",
                    "--compile-report=none",
                    "--scenario-correctness=false",
                    f"--output={report}",
                ],
                directory,
                f"measure-{i}",
            )
            data = json.loads(report.read_text())
            (item,) = data["work_items"]
            measurement = item["measurement"]
            require(
                item["state"] == "ok"
                and item["data_cache"]["binding_ring_count"] == rings
                and measurement["measured_logical_operation_count"] == rings
                and measurement["warmup_batch_count"] == 0
                and measurement["failed_sample_count"] == 0
                and measurement["physical_dispatches_per_logical_operation"]
                == dispatches
                and measurement["operation_timing_ns"]["p50"] > 0,
                "Native timing did not realize the requested binding policy",
            )
            runs.append(data)
        return runs


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
