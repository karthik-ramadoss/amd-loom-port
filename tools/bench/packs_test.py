# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

import copy
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import packs


class Reply(io.BytesIO):
    status = 206

    def __init__(self, body, content_range):
        super().__init__(body)
        self.headers = {"Content-Range": content_range}


class PacksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = packs.load()
        self.model = dict(
            self.data["models"][0],
            approx_bytes=9,
            sha256=hashlib.sha256(b"123456789").hexdigest(),
        )

    def test_checked_in_catalog(self):
        self.assertEqual(len(self.data["architectures"]), 15)
        self.assertEqual(sum(m["pack"] == "starter" for m in self.data["models"]), 6)
        self.assertEqual(sum(m["pack"] == "large" for m in self.data["models"]), 5)
        qwen = next(a for a in self.data["architectures"] if a["id"] == "qwen35-0.8b")
        self.assertEqual(qwen["layer_count"], 24)
        self.assertEqual(
            {p["kind"] for p in qwen["layer_profiles"]}, {"gdn", "attention"}
        )
        self.assertEqual(qwen["parameters"]["ssm.state_size"], 128)

    def test_malformed_schema(self):
        for mutation in (
            lambda data: data.update(schema_version=2),
            lambda data: data["models"].append(data["models"][0]),
            lambda data: data["models"][0].update(revision="main"),
            lambda data: data["models"][0].update(filename="../weight.gguf"),
            lambda data: data["models"][0].update(raw_prompt_ids_512=[0] * 511),
            lambda data: data["models"][0].update(sha256="ffff"),
            lambda data: data["models"][0].update(pack="other"),
            lambda data: data["architectures"][0]["layer_profiles"][0]["layers"].append(
                24
            ),
            lambda data: data["architectures"][0]["layer_profiles"][0].update(qh=-1),
        ):
            with self.subTest(mutation=mutation):
                data = copy.deepcopy(self.data)
                mutation(data)
                with self.assertRaises(ValueError):
                    packs.validate(data)

    def test_cache_precedence_and_fingerprint(self):
        _, pin = packs.download_plan(self.model, self.root)
        pin.parent.mkdir(parents=True)
        alias = self.root / Path(self.model["filename"]).name
        alias.write_bytes(b"123456789")
        pin.write_bytes(b"abcdefghi")
        self.assertEqual(
            packs.local_checkpoint(self.model, self.root, search_roots=()), alias
        )
        self.assertEqual(
            packs.local_checkpoint(
                self.model, self.root, verify_digest=False, search_roots=()
            ),
            pin,
        )
        pin.write_bytes(alias.read_bytes())
        self.assertEqual(
            packs.local_checkpoint(self.model, self.root, search_roots=()), pin
        )

    def test_hf_snapshot(self):
        alias = (
            self.root
            / ("models--" + self.model["repo"].replace("/", "--"))
            / "snapshots"
            / self.model["revision"]
            / self.model["filename"]
        )
        alias.parent.mkdir(parents=True)
        alias.write_bytes(b"123456789")
        self.assertEqual(
            packs.local_checkpoint(self.model, self.root, search_roots=()), alias
        )

    def test_fetch_resumes_and_limits_ranges(self):
        url, pin = packs.download_plan(self.model, self.root)
        pin.parent.mkdir(parents=True)
        part = pin.with_suffix(".gguf.part")
        part.write_bytes(b"123")
        requests = []

        def get(request, timeout):
            self.assertEqual(request.full_url, url)
            self.assertEqual(timeout, 30)
            value = request.get_header("Range")
            requests.append(value)
            start, end = map(int, value.removeprefix("bytes=").split("-"))
            return Reply(b"123456789"[start : end + 1], f"bytes {start}-{end}/9")

        with patch.object(packs, "CHUNK", 4):
            self.assertEqual(
                packs.fetch_checkpoint(self.model, self.root, opener=get), pin
            )
        self.assertEqual(requests, ["bytes=3-6", "bytes=7-8"])
        self.assertEqual(pin.read_bytes(), b"123456789")
        self.assertFalse(part.exists())

    def test_fetch_rejects_full_body_and_wrong_hash(self):
        _, pin = packs.download_plan(self.model, self.root)
        reply = Reply(b"123456789", "bytes 0-8/9")
        reply.status = 200
        with self.assertRaisesRegex(ValueError, "exact checkpoint byte range"):
            packs.fetch_checkpoint(
                self.model, self.root, opener=lambda *_args, **_kwargs: reply
            )
        with self.assertRaisesRegex(ValueError, "failed verification"):
            packs.fetch_checkpoint(
                self.model,
                self.root,
                opener=lambda *_args, **_kwargs: Reply(b"abcdefghj", "bytes 0-8/9"),
            )
        self.assertFalse(pin.exists())
        self.assertFalse(pin.with_suffix(".gguf.part").exists())


if __name__ == "__main__":
    unittest.main()
