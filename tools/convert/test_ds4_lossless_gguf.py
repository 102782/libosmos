#!/usr/bin/env python3
"""Unit tests for tools/convert/ds4_lossless_gguf.py (bit-exact MXFP4/MXFP8 repack + fail-closed GGUF writer)."""
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds4_lossless_gguf as C  # noqa: E402


E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
KMxfp4Lut = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def e4m3_decode(byte_arr: np.ndarray) -> np.ndarray:
    b = byte_arr.astype(np.uint32)
    s = b >> 7
    e = (b >> 3) & 15
    m = b & 7
    v = np.where(e == 0, (m / 8.0) * (2.0 ** -6), (1.0 + m / 8.0) * np.power(2.0, e.astype(np.float32) - 7.0))
    v = np.where((b & 0x7F) == 0x7F, np.nan, v)
    return np.where(s != 0, -v, v).astype(np.float32)


class TestLosslessRepack(unittest.TestCase):
    def test_mxfp4_bit_exact(self):
        rng = np.random.default_rng(42)
        rows, cols = 8, 64
        w_bytes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        e_bytes = rng.integers(120, 135, size=(rows, cols // 32), dtype=np.uint8)

        # Reference DeepSeek decode: byte i holds code 2i (low) and 2i+1 (high) * 2^(e - 127)
        c = np.empty((rows, cols), dtype=np.uint8)
        c[:, 0::2], c[:, 1::2] = w_bytes & 0x0F, w_bytes >> 4
        ref = E2M1[c] * np.ldexp(np.float32(1.0), np.repeat(e_bytes.astype(np.int32) - 127, 32, axis=1))

        # Repack to GGUF MXFP4 and decode using kernels/quant.h's exact formula: kMxfp4Lut * 2^(e - 128)
        packed = C.repack_mxfp4(w_bytes.tobytes(), e_bytes.tobytes(), rows, cols)
        self.assertEqual(len(packed), rows * (cols // 32) * 17)
        arr = np.frombuffer(packed, dtype=np.uint8).reshape(rows, cols // 32, 17)
        e_out = arr[:, :, 0].astype(np.int32)
        qs = arr[:, :, 1:]
        lo = KMxfp4Lut[qs & 0x0F]
        hi = KMxfp4Lut[qs >> 4]
        got = np.concatenate([lo, hi], axis=2) * np.ldexp(np.float32(1.0), e_out[:, :, None] - 128)
        got = got.reshape(rows, cols)
        np.testing.assert_array_equal(got, ref)

    def test_mxfp8_bit_exact(self):
        rng = np.random.default_rng(99)
        rows, cols = 64, 96
        # Avoid E4M3 NaN encodings (0x7F, 0xFF)
        w_bytes = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
        w_bytes[(w_bytes & 0x7F) == 0x7F] = 0x7E
        s_bytes = rng.integers(120, 134, size=(rows // 32, cols // 32), dtype=np.uint8)

        # Reference DeepSeek FP8 decode: E4M3 * 2^(e_tile - 127)
        sc_full = np.repeat(np.repeat(s_bytes.astype(np.int32) - 127, 32, axis=0), 32, axis=1)
        ref = e4m3_decode(w_bytes) * np.ldexp(np.float32(1.0), sc_full)

        # Repack to GGUF MXFP8 and decode using kernels/quant.h:347: ldexpf(1, b[0]-127) * e4m3(b[1+j])
        packed = C.repack_mxfp8(w_bytes.tobytes(), s_bytes.tobytes(), rows, cols)
        self.assertEqual(len(packed), rows * (cols // 32) * 33)
        arr = np.frombuffer(packed, dtype=np.uint8).reshape(rows, cols // 32, 33)
        got = e4m3_decode(arr[:, :, 1:]) * np.ldexp(np.float32(1.0), arr[:, :, 0:1].astype(np.int32) - 127)
        got = got.reshape(rows, cols)
        np.testing.assert_array_equal(got, ref)

    def test_refuses_bad_shapes_and_unreplaced_quant(self):
        with self.assertRaises(ValueError):
            C.repack_mxfp8(b"\0" * (30 * 32), b"\0", 30, 32)
        with self.assertRaises(ValueError):
            C.repack_mxfp4(b"\0" * 10, b"\0", 2, 16)
        # Verify unreplaced Q6_K tensor in base GGUF fails closed
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "m-00001-of-00001.gguf")
            kvs = C.split_kvs(0, 1, 1, "bad")
            hdr = C.build_header(kvs, [("blk.0.mystery.weight", (256, 1), 14, 210)])
            with open(base, "wb") as f:
                f.write(hdr)
                f.write(b"\0" * C.ALIGN)
            rkvs, rts = C.read_base_model(base)
            with self.assertRaisesRegex(ValueError, "unreplaced quantized tensor"):
                C.write_dense_shard(os.path.join(d, "out.gguf"), rkvs, rts, {}, "o/r", "", None, 1, 1, "x")


class TestOffline(unittest.TestCase):
    """the public repo needs no login, and --local needs no network: the token optional, the headers from the files"""

    def test_token_optional(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(C.subprocess, "run", side_effect=FileNotFoundError("hf")):
            self.assertEqual(C.hf_token(), "")
        err = C.subprocess.CalledProcessError(1, ["hf", "auth", "token"])
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(C.subprocess, "run", side_effect=err):
            self.assertEqual(C.hf_token(), "")

    def test_local_headers(self):
        import json
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            local = os.path.join(d, "st")
            os.makedirs(local)
            for shard, name in (("model-00001-of-00002.safetensors", "a.weight"),
                                ("model-00002-of-00002.safetensors", "b.weight")):
                h = json.dumps({name: {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
                with open(os.path.join(local, shard), "wb") as f:
                    f.write(struct.pack("<Q", len(h)) + h + b"\x01\x02\x03\x04")
            with open(os.path.join(local, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {"a.weight": "model-00001-of-00002.safetensors",
                                          "b.weight": "model-00002-of-00002.safetensors"}}, f)
            cache = os.path.join(d, "out", "headers.json")
            with mock.patch.object(C.urllib.request, "urlopen", side_effect=AssertionError("network")):
                hs = C.load_headers(cache, "o/r", "", local)
            self.assertEqual(set(hs), {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"})
            self.assertEqual(hs["model-00002-of-00002.safetensors"]["b.weight"]["shape"], [2])
            first = hs["model-00001-of-00002.safetensors"]
            self.assertEqual(first["__base__"], 8 + len(json.dumps(
                {"a.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()))
            self.assertTrue(os.path.exists(cache))
            got = C.fetch_tensors("o/r", hs, ["b.weight"], "", local)
            self.assertEqual(got["b.weight"], b"\x01\x02\x03\x04")


if __name__ == "__main__":
    unittest.main()
