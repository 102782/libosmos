#!/usr/bin/env python3
"""drive.py's pack-config helpers: a drafter given in place of the pack's carries no feature of the pack's drafter
(osmos-serve refuses --drafter-feature beside inline MTP or another file)"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import override_flag, pack_serve_args, with_drafter  # noqa: E402

PACK = {"model": "/m.gguf", "drafter": "/df2.gguf", "drafter_feature": "hc_mixed"}


class DrafterOverride(unittest.TestCase):
    def test_pack_drafter_keeps_its_feature(self):
        self.assertEqual(pack_serve_args(PACK), ["--model", "/m.gguf", "--dspark", "/df2.gguf",
                                                 "--drafter-feature", "hc_mixed"])

    def test_with_drafter_drops_the_feature(self):
        cfg = with_drafter(PACK, "inline")
        self.assertEqual(pack_serve_args(cfg), ["--model", "/m.gguf", "--dspark", "inline"])
        self.assertEqual(PACK["drafter_feature"], "hc_mixed")  # the pack's own config untouched

    def test_override_dspark_drops_the_feature(self):
        self.assertEqual(override_flag(pack_serve_args(PACK), "--dspark", "inline"),
                         ["--model", "/m.gguf", "--dspark", "inline"])
        self.assertEqual(override_flag(["--picks", "a"], "--picks", "b"), ["--picks", "b"])


if __name__ == "__main__":
    unittest.main()
