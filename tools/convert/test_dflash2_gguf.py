"""test_dflash2_gguf.py - dflash2_gguf.py refuses a checkpoint whose rope it would mistranslate: an interleaved rope
(rope_is_neox_style false, at the config's root or its dflash_config) - the drafter's kernels rotate halves, and
llama.cpp permutes such q/k to halves, which this converter does not. nothing written.

    PYTHONPATH=<llama.cpp>/gguf-py python tools/convert/test_dflash2_gguf.py
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dflash2_gguf.py")
CONFIG = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 128, "num_hidden_layers": 1,
          "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 128, "intermediate_size": 128,
          "vocab_size": 64, "is_causal": False, "layer_types": ["sliding_attention"],
          "rope_parameters": {"rope_type": "default", "rope_theta": 1e6},
          "dflash_config": {"target_layer_ids": [1], "conv_group_size": 16, "conv_kernel_size": 2,
                            "selector_rank": 32}}


def convert(cfg):
    with tempfile.TemporaryDirectory(prefix="osmos_df2conv_") as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
        with open(os.path.join(d, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", 2) + b"{}")
        out = os.path.join(d, "out.gguf")
        r = subprocess.run([sys.executable, TOOL, d, out], capture_output=True, text=True, timeout=60)
        return r, os.path.exists(out)


def main():
    for where in ("root", "dflash_config"):
        cfg = json.loads(json.dumps(CONFIG))
        (cfg if where == "root" else cfg["dflash_config"])["rope_is_neox_style"] = False
        r, wrote = convert(cfg)
        assert r.returncode != 0 and "rope_is_neox_style" in r.stderr and not wrote, (where, r.stderr[-300:])
        print(f"  rope_is_neox_style false at the {where}: refused ({r.stderr.strip().splitlines()[-1]})")
    r, _ = convert(dict(CONFIG, rope_is_neox_style=True))
    assert "rope_is_neox_style" not in r.stderr, r.stderr[-300:]  # stated true: past the check (fails later: no tensors)
    print("[test_dflash2_gguf] ok")


if __name__ == "__main__":
    main()
