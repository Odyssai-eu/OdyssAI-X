#!/usr/bin/env python3
"""A vLLM compressed-tensors checkpoint is refused on a family that cannot decode it.

2026-11-28: Nanbeige4.3-33B-FP8 (model_type llama, FP8 e4m3 + weight_scale) passed the
preflight with a warning about an "inferencerlabs-style" config, then could not load:
the stock llama module has no FP8 decoder. Families that decode it keep loading, and
the inferencerlabs warning stays for the configs it was written for. No node is reached.

    python3 scripts/test_preflight_compressed_tensors.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight  # noqa: E402

GB = 1024 ** 3
FAILS = []
CAP = {"1": {"max_loadable_bytes": 80 * GB, "max_loadable_pipeline_bytes": 80 * GB}}
FP8 = {"quant_method": "compressed-tensors", "format": "float-quantized",
       "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}}}


def check(label, ok, got=""):
    print(("OK  " if ok else "FAIL") + f" {label}" + ("" if ok else f": {got}"))
    if not ok:
        FAILS.append(label)


def verdict(model_type, **extra):
    cfg = {"model_type": model_type, "num_key_value_heads": 8, "num_hidden_layers": 52}
    cfg.update(extra)
    return preflight.evaluate(config=cfg, size_bytes=33 * GB, capacity_by_nodes=CAP, max_nodes=1)


v = verdict("llama", quantization_config=FP8)
check("an FP8 compressed-tensors llama checkpoint is refused", v["ok"] is False, v["summary"])
check("... and the refusal names the format and the way out",
      "compressed-tensors" in v["summary"] and "mlx_lm.convert" in v["summary"], v["summary"])
check("... without the inferencerlabs warning, which is another format",
      not any("inferencerlabs" in w for w in v["warnings"]), v["warnings"])

v = verdict("deepseek_v32", quantization_config=FP8)
check("a family that decodes FP8 (deepseek_v32) still loads", v["ok"] is True, v["summary"])

v = verdict("llama", quantization_config={"group_size": 64, "bits": 6})
check("an inferencerlabs-style config is not refused", v["ok"] is True, v["summary"])
check("... and keeps its warning", any("inferencerlabs" in w for w in v["warnings"]), v["warnings"])

v = verdict("llama", quantization={"group_size": 32, "bits": 8})
check("an MLX-quantized llama loads", v["ok"] is True and not v["warnings"], v["summary"])

v = verdict("llama")
check("a bf16 llama loads", v["ok"] is True, v["summary"])

print("all OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
