#!/usr/bin/env python3
"""Gemma 4's <|channel>thought…<channel|> goes to reasoning_content, not content.

2026-11-30, Odyssai-one on a Mac mini M4 (gemma-4-e4b-it-6bit, mlx-vlm runner):
"<|channel>thought\nHere's the plan…<channel|>The train arrives at **18:55**."
came back whole in `content`: the think table had no Gemma entry. The model
writes its own open tag and honours enable_thinking (off: no block at all).
No node is reached.

    .venv/bin/python scripts/test_gemma4_think.py
"""
import json
import os
import sys
import tempfile

if "CLUSTER_CONFIG_FILE" not in os.environ:
    os.environ["CLUSTER_CONFIG_FILE"] = os.path.join(tempfile.mkdtemp(), "cc.json")
if "ODYSSAI_X_STATE_DIR" not in os.environ:
    os.environ["ODYSSAI_X_STATE_DIR"] = tempfile.mkdtemp()
json.dump({}, open(os.environ["CLUSTER_CONFIG_FILE"], "w"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api  # noqa: E402

FAILS = []
MODEL = "mlx-community/gemma-4-e4b-it-6bit"
OUT = "<|channel>thought\n17:05 + 1h50 = 18:55<channel|>The train arrives at **18:55**."
WANT = ("The train arrives at **18:55**.", "\n17:05 + 1h50 = 18:55")


def check(label, got, want):
    ok = got == want
    print(("OK  " if ok else "FAIL") + f" {label}" + ("" if ok else f": got {got!r}, want {want!r}"))
    if not ok:
        FAILS.append(label)


def split(text, chunk, enable_thinking):
    """The streaming path's filter, fed `chunk` characters at a time."""
    if not api._should_filter_think(MODEL, enable_thinking):
        return text, ""
    open_m, close_m = api._model_think_markers(MODEL)
    st = {"in_think": api._seed_in_think(MODEL, enable_thinking), "carry": "",
          "open": open_m, "close": close_m, "strip": api._model_think_strips(MODEL)}
    vis, rea = "", ""
    for i in range(0, len(text), chunk):
        v, r = api._split_think_stream(text[i:i + chunk], st)
        vis, rea = vis + v, rea + r
    v, r = api._flush_think_stream(st)
    return vis + v, rea + r


for et in (None, True):
    for chunk in (1, 3, len(OUT)):
        check(f"enable_thinking={et} chunk={chunk}: split", split(OUT, chunk, et), WANT)
check("thinking off: nothing is filtered", split("The train arrives at 18:55.", 2, False),
      ("The train arrives at 18:55.", ""))
check("an answer with no thought block stays whole in content", split("391", 1, True), ("391", ""))
check("an upper-case id matches too", api._model_think_markers("google/Gemma-4-12B-it"),
      ("<|channel>thought", "<channel|>"))
check("Gemma 3 is not concerned", api._should_filter_think("mlx-community/gemma-3-12b-it", True), False)

print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
