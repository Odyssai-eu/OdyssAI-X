#!/usr/bin/env python3
"""ERNIE-5.5: the template prefills <ernie:think>, the reasoning goes to reasoning_content.

encoding_ernie.py ends the prompt with `<ernie:think>` when thinking is on (its
default) and with `<ernie:think></ernie:think>` when it is off (checked 2026-11-29
on the mxfp4h16 checkpoint). It accepts reasoning_effort low/medium/high only and
raises ValueError on anything else. No node is reached.

    .venv/bin/python scripts/test_ernie55_think.py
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


def check(label, got, want):
    if got != want:
        FAILS.append(f"{label}: got {got!r}, want {want!r}")


MARKERS = ("<ernie:think>", "</ernie:think>")
for model in ("ernie-5-5-flash-preview-mxfp4h16",
              "/Volumes/models/odysseus/odyssai/ERNIE-5.5-Flash-Preview-mxfp4h16"):
    check(f"{model} auto-opens think", api._model_auto_opens_think(model), True)
    check(f"{model} filter, thinking on", api._should_filter_think(model, True), True)
    check(f"{model} filter, thinking unset", api._should_filter_think(model, None), True)
    # The flag is honoured: thinking off closes the block in the prompt, no filter.
    check(f"{model} filter, thinking off", api._should_filter_think(model, False), False)
    check(f"{model} seeds inside the block", api._seed_in_think(model, True), True)
    check(f"{model} markers", api._model_think_markers(model), MARKERS)
    for asked, sent in (("minimal", "low"), ("none", "low"), ("low", "low"), ("medium", "medium"),
                        ("high", "high"), ("xhigh", "high"), ("max", "high")):
        check(f"{model} effort {asked}", api._map_reasoning_effort(model, asked), sent)

# A stream cut mid-tag: reasoning and answer split, no tag left.
model = "ernie-5-5-flash-preview-mxfp4h16"
state = {"in_think": api._seed_in_think(model, True), "carry": "",
         "open": MARKERS[0], "close": MARKERS[1]}
reasoning, visible = [], []
for chunk in ("37*43 = 37*40 + 37*3 = 1480 + 111 = 1591.</ernie:th", "ink>1591"):
    v, r = api._split_think_stream(chunk, state)
    visible.append(v)
    reasoning.append(r)
v, r = api._flush_think_stream(state)
visible.append(v)
reasoning.append(r)
check("reasoning", "".join(reasoning), "37*43 = 37*40 + 37*3 = 1480 + 111 = 1591.")
check("content", "".join(visible), "1591")

# The non-stream content loses the call block (it is surfaced as tool_calls).
check("tool block stripped",
      api._strip_tool_calls_from_text('Je lis.<ernie:tool_call>\n<invoke name="read_file">'
                                      '<parameter name="path">a.py</parameter></invoke>\n'
                                      '</ernie:tool_call>'),
      "Je lis.")

if FAILS:
    print("\n".join(FAILS))
    sys.exit(1)
print("ok")
