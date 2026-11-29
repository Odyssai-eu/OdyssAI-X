#!/usr/bin/env python3
"""ERNIE-5.5 in the runner: its Python chat template renders, its tool calls are parsed.

ErnieChatTokenizer renders with render_chat(), a Python function with a strict
signature: the runner's `clear_thinking=` (meant for Jinja templates, which ignore
it) raised TypeError and rejected every request (2026-11-29).

The checkpoint's encoding_ernie.py renders a call as
`<ernie:tool_call>\\n<invoke name="NAME"><parameter name="K">V</parameter>…</invoke>\\n</ernie:tool_call>`
(string values raw, any other value as JSON). ASSISTANT below is the exact text the
template rendered for an assistant turn with one call (2026-11-29, mxfp4h16 checkpoint).

    /Users/sophie/mlx-cluster/.venv/bin/python scripts/test_ernie55_runner.py
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runner import (ToolMarkupGate, _render_chat_template, _string_params,  # noqa: E402
                    parse_tool_calls)

CALL = ('<ernie:tool_call>\n<invoke name="read_file"><parameter name="line">3</parameter>'
        '<parameter name="opts">{"raw": true}</parameter><parameter name="path">a.py</parameter>'
        '</invoke>\n</ernie:tool_call>')
ASSISTANT = "Il faut lire.</ernie:think>Je lis le fichier." + CALL
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "line": {"type": "integer"}, "opts": {"type": "object"}}}}}]
OFFERED = {"read_file"}


class StrictTemplate:
    """apply_chat_template that forwards **kwargs to a renderer with a fixed
    signature, like tokenization_ernie.py -> encoding_ernie.render_chat."""

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False,
                            tokenize=True, **kwargs):
        return self.render(messages, tools, add_generation_prompt=add_generation_prompt, **kwargs)

    @staticmethod
    def render(messages, tools=None, *, add_generation_prompt=True, enable_thinking=None,
               reasoning_effort=None):
        return f"{len(messages)}|{tools is not None}|{enable_thinking}|{reasoning_effort}"


class ErnieTemplate(unittest.TestCase):
    def test_unknown_optional_kwarg_is_dropped(self):
        kw = {"add_generation_prompt": True, "tokenize": False, "enable_thinking": True,
              "reasoning_effort": "high", "clear_thinking": True, "tools": TOOLS}
        out, dropped = _render_chat_template(StrictTemplate(), [{"role": "user", "content": "x"}], kw)
        self.assertEqual(out, "1|True|True|high")
        self.assertEqual(dropped, ["clear_thinking"])
        self.assertNotIn("clear_thinking", kw)   # the tokenize pass reuses kw

    def test_a_real_error_still_raises(self):
        class Broken(StrictTemplate):
            @staticmethod
            def render(*a, **k):
                raise TypeError("tool call arguments must be a JSON object or its JSON string")
        with self.assertRaises(TypeError):
            _render_chat_template(Broken(), [], {"tokenize": False})


class ErnieToolCalls(unittest.TestCase):
    def test_call_is_parsed_and_removed(self):
        calls, content = parse_tool_calls(ASSISTANT, OFFERED, _string_params(TOOLS))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"line": 3, "opts": {"raw": True}, "path": "a.py"})
        self.assertEqual(content, "Il faut lire.</ernie:think>Je lis le fichier.")

    def test_string_parameter_stays_text(self):
        raw = CALL.replace(">a.py<", ">42<")
        calls, _ = parse_tool_calls(raw, OFFERED, _string_params(TOOLS))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["path"], "42")

    def test_two_invokes_in_one_block(self):
        second = '<invoke name="read_file"><parameter name="path">b.py</parameter></invoke>\n'
        raw = CALL.replace("</invoke>\n", "</invoke>\n" + second, 1)
        calls, content = parse_tool_calls(raw, OFFERED, _string_params(TOOLS))
        self.assertEqual([json.loads(c["function"]["arguments"])["path"] for c in calls], ["a.py", "b.py"])
        self.assertEqual(content, "")

    def test_call_to_a_tool_not_offered_stays_text(self):
        calls, content = parse_tool_calls(ASSISTANT, {"write_file"})
        self.assertEqual(calls, [])
        self.assertIn("<ernie:tool_call>", content)

    def test_gate_holds_the_block_split_across_chunks(self):
        gate = ToolMarkupGate(True)
        out = gate.feed("Je lis le fichier.<ernie:tool")
        out += gate.feed(CALL[len("<ernie:tool"):])
        self.assertEqual(out, "Je lis le fichier.")
        self.assertEqual(gate.release(OFFERED), "")


if __name__ == "__main__":
    unittest.main()
