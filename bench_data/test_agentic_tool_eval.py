"""Unit tests for bench_data/agentic_tool_eval.py hardening (V4.1 DSML spacing, spoiler stripping, immutability, malformed JSON args)."""
import json
import pathlib
import tempfile
from unittest import mock

import agentic_tool_eval as ATE


def test_parse_raw_dsml_calls_supports_v41_spaced_and_v32_spaceless():
    v41 = (
        "Let me inspect the workspace.\n"
        "<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"edit_file\">\n"
        "<｜DSML｜ parameter name=\"path\" string=\"true\">pkg/cron.py</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"old\" string=\"true\">a = 1</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"new\" string=\"true\">a = 2</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    calls_v41 = ATE._parse_raw_dsml_calls(v41, turn=1)
    assert len(calls_v41) == 1
    assert calls_v41[0]["function"]["name"] == "edit_file"
    assert json.loads(calls_v41[0]["function"]["arguments"]) == {"path": "pkg/cron.py", "old": "a = 1", "new": "a = 2"}
    stripped = ATE._DSML_CALLS_STRIP_RE.sub("", v41).strip()
    assert stripped == "Let me inspect the workspace."

    v32 = '<|DSML|function_calls><|DSML|invoke name="list_files"></|DSML|invoke></|DSML|function_calls>'
    calls_v32 = ATE._parse_raw_dsml_calls(v32, turn=2)
    assert len(calls_v32) == 1
    assert calls_v32[0]["function"]["name"] == "list_files"
    assert ATE._DSML_CALLS_STRIP_RE.sub("", v32).strip() == ""


def test_strip_spoilers_removes_all_standalone_and_inline_bug_comments():
    for task in ATE.TASKS:
        for rel, content in task["files"].items():
            if rel == "test_public.py":
                continue
            cleaned = ATE._strip_spoilers(rel, content)
            assert "# BUG" not in cleaned, f"Spoiler leaked in {task['task_id']}:{rel}"


def test_edit_file_blocks_canonical_test_public_bypass():
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        (root / "sub").mkdir()
        (root / "test_public.py").write_text("def test_x(): assert True\n")
        for bypass in ("test_public.py", "./test_public.py", "sub/../test_public.py"):
            obs, done = ATE._exec_tool(root, {"tool": "edit_file", "path": bypass, "old": "True", "new": "False"})
            assert obs.startswith("ERROR") and not done
        assert (root / "test_public.py").read_text() == "def test_x(): assert True\n"


def test_malformed_dsml_and_bad_json_args_do_not_false_finish_or_corrupt_history():
    responses = [
        # Turn 1: truncated DSML must NOT mark finished_cleanly=True
        {"choices": [{"finish_reason": "stop", "message": {"content": "Thinking... <｜DSML｜ calls><｜DSML｜ invoke", "reasoning_content": "r1"}}], "usage": {"completion_tokens": 10}},
        # Turn 2: malformed JSON arguments must be sanitized to "{}" in echoed assistant history
        {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "reasoning_content": "r2", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{bad json"}}]}}], "usage": {"completion_tokens": 10}},
        # Turn 3: clean finish
        {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "reasoning_content": "r3", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "finish", "arguments": "{\"summary\": \"done\"}"}}]}}], "usage": {"completion_tokens": 10}},
    ]
    seen_histories = []

    def fake_chat(server, model, messages, max_tokens, timeout_s, **kwargs):
        seen_histories.append([dict(m) for m in messages])
        return responses[len(seen_histories) - 1]

    with mock.patch.object(ATE, "_chat_request", side_effect=fake_chat):
        res = ATE.run_one_task(ATE.TASKS[0], "http://127.0.0.1:8000", "m", max_turns=4, max_tokens=256, timeout_s=5.0)
    assert res["turns"] == 3
    assert res["finished_cleanly"] is True
    assert res["tool_errors"] == 2
    assert res["valid_tool_calls"] == 1
    # Verify Turn 3's input history had valid JSON "{}" in Turn 2's assistant tool_calls
    asst_t2 = [m for m in seen_histories[2] if m["role"] == "assistant" and "tool_calls" in m][0]
    assert json.loads(asst_t2["tool_calls"][0]["function"]["arguments"]) == {}
