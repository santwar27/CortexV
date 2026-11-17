"""Task 174: change only the address line on both V14 payload paths."""
import ast
import inspect
from unittest.mock import MagicMock

import pytest

from src.core import prompts


OLD_LINE = "- Address Pedro by name when natural; never 'user', 'Sir' or 'Senhor'.\n"


@pytest.mark.parametrize("before,after", [
    (prompts.SYSTEM_PROMPT_V13, prompts.SYSTEM_PROMPT_V14),
    (prompts.SYSTEM_PROMPT_V12, prompts.get_tool_prompt_body(14)),
])
def test_only_the_address_line_changes(before, after):
    new_line = prompts._V14_ADDRESS_LINE
    assert before.count(OLD_LINE) == after.count(new_line) == 1
    prefix_before, suffix_before = before.split(OLD_LINE)
    prefix_after, suffix_after = after.split(new_line)
    assert prefix_before.encode() == prefix_after.encode()
    assert suffix_before.encode() == suffix_after.encode()
    assert len(before.splitlines()) == len(after.splitlines())
    assert OLD_LINE not in after


def test_body_selection_and_rollbacks():
    assert prompts.get_tool_prompt_body(13) == prompts.SYSTEM_PROMPT_V12
    assert prompts.get_tool_prompt_body(12) == prompts.SYSTEM_PROMPT_V12
    assert prompts.get_tool_prompt_body(14) != prompts.SYSTEM_PROMPT_V12
    assert prompts.get_prompt_body(14) == prompts.SYSTEM_PROMPT_V14
    assert prompts.get_prompt_body(13) == prompts.SYSTEM_PROMPT_V13
    assert prompts.get_prompt_body(12) == prompts.SYSTEM_PROMPT_V12
    assert prompts.LATEST_PROMPT_VERSION == prompts.resolve_prompt_version(None) == 14
    assert prompts.resolve_prompt_version("13") == 13
    assert prompts.resolve_prompt_version("12") == 12


def test_address_line_is_short_and_explicit():
    line = prompts._V14_ADDRESS_LINE.rstrip("\n")
    assert len(line) < 200
    for phrase in (
        "second person", "PT 'você/seu/sua'", "EN 'you/your'",
        "name sparingly", "conversation's first greeting or serious moments",
        "never routine reply openers", "never 'user', 'Sir' or 'Senhor'",
    ):
        assert phrase in line
    assert "by name when natural" not in line


@pytest.mark.parametrize("base", ["SYSTEM_PROMPT_V13", "SYSTEM_PROMPT_V12"])
@pytest.mark.parametrize("drift", ["missing", "duplicate"])
def test_construction_guards_reject_anchor_drift(base, drift):
    tree = ast.parse(inspect.getsource(prompts))
    # Execute the real helper and both import-time constructions with a
    # damaged source body, without altering the shipped module's constants.
    block = ast.Module(body=[node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name == "_with_fewer_names"
    ) or (
        isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id in {"SYSTEM_PROMPT_V14", "_TOOL_PROMPT_V14"}
            for target in node.targets)
    )], type_ignores=[])
    namespace = {
        "SYSTEM_PROMPT_V12": prompts.SYSTEM_PROMPT_V12,
        "SYSTEM_PROMPT_V13": prompts.SYSTEM_PROMPT_V13,
        "_V14_ADDRESS_ANCHOR": OLD_LINE,
        "_V14_ADDRESS_LINE": prompts._V14_ADDRESS_LINE,
    }
    before = namespace[base]
    namespace[base] = (before.replace(OLD_LINE, "missing\n") if drift == "missing"
                       else before + OLD_LINE)
    with pytest.raises(AssertionError, match="V14 anchor"):
        exec(compile(block, "<V14 construction>", "exec"), namespace)


@pytest.mark.parametrize("path", [
    "chat", "stream", "retry", "stream_retry", "tools", "tools_followup", "tools_retry",
])
def test_real_payload_uses_its_path_body(monkeypatch, path):
    from src.core import engine as mod
    from src.core.memory import CortexMemory

    monkeypatch.setenv("CORTEX_PROMPT_VERSION", "14")
    monkeypatch.setenv("CORTEX_MODEL_PROFILE", "8b")
    memory = MagicMock()
    memory.get_user_profile.return_value = "USER PROFILE: exact bytes\n\n"
    memory.retrieve_relevant_context.return_value = (
        "[KNOWLEDGE] O passaporte de Pedro é AB123456."
        if path in {"retry", "stream_retry"} else "")
    monkeypatch.setattr(mod, "CortexMemory", MagicMock(
        return_value=memory, _is_refusal=CortexMemory._is_refusal))
    engine = mod.OllamaEngine()
    calls = []

    def fake_ollama(**kwargs):
        calls.append(kwargs)
        reply = "The answer is AB123456."
        if path in {"retry", "stream_retry"} and len(calls) == 1:
            reply = "Desculpe, mas não posso fornecer informações de identificação pessoal."
        message = {"role": "assistant", "content": reply}
        if ((path == "tools_followup" and len(calls) == 1)
                or (path == "tools_retry" and len(calls) <= 2)):
            message = {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "list_events", "arguments": {}}}]}
        result = {"message": message, "done": True}
        return iter([result]) if kwargs.get("stream") else result

    monkeypatch.setattr(mod.ollama, "chat", fake_ollama)
    tool_flow = path.startswith("tools")
    tools = [{"type": "function", "function": {"name": "list_events"}}]
    mod.turn_metrics.reset()
    try:
        if tool_flow:
            engine.chat_with_tools("List my events.", tools, lambda *_: "No events.")
        elif path.startswith("stream"):
            list(engine.chat_stream("qual meu passaporte"))
        else:
            engine.chat("qual meu passaporte")
    finally:
        mod.turn_metrics.collect()

    assert engine.prompt_version == 14
    assert len(calls) == (3 if path == "tools_retry" else
                          2 if path in {"tools_followup", "retry", "stream_retry"} else 1)
    body = prompts.get_tool_prompt_body(14) if tool_flow else prompts.SYSTEM_PROMPT_V14
    for call in calls:
        content = call["messages"][0]["content"]
        assert content == engine._build_system_prompt(body)["content"] + (
            "" if tool_flow else mod._NO_TOOLS_NOTE)
        assert prompts._V14_ADDRESS_LINE in content
        assert OLD_LINE not in content
        assert ("Curious, tech-enthusiastic" in content) == (not tool_flow)
        assert ("Quiet competence" in content) == tool_flow
