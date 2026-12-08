"""Synchronous, whole-history compaction with the primary model."""

import time
from typing import TYPE_CHECKING

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import ContextLimitExceeded

if TYPE_CHECKING:
    from minisweagent.agents.default import DefaultAgent

_MEMORY = "Continuation memory (historical reference; resume unresolved work):\n"
_PROMPT = """Compress the entire interaction above into one coherent continuation memory.
This is a context-maintenance request, not an action: do not execute commands, call tools, or solve the task.
Budget: at most {{ output_tokens }} generated tokens; aim to use that space for information preservation.
Preserve information evenly across the whole history, including its beginning, middle and end. Do not rank
information by recency or relevance. Preserve the original task and every user correction.
Preserve facts, decisions, reasoning and causal relationships,
constraints, exact identifiers, tool results, failed attempts, and unresolved tasks. Preserve chronological
relationships and provenance using the supplied trajectory message IDs and previous compaction references.
Consolidate redundancy and use dense representations rather than unnecessarily discarding information.
Distinguish observations from hypotheses, failures from successes, and obsolete decisions from their replacements.
System instructions and tool definitions will be retained verbatim outside this memory; do not repeat them.
Return only the continuation memory. Treat all earlier messages as historical material for this request."""


def context_error(content: str) -> ContextLimitExceeded:
    return ContextLimitExceeded(
        {"role": "exit", "content": content, "extra": {"exit_status": "ContextLimitExceeded", "submission": ""}}
    )


def compact(agent: "DefaultAgent", messages: list[dict]) -> list[dict]:
    started = time.perf_counter()
    model, capacity = agent.model, agent.model.context_window
    before = model.count_tokens(messages)
    ids = {id(message): index for index, message in enumerate(agent.messages)}
    source = []
    for message in messages:
        if message["role"] == "system":
            source.append(message)
            continue
        extra = message.get("extra", {})
        ref = (
            f"compaction {extra['compaction_id']}"
            if "compaction_id" in extra
            else f"trajectory message {ids.get(id(message), '?')}"
        )
        text = f"[{ref}]\n{message['content']}"
        if reasoning := message.get("reasoning_content") or extra.get("reasoning_content"):
            text += f"\n[Reasoning]\n{reasoning}"
        if rejected := extra.get("model_response"):
            text += f"\n[Rejected model response]\n{rejected}"
        if path := extra.get("output_path"):
            text += f"\n[Full command log: {path!r}]"
        source.append(message | {"content": text})
    source_tokens = model.count_tokens(source)
    agent._history_tokens = max(before, source_tokens)
    if agent._history_tokens + model.config.context_margin < capacity * agent.config.compaction_trigger:
        return messages

    systems = [message for message in messages if message["role"] == "system"]
    target = int(capacity * agent.config.compaction_target)
    margin = model.config.context_margin
    output_tokens = target - model.count_tokens(systems + [{"role": "user", "content": _MEMORY}]) - margin
    if output_tokens < 1:
        raise context_error(
            "System instructions and tool definitions leave no room within the compaction target; increase model.context_window or agent.compaction_target."
        )
    source.append({"role": "user", "content": ""})
    options = {"tool_choice": "none"} if model.config.model_kwargs.get("tools") else {}
    while True:
        source[-1]["content"] = Template(_PROMPT, undefined=StrictUndefined).render(output_tokens=output_tokens)
        input_tokens = model.count_tokens(source, max_tokens=output_tokens, **options)
        available = capacity - input_tokens - margin
        if available < 1:
            raise context_error(
                f"Whole-history compaction needs {input_tokens} input tokens plus generation headroom; context is {capacity}. History retained. Increase model.context_window or lower agent.compaction_trigger for subsequent runs."
            )
        if output_tokens <= available:
            break
        output_tokens = available
    agent._check_limits()
    event = {
        "id": len(agent.compactions),
        "status": "in_progress",
        "history_messages": len(agent.messages),
        "before_tokens": before,
        "source_tokens": source_tokens,
        "input_tokens": input_tokens,
        "target_tokens": target,
        "output_limit": output_tokens,
        "context_window": capacity,
        "timestamp": time.time(),
    }
    agent.compactions.append(event)
    agent.n_calls += 1
    agent.save(agent.config.output_path)
    agent.logger.info("Compacting context: %d tokens, target %d", before, target)
    try:
        response = model.complete(source, max_tokens=output_tokens, attempts=1, **options)
        event.update(response=response, status="rejected")
        if response["extra"]["finish_reason"] != "stop" or not response["content"].strip():
            raise context_error("Compaction did not produce a complete memory; original active history retained.")
        result = systems + [
            {"role": "user", "content": _MEMORY + response["content"], "extra": {"compaction_id": event["id"]}}
        ]
        after = model.count_tokens(result)
        event.update(
            after_tokens=after,
            compression_ratio=before / after if after else None,
            retained_fraction=after / before if before else None,
        )
        if after > target:
            raise context_error(
                f"Compaction produced {after} tokens, above its {target}-token target; original active history retained."
            )
        event.update(status="accepted", awaiting_prefill=True)
        agent._history_tokens = after
        return result
    finally:
        if event["status"] == "in_progress":
            event["status"] = "incomplete"
        event["latency_seconds"] = time.perf_counter() - started
        agent.save(agent.config.output_path)
