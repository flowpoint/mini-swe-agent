"""Parse fenced text actions and format text observations."""

import re
import time

from jinja2 import StrictUndefined, Template

from minisweagent.exceptions import FormatError


def completion_diagnostics(message: dict) -> str:
    extra = message.get("extra", {})
    usage = extra.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    values = {
        "finish_reason": extra.get("finish_reason"),
        "output_limit": (extra.get("metrics") or {}).get("output_limit"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens") if isinstance(details, dict) else None,
        "text_chars": len(message.get("content") or ""),
        "reasoning_chars": len(message.get("reasoning_content") or ""),
    }
    return ", ".join(f"{key}={value}" for key, value in values.items() if value is not None)


def parse_regex_actions(
    content: str, *, action_regex: str, format_error_template: str, template_kwargs: dict | None = None
) -> list[dict]:
    """Parse actions from text content using regex. Raises FormatError if not exactly one action.

    ``template_kwargs`` exposes response metadata, including ``finish_reason``.
    A length stop does not explain whether the action format itself was valid.
    """
    actions = re.findall(action_regex, content, re.DOTALL)
    if len(actions) != 1 or not actions[0].strip():
        error_msg = f"Expected exactly 1 nonempty action, found {len(actions)}."
        if (template_kwargs or {}).get("finish_reason") == "length":
            error_msg += " Generation stopped at a token limit (finish_reason=length)."
        raise FormatError(
            {
                "role": "user",
                "content": Template(format_error_template, undefined=StrictUndefined).render(
                    actions=actions, error=error_msg, **(template_kwargs or {})
                ),
                "extra": {
                    "interrupt_type": "FormatError",
                    "n_actions": len(actions),
                    "model_response": content,
                },
            }
        )
    return [{"command": action} for action in actions]


def format_observation_messages(
    outputs: list[dict],
    *,
    observation_template: str,
    template_vars: dict | None = None,
) -> list[dict]:
    """Format execution outputs into user observation messages."""
    results = []
    for output in outputs:
        content = Template(observation_template, undefined=StrictUndefined).render(
            output=output, **(template_vars or {})
        )
        msg: dict = {
            "role": "user",
            "content": content,
            "extra": {
                "raw_output": output.get("output", ""),
                "returncode": output.get("returncode"),
                "timestamp": time.time(),
                "exception_info": output.get("exception_info"),
                **output.get("extra", {}),
            },
        }
        results.append(msg)
    return results
