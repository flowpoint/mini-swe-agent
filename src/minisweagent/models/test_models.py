import logging
import time
from typing import Any

from pydantic import BaseModel

from minisweagent.models.actions_text import format_observation_messages


def make_output(content: str, actions: list[dict]) -> dict:
    """Helper to create an output dict for DeterministicModel.

    Args:
        content: The response content string
        actions: List of action dicts, e.g., [{"command": "echo hello"}]
    """
    return {
        "role": "assistant",
        "content": content,
        "extra": {"actions": actions, "timestamp": time.time()},
    }


def _process_test_actions(actions: list[dict]) -> bool:
    """Process special test actions. Returns True if the query should be retried."""
    for action in actions:
        if "raise" in action:
            raise action["raise"]
        cmd = action.get("command", "")
        if cmd.startswith("/sleep "):
            time.sleep(float(cmd.split("/sleep ")[1]))
            return True
        if cmd.startswith("/warning"):
            logging.warning(cmd.split("/warning")[1])
            return True
    return False


class DeterministicModelConfig(BaseModel, extra="forbid"):
    outputs: list[dict]
    """List of exact output messages to return in sequence."""
    model_name: str = "deterministic"
    context_window: int = 1000000
    context_margin: int = 0
    model_kwargs: dict = {}
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""


class DeterministicModel:
    def __init__(self, **kwargs):
        """Initialize with a list of output messages to return in sequence."""
        self.config = DeterministicModelConfig(**kwargs)
        self.current_index = -1

    @property
    def context_window(self) -> int:
        return self.config.context_window

    def count_tokens(self, messages: list[dict], **kwargs) -> int:
        """The deterministic test model uses a byte vocabulary."""
        return sum(len(m["content"].encode("utf-8")) for m in messages)

    def output_budget(self, input_tokens: int) -> int:
        return self.context_window - input_tokens

    def complete(self, messages: list[dict], **kwargs) -> dict:
        message = self.query(messages, **kwargs)
        return message | {"extra": {"finish_reason": "stop", **message.get("extra", {})}}

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        self.current_index += 1
        output = self.config.outputs[self.current_index]
        if _process_test_actions(output.get("extra", {}).get("actions", [])):
            return self.query(messages, **kwargs)
        return output

    def format_message(self, **kwargs) -> dict:
        return kwargs

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into observation messages."""
        return format_observation_messages(
            outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }
