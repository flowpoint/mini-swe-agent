"""Basic agent class. See https://mini-swe-agent.com/latest/advanced/control_flow/ for visual explanation
or https://minimal-agent.com for a tutorial on the basic building principles.
"""

import json
import logging
import math
import time
import traceback
from collections import Counter
from importlib import import_module
from pathlib import Path

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel, Field, field_serializer, model_validator

from minisweagent import Environment, Model, __version__
from minisweagent.agents.compaction import compact, context_error
from minisweagent.exceptions import (
    FormatError,
    InterruptAgentFlow,
    LimitsExceeded,
    TimeExceeded,
    UserInterruption,
)
from minisweagent.utils.serialize import atomic_write, recursive_merge


class AgentConfig(BaseModel, extra="forbid"):
    """Check the config files in minisweagent/config for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = Field(default=0, ge=0)
    """Maximum number of model calls; 0 means unlimited."""
    compaction_trigger: float = Field(default=0.75, gt=0, lt=1)
    compaction_target: float = Field(default=0.25, gt=0, lt=1)
    min_action_tokens: int = Field(default=1024, ge=1)
    """Compact early when less generation room remains; bounded by the reply ceiling and context capacity."""
    compaction_kwargs: dict = Field(default_factory=dict)
    """Primary-model API overrides for compaction only, e.g. server-supported reasoning controls."""

    wall_time_limit_seconds: int = 0
    """Stop agent after this many seconds of wall-clock time. 0 means no limit."""
    max_consecutive_format_errors: int = 3
    """Exit after this many format errors in a row (0 = no limit)."""
    output_path: Path | None = None
    """Save the trajectory to this path."""
    audit_timeout: float = Field(default=0.0, ge=0)
    """Seconds to audit each command: 0 runs immediately; infinity requires explicit continuation."""

    @model_validator(mode="after")
    def check_compaction(self):
        if self.compaction_target >= self.compaction_trigger:
            raise ValueError("compaction_target must be below compaction_trigger")
        return self

    @field_serializer("audit_timeout", when_used="json")
    def serialize_audit_timeout(self, value: float) -> float | str:
        return "inf" if math.isinf(value) else value


class DefaultAgent:
    def __init__(self, model: Model, env: Environment, *, config_class: type = AgentConfig, **kwargs):
        """See the `AgentConfig` class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        self.messages: list[dict] = []
        self._active_messages: list[dict] = []
        self._active_offset = 0
        self._history_tokens = 0
        self.compactions: list[dict] = []
        self.model = model
        self.env = env
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        self.n_calls = 0
        self.n_consecutive_format_errors = 0
        self._start_time = time.time()

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {
                "n_model_calls": self.n_calls,
                "elapsed_seconds": int(time.time() - self._start_time),
            },
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)  # set log level to debug to see
        if self.compactions and self.compactions[-1].get("awaiting_prefill"):
            for message in messages:
                if metrics := message.get("extra", {}).get("metrics"):
                    self.compactions[-1].update(resume_metrics=metrics, awaiting_prefill=False)
                    break
        self.messages.extend(messages)
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def run(self, task: str = "", **kwargs) -> dict:
        """Run step() until agent is finished. Returns dictionary with exit_status, submission keys."""
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages = []
        self._active_messages, self._active_offset, self.compactions = [], 0, []
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        )
        while True:
            try:
                self.step()
                self.n_consecutive_format_errors = 0  # reset on any clean step
            except FormatError as e:
                self.n_consecutive_format_errors += 1
                if 0 < self.config.max_consecutive_format_errors <= self.n_consecutive_format_errors:
                    self.add_messages(
                        *e.messages,
                        {
                            "role": "exit",
                            "content": "RepeatedFormatError",
                            "extra": {"exit_status": "RepeatedFormatError", "submission": ""},
                        },
                    )
                else:
                    self.add_messages(*e.messages)
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except KeyboardInterrupt:
                self.add_messages({"role": "exit", "content": "Interrupted", "extra": {"exit_status": "Interrupted"}})
                raise
            except Exception as e:
                self.handle_uncaught_exception(e)
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """Query the LM, execute actions."""
        return self.execute_actions(self.query())

    @property
    def active_messages(self) -> list[dict]:
        return self._active_messages + self.messages[self._active_offset :]

    def query(self) -> dict:
        """Compact synchronously, then sample within the shared context budget."""
        self._check_limits()
        self._history_tokens = 0
        self._active_messages = self.compact(self.active_messages)
        self._active_offset = len(self.messages)
        self.save(self.config.output_path)
        self._check_limits()
        rebuild_cache = bool(self.compactions and self.compactions[-1].get("awaiting_prefill"))
        ceiling = int(self.model.context_window * self.config.compaction_trigger) - self.model.config.context_margin
        output_tokens = min(self.model.output_budget(0), ceiling - self._history_tokens)
        while output_tokens > 0:
            input_tokens = self.model.count_tokens(
                self._active_messages, max_tokens=output_tokens, rebuild_cache=rebuild_cache
            )
            available = min(self.model.output_budget(input_tokens), ceiling - max(input_tokens, self._history_tokens))
            if output_tokens <= available:
                break
            output_tokens = available
        if output_tokens < 1:
            raise context_error(
                "Active prompt leaves no generation headroom within model.context_window; history retained."
            )
        self.n_calls += 1
        message = self.model.query(
            self._active_messages,
            target=self.env.target,
            max_tokens=output_tokens,
            rebuild_cache=rebuild_cache,
        )
        self.add_messages(message)
        return message

    def _check_limits(self) -> None:
        if 0 < self.config.step_limit <= self.n_calls:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )

    def compact(self, messages: list[dict]) -> list[dict]:
        """Replace active history with one global memory; full history remains saved."""
        return compact(self, messages)

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""
        outputs = []
        try:
            for action in message.get("extra", {}).get("actions", []):
                outputs.append(self.execute_action(action))
        finally:
            result = self.add_messages(
                *self.model.format_observation_messages(message, outputs, self.get_template_vars())
            )
        return result

    def execute_action(self, action: dict) -> dict:
        self.audit(action)
        return self.env.execute(action)

    def audit(self, action: dict) -> None:
        """Per-command hook; concurrent auditors can send SIGINT to interrupt the CLI."""
        if self.config.audit_timeout == 0:
            return
        print(f"Audit ({self.config.audit_timeout:g}s; Ctrl-C to interrupt): {action['command']}", flush=True)
        if math.isinf(self.config.audit_timeout):
            self.confirm_action(action)
        else:
            time.sleep(self.config.audit_timeout)

    def confirm_action(self, action: dict) -> None:
        reason = (
            import_module("minisweagent.agents.prompt_user")
            ._multiline_prompt("Submit an empty message to continue, or explain why this command should not run:\n> ")
            .strip()
        )
        if reason:
            raise UserInterruption(
                {
                    "role": "user",
                    "content": f"Command not executed: {reason}",
                    "extra": {"interrupt_type": "UserRejection"},
                }
            )

    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible nested dictionary for saving."""
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        usage = Counter()
        for message in [*self.messages, *(event.get("response", {}) for event in self.compactions)]:
            if isinstance(reported := message.get("extra", {}).get("usage"), dict):
                usage.update({k: v for k, v in reported.items() if type(v) is int})
        agent_data = {
            "info": {
                "model_stats": {
                    "api_calls": self.n_calls,
                    "elapsed_seconds": int(time.time() - self._start_time),
                    "usage": dict(usage),
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "mini_version": __version__,
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            "messages": self.messages,
            "active_messages": self.active_messages,
            "compactions": self.compactions,
            "trajectory_format": "mini-swe-agent-1.1",
        }
        return recursive_merge(agent_data, self.model.serialize(), self.env.serialize(), *extra_dicts)

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory of the agent to a file if path is given. Returns full serialized data.
        You can pass additional dictionaries with extra data to be (recursively) merged into the output data.
        """
        data = self.serialize(*extra_dicts)
        if path:
            atomic_write(path, json.dumps(data, indent=2))
        return data
