import json
import logging
import os
import time
from importlib import import_module
from typing import Any
from urllib.parse import urlsplit

import requests
from pydantic import BaseModel, Field

from minisweagent.environments.targets import TARGETS, Target
from minisweagent.exceptions import FormatError
from minisweagent.models.actions_text import completion_diagnostics, format_observation_messages, parse_regex_actions

logger = logging.getLogger("llamacpp_model")

DEFAULT_CHECK_TIMEOUT = 3.0
_RETRY_STATUS_CODES = {429, 502, 503, 504}
_RETRY_REQUEST_EXCEPTIONS = (requests.exceptions.ConnectionError, requests.exceptions.Timeout)
_MAX_ATTEMPTS = 3


def normalize_base_url(base_url: str) -> str:
    api_root = base_url.rstrip("/")
    parsed_url = urlsplit(api_root)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("base_url must be an absolute HTTP(S) URL")
    if parsed_url.username is not None or parsed_url.password is not None:
        raise ValueError("base_url must not contain credentials")
    if parsed_url.query or parsed_url.fragment:
        raise ValueError("base_url must not contain a query string or fragment")
    return api_root if api_root.endswith("/v1") else f"{api_root}/v1"


class LlamaCppError(RuntimeError):
    """Base error raised by the local llama.cpp adapter."""


class LlamaCppHTTPError(LlamaCppError):
    """The llama.cpp server returned an unsuccessful HTTP response."""


class LlamaCppProtocolError(LlamaCppError):
    """The llama.cpp server returned a malformed successful response."""


def configure_session(
    session: requests.Session, api_key_env: str | None = None, *, verify_ssl: bool = True
) -> requests.Session:
    """Use only explicitly configured credentials; serialize the variable name, never its value."""
    session.trust_env = False
    session.verify = verify_ssl
    if api_key_env is not None:
        token = os.environ.get(api_key_env, "")
        if not token or not token.isascii() or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in token):
            raise ValueError(
                f"api_key_env {api_key_env!r} must name a nonempty environment variable containing a token"
            )
        session.headers["Authorization"] = f"Bearer {token}"
    return session


class LlamaCppModelConfig(BaseModel, extra="forbid"):
    model_name: str = "local"
    base_url: str = Field(default="http://127.0.0.1:8080/v1", min_length=1)
    request_timeout: float | None = Field(default=600, gt=0, allow_inf_nan=False)
    """Seconds without response bytes; null permits unlimited silence."""
    connect_timeout: float | None = Field(default=10, gt=0, allow_inf_nan=False)
    api_key_env: str | None = Field(default=None, min_length=1)
    verify_ssl: bool = True
    context_window: int | None = Field(default=None, gt=0)
    context_margin: int = Field(default=128, ge=0)
    token_counter: str | None = None
    """Optional module:function accepting the complete chat payload and returning an exact token count."""
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    action_regex: str | None = None
    format_error_template: str = (
        "{{error}} Respond with exactly one fenced {{target.language}} block containing the next action."
    )
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )


class LlamaCppModel:
    def __init__(self, *, session: requests.Session | None = None, **kwargs):
        self.config = LlamaCppModelConfig(**kwargs)
        self.session = configure_session(
            session or requests.Session(), self.config.api_key_env, verify_ssl=self.config.verify_ssl
        )
        self._api_url = f"{normalize_base_url(self.config.base_url)}/chat/completions"

    @property
    def context_window(self) -> int:
        if self.config.context_window is None:
            data = self._context_request("props", model=self.config.model_name)
            settings = data.get("default_generation_settings")
            size = settings.get("n_ctx") if isinstance(settings, dict) else None
            if type(size) is not int or size <= 0:
                raise LlamaCppProtocolError("Set model.context_window to the server's actual context capacity")
            self.config.context_window = size
        return self.config.context_window

    def _context_request(
        self, path: str, payload: dict | None = None, *, optional: bool = False, **params
    ) -> dict | None:
        url = f"{self._api_url.removesuffix('/v1/chat/completions')}/{path}"
        with self.session.request(
            "GET" if payload is None else "POST",
            url,
            json=payload,
            params=params,
            timeout=self._timeout,
            allow_redirects=False,
        ) as response:
            if response.status_code in {404, 405, 501}:
                if optional:
                    return None
                raise LlamaCppError(
                    f"Endpoint /{path} unavailable: exact context budgeting requires llama.cpp's /props, "
                    "/v1/chat/completions/input_tokens or /apply-template tokenization, "
                    "or model.context_window plus a model.token_counter hook"
                )
            if response.status_code != 200:
                raise self._http_error(response)
            data = response.json()
        if not isinstance(data, dict):
            raise LlamaCppProtocolError(f"/{path} must return a JSON object")
        return data

    def _payload(
        self, messages: list[dict], *, max_tokens: int | None = None, rebuild_cache: bool = False, **kwargs
    ) -> dict:
        payload = (
            self.config.model_kwargs
            | kwargs
            | {
                "model": self.config.model_name,
                "messages": self._prepare_messages_for_api(messages),
                "stream": True,
            }
        )
        if max_tokens is not None:
            key = "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"
            for name in ("max_tokens", "max_completion_tokens", "n_predict"):
                payload.pop(name, None)
            payload[key] = max_tokens
        if rebuild_cache and self.config.token_counter is None:
            payload["cache_prompt"] = False
        return payload

    def count_tokens(self, messages: list[dict], **kwargs) -> int:
        """Count the actual chat template, including tool definitions and generation prefix."""
        payload = self._payload(messages, **kwargs)
        if self.config.token_counter:
            module, name = self.config.token_counter.split(":", 1)
            count = getattr(import_module(module), name)(payload)
        else:
            data = self._context_request("v1/chat/completions/input_tokens", payload, optional=True)
            if data is not None:
                count = data.get("input_tokens")
            else:
                data = self._context_request("apply-template", payload)
                if "n_tokens" in data:
                    count = data["n_tokens"]
                else:
                    if not isinstance(data.get("prompt"), (str, list)):
                        raise LlamaCppProtocolError("/apply-template must return n_tokens or a prompt")
                    tokens = self._context_request(
                        "tokenize",
                        {
                            "model": self.config.model_name,
                            "content": data["prompt"],
                            "add_special": True,
                            "parse_special": True,
                        },
                    ).get("tokens")
                    if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
                        raise LlamaCppProtocolError("/tokenize must return a list of token IDs")
                    count = len(tokens)
        if type(count) is not int or count < 0:
            raise LlamaCppProtocolError("Token counter must return a nonnegative integer")
        return count

    def output_budget(self, input_tokens: int) -> int:
        available = self.context_window - input_tokens - self.config.context_margin
        limits = [self.config.model_kwargs.get(key) for key in ("max_tokens", "max_completion_tokens", "n_predict")]
        return min([available, *[value for value in limits if type(value) is int and value > 0]])

    @property
    def _timeout(self) -> tuple[float | None, float | None]:
        return (self.config.connect_timeout, self.config.request_timeout)

    @staticmethod
    def _response_detail(response: requests.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            body = response.text
        if isinstance(body, dict) and "error" in body:
            body = body["error"]
        if isinstance(body, dict):
            body = ", ".join(f"{key}={body[key]}" for key in ("message", "type", "code") if key in body)
        detail = body if isinstance(body, str) else repr(body)
        return detail.strip().replace("\n", " ")[:1000] or response.reason or "no response body"

    def _http_error(self, response: requests.Response) -> LlamaCppHTTPError:
        return LlamaCppHTTPError(
            f"llama.cpp server returned HTTP {response.status_code}: {self._response_detail(response)}"
        )

    def check_connection(self, timeout: float = DEFAULT_CHECK_TIMEOUT) -> None:
        response = self.session.get(
            f"{self._api_url.removesuffix('/chat/completions')}/models", timeout=timeout, allow_redirects=False
        )
        if response.status_code != 200:
            raise self._http_error(response)
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise LlamaCppProtocolError("llama.cpp model list is missing a 'data' array")
        if not any(isinstance(item, dict) and item.get("id") == self.config.model_name for item in data["data"]):
            raise LlamaCppError(f"Model {self.config.model_name!r} is not available at {self.config.base_url}")

    def _request(self, payload: dict, *, attempts: int = _MAX_ATTEMPTS) -> requests.Response:
        for attempt in range(1, attempts + 1):
            try:
                response = self.session.post(
                    self._api_url,
                    json=payload,
                    timeout=self._timeout,
                    stream=True,
                    # Never forward prompts to a redirect target.
                    allow_redirects=False,
                )
            except _RETRY_REQUEST_EXCEPTIONS as e:
                if attempt == attempts:
                    raise LlamaCppError(
                        f"llama.cpp request failed after {attempts} attempts: {type(e).__name__}: {e}"
                    ) from e
                logger.warning(
                    "Transient llama.cpp connection failure (%s), retrying attempt %d/%d",
                    type(e).__name__,
                    attempt + 1,
                    attempts,
                )
                time.sleep(2 ** (attempt - 1))
                continue
            except requests.exceptions.RequestException as e:
                raise LlamaCppError(f"llama.cpp request failed without retry: {type(e).__name__}: {e}") from e

            if response.status_code in _RETRY_STATUS_CODES:
                if attempt == attempts:
                    with response:
                        raise self._http_error(response)
                response.close()
                logger.warning(
                    "Transient llama.cpp HTTP %d, retrying attempt %d/%d",
                    response.status_code,
                    attempt + 1,
                    attempts,
                )
                time.sleep(2 ** (attempt - 1))
                continue
            if not 200 <= response.status_code < 300:
                with response:
                    raise self._http_error(response)
            return response
        raise AssertionError("unreachable")

    @staticmethod
    def _read_response(response: requests.Response) -> dict:
        """Collect SSE deltas; socket read timeouts measure silence, not total generation time."""
        if "text/event-stream" not in response.headers.get("Content-Type", ""):
            try:
                return response.json()
            except ValueError as e:
                raise LlamaCppProtocolError("llama.cpp returned invalid JSON") from e
        response.encoding = "utf-8"
        result, parts, reasoning, event = {}, [], [], []
        role, finish_reason = "assistant", None
        for line in response.iter_lines(decode_unicode=True):
            if line.startswith("data:"):
                event.append(line[5:].lstrip())
            elif not line and event:
                data, event = "\n".join(event), []
                if data == "[DONE]":
                    if not isinstance(finish_reason, str):
                        raise LlamaCppProtocolError("Stream ended without a finish reason")
                    result["choices"] = [
                        {
                            "message": {
                                "role": role,
                                "content": "".join(parts),
                                "reasoning_content": "".join(reasoning),
                            },
                            "finish_reason": finish_reason,
                        }
                    ]
                    return result
                try:
                    chunk = json.loads(data)
                except ValueError as e:
                    raise LlamaCppProtocolError("Invalid JSON in chat completion stream") from e
                if not isinstance(chunk, dict) or "error" in chunk or not isinstance(chunk.get("choices"), list):
                    raise LlamaCppProtocolError("Invalid chat completion stream event")
                result.update({k: v for k, v in chunk.items() if k != "choices"})
                for choice in chunk["choices"]:
                    if not isinstance(choice, dict) or not isinstance(choice.get("delta", {}), dict):
                        raise LlamaCppProtocolError("Invalid stream choice/delta")
                    if choice.get("index", 0) != 0:
                        continue
                    delta = choice.get("delta", {})
                    role = delta.get("role", role)
                    content = delta.get("content")
                    if content is not None:
                        if not isinstance(content, str):
                            raise LlamaCppProtocolError("Stream delta content must be text")
                        parts.append(content)
                    thought = delta.get("reasoning_content", delta.get("reasoning"))
                    if thought is not None:
                        if not isinstance(thought, str):
                            raise LlamaCppProtocolError("Stream reasoning must be text")
                        reasoning.append(thought)
                    finish_reason = choice.get("finish_reason") or finish_reason
        raise LlamaCppProtocolError("Chat completion stream ended prematurely")

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict[str, str]]:
        prepared = []
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise LlamaCppError(f"Message {index} must be an object with a role and text content")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise LlamaCppError(f"Message {index} must have a supported role and text content")
            prepared.append({"role": role, "content": content})
        return prepared

    @staticmethod
    def _assistant_content(response: dict) -> tuple[str, str | None]:
        if not isinstance(response, dict):
            raise LlamaCppProtocolError("llama.cpp response must be a JSON object")
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LlamaCppProtocolError("llama.cpp response is missing a non-empty 'choices' array")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise LlamaCppProtocolError("llama.cpp response choices[0] is missing a 'message' object")
        message = choice["message"]
        if message.get("role", "assistant") != "assistant":
            raise LlamaCppProtocolError("llama.cpp response choices[0].message has a non-assistant role")
        content = message.get("content")
        if content is None and isinstance(message.get("reasoning_content", message.get("reasoning")), str):
            content = ""
        if not isinstance(content, str):
            raise LlamaCppProtocolError("llama.cpp response choices[0].message is missing text 'content'")
        finish_reason = choice.get("finish_reason")
        return content, finish_reason if isinstance(finish_reason, str) else None

    def complete(
        self,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        rebuild_cache: bool = False,
        attempts: int = _MAX_ATTEMPTS,
        **kwargs,
    ) -> dict:
        """One primary-model completion; compaction bypasses action parsing and execution."""
        payload = self._payload(messages, max_tokens=max_tokens, rebuild_cache=rebuild_cache, **kwargs)
        started = time.perf_counter()
        with self._request(payload, attempts=attempts) as response:
            response_json = self._read_response(response)
        elapsed = time.perf_counter() - started
        content, finish_reason = self._assistant_content(response_json)
        reply = response_json["choices"][0]["message"]
        reasoning = reply.get("reasoning_content", reply.get("reasoning")) or ""
        if not isinstance(reasoning, str):
            raise LlamaCppProtocolError("Response reasoning must be text when present")
        usage, timings = response_json.get("usage") or {}, response_json.get("timings") or {}
        if not isinstance(usage, dict) or not isinstance(timings, dict):
            raise LlamaCppProtocolError("Response usage and timings must be objects when present")
        generated = usage.get("completion_tokens", timings.get("predicted_n"))
        extra = {
            "response": response_json,
            "usage": usage,
            "timings": timings,
            "finish_reason": finish_reason,
            "metrics": {
                "latency_seconds": elapsed,
                "prefill_tokens": timings.get("prompt_n"),
                "prefill_ms": timings.get("prompt_ms"),
                "decode_tokens_per_second": timings.get("predicted_per_second")
                or (
                    generated * 1000 / timings["predicted_ms"]
                    if isinstance(generated, (int, float))
                    and isinstance(timings.get("predicted_ms"), (int, float))
                    and timings["predicted_ms"] > 0
                    else None
                ),
                "effective_tokens_per_second": generated / elapsed
                if isinstance(generated, (int, float)) and elapsed
                else None,
                "output_limit": payload.get("max_completion_tokens", payload.get("max_tokens")),
            },
            "timestamp": time.time(),
        }
        return {
            "role": "assistant",
            "content": content,
            "reasoning_content": reasoning,
            "extra": extra,
        }

    def query(self, messages: list[dict[str, str]], *, target: Target = TARGETS["python"], **kwargs) -> dict:
        message = self.complete(messages, **kwargs)
        try:
            message["extra"]["actions"] = self.parse_actions(
                message["content"], target=target, finish_reason=message["extra"]["finish_reason"]
            )
        except FormatError as e:
            e.messages[0]["extra"].update(message["extra"], reasoning_content=message["reasoning_content"])
            if message["extra"]["finish_reason"] == "length":
                e.messages[0]["content"] += (
                    f"\n{completion_diagnostics(message)}. Reply limits include reasoning and text."
                )
            raise
        return message

    def parse_actions(
        self, content: str, *, target: Target = TARGETS["python"], finish_reason: str | None = None
    ) -> list[dict]:
        return parse_regex_actions(
            content,
            action_regex=self.config.action_regex if self.config.action_regex is not None else target.action_regex,
            format_error_template=self.config.format_error_template,
            template_kwargs={"finish_reason": finish_reason, "target": target},
        )

    def format_message(self, **kwargs) -> dict:
        if not isinstance(kwargs.get("content"), str):
            raise LlamaCppError("Messages must contain text content")
        return kwargs

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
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
                }
            }
        }

    def close(self) -> None:
        self.session.close()
