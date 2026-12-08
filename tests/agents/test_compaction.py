import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import ContextLimitExceeded, FormatError, LimitsExceeded
from minisweagent.models.llamacpp_model import LlamaCppError, LlamaCppHTTPError, LlamaCppModel, LlamaCppProtocolError
from minisweagent.models.test_models import DeterministicModel, make_output


def chat_prompt(payload: dict) -> str:
    return (
        json.dumps({key: payload[key] for key in ("messages", "tools") if key in payload}, ensure_ascii=False)
        + "<assistant>"
    )


def count_payload(payload: dict) -> int:
    return len(chat_prompt(payload).encode()) + 1


@pytest.fixture
def context_api():
    state = {
        "context": 16384,
        "responses": [],
        "calls": [],
        "saved_before_request": None,
        "routes": {},
        "template": chat_prompt,
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.reply({"default_generation_settings": {"n_ctx": state["context"]}})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"].append((self.path, payload))
            if self.path in state["routes"]:
                status, body = state["routes"][self.path]
                self.reply(body, status=status)
            elif self.path in {"/v1/chat/completions/input_tokens", "/tokenize"} and state.get("no_tokenizer"):
                self.reply({}, status=404)
            elif self.path == "/v1/chat/completions/input_tokens":
                self.reply({"input_tokens": len(state["template"](payload).encode()) + 1})
            elif self.path == "/apply-template":
                prompt = state["template"](payload)
                self.reply(
                    {"n_tokens": len(prompt.encode()) + 1} if state.get("template_count") else {"prompt": prompt}
                )
            elif self.path == "/tokenize":
                assert payload["add_special"] and payload["parse_special"]
                self.reply({"tokens": [0, *payload["content"].encode()]})
            else:
                assert self.path == "/v1/chat/completions"
                if path := state.get("trajectory"):
                    state["saved_before_request"] = json.loads(path.read_text())
                if state.get("failure"):
                    self.reply({"error": "generation unavailable"}, status=503)
                    return
                content, reason, finish = state["responses"].pop(0)
                cap = payload.get("max_completion_tokens", payload.get("max_tokens"))
                if reason == "fill generation budget":
                    reason = "x" * (cap - len(content.encode()))
                if state.get("enforce_cap") and len((reason + content).encode()) > cap:
                    reason = reason.encode()[:cap].decode(errors="ignore")
                    content = content.encode()[: max(0, cap - len(reason.encode()))].decode(errors="ignore")
                    finish = "length"
                self.reply(
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": content, "reasoning_content": reason},
                                "finish_reason": finish,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(state["template"](payload).encode()) + 1,
                            "completion_tokens": len((content + reason).encode()),
                            "completion_tokens_details": {"reasoning_tokens": len(reason.encode())},
                        },
                        "timings": {
                            "prompt_n": len(state["template"](payload).encode()) + 1,
                            "prompt_ms": 20,
                            "predicted_per_second": 500,
                        },
                    }
                )

        def reply(self, body, status=200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        model = LlamaCppModel(base_url=f"http://127.0.0.1:{server.server_port}", model_name="primary")
        yield model, state
        model.close()
        server.shutdown()
        thread.join()


def history() -> list[dict]:
    return [
        {"role": "system", "content": "Immutable instructions; tool: run Python. Preserve this verbatim."},
        {"role": "user", "content": "Beginning: identifier λ-17; no network; fix regression. " + "data " * 770},
        {
            "role": "assistant",
            "content": "Middle: attempted fix A failed because of encoding. " + "evidence " * 430,
            "reasoning_content": "Failure A implies we must preserve Unicode.",
        },
        {
            "role": "user",
            "content": "End: test returned 1; still need fix B and tests. " + "result " * 600,
            "extra": {"returncode": 1, "output_path": "/logs/test.log"},
        },
    ]


def new_agent(tmp_path, model, **kwargs):
    return DefaultAgent(
        model,
        LocalEnvironment(output_dir=tmp_path / "outputs"),
        system_template="system",
        instance_template="{{task}}",
        output_path=tmp_path / "history.json",
        **kwargs,
    )


def inference_calls(state):
    return [payload for path, payload in state["calls"] if path == "/v1/chat/completions"]


def test_global_compaction_and_resume_preserve_history_tools_and_metrics(tmp_path: Path, context_api):
    model, state = context_api
    tools = [{"type": "function", "function": {"name": "inspect", "description": "unaltered tool definition"}}]
    model.config.model_kwargs = {"tools": tools}
    agent = new_agent(tmp_path, model)
    agent.messages = history()
    original = copy.deepcopy(agent.messages)
    summary = "[messages 1-3] λ-17: no network. A failed on encoding; preserve Unicode. Test exit=1 (/logs/test.log). Pending: B, tests."
    state.update(
        trajectory=agent.config.output_path,
        responses=[(summary, "Global synthesis.", "stop"), ("```python\nprint('resumed')\n```", "", "stop")],
    )
    message = agent.query()
    assert len(inference_calls(state)) == 2
    compaction, resumed = inference_calls(state)
    assert compaction["model"] == resumed["model"] == "primary"
    assert compaction["tools"] == resumed["tools"] == tools
    assert compaction["messages"][0] == resumed["messages"][0] == original[0]
    for index, old in enumerate(original[1:], 1):
        assert old["content"] in compaction["messages"][index]["content"]
        assert f"trajectory message {index}" in compaction["messages"][index]["content"]
    assert "Failure A implies" in compaction["messages"][2]["content"]
    assert "evenly across the whole history" in compaction["messages"][-1]["content"]
    assert compaction["tool_choice"] == "none" and resumed["cache_prompt"] is False
    assert summary in resumed["messages"][1]["content"] and len(resumed["messages"]) == 2
    assert agent.messages[: len(original)] == original
    assert message["extra"]["actions"] == [{"command": "print('resumed')"}]
    for payload in inference_calls(state):
        assert count_payload(payload) + payload["max_tokens"] + model.config.context_margin <= state["context"]
    event = agent.compactions[0]
    assert event["status"] == "accepted" and event["after_tokens"] <= state["context"] // 4
    assert event["compression_ratio"] == event["before_tokens"] / event["after_tokens"]
    assert event["latency_seconds"] > 0
    assert event["resume_metrics"]["prefill_ms"] == 20
    assert event["response"]["extra"]["metrics"]["decode_tokens_per_second"] == 500
    assert event["response"]["extra"]["metrics"]["effective_tokens_per_second"] > 0
    saved = agent.save(agent.config.output_path)
    assert saved["messages"][: len(original)] == original
    assert saved["active_messages"] == agent.active_messages
    assert saved["info"]["model_stats"]["api_calls"] == 2
    assert state["saved_before_request"]["messages"] == original
    assert state["saved_before_request"]["compactions"][0]["status"] == "accepted"
    assert len(agent.compact(agent.active_messages)) == 3
    assert len(inference_calls(state)) == 2
    assert agent.execute_actions(message)[0]["extra"]["raw_output"] == "resumed\n"


@pytest.mark.parametrize(("ceiling", "minimum"), [(8192, 1024), (512, 512)])
def test_compaction_precedes_a_starved_action_budget(tmp_path: Path, context_api, ceiling, minimum):
    model, state = context_api
    model.config.model_kwargs = {"max_tokens": ceiling}
    agent = new_agent(tmp_path, model)
    agent.messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "evidence " * 1300}]
    state.update(
        enforce_cap=True,
        responses=[
            ("Task and evidence retained; next step pending.", "", "stop"),
            ("```python\nprint('ready')\n```", "reason " * 50, "stop"),
        ],
    )
    agent.query()
    assert len(agent.compactions) == 1
    assert agent.compactions[0]["source_tokens"] + 128 < state["context"] * agent.config.compaction_trigger
    compaction, resumed = inference_calls(state)
    assert "evidence " * 1300 in compaction["messages"][1]["content"]
    assert minimum <= resumed["max_tokens"] <= ceiling
    assert agent.messages[-1]["extra"]["actions"] == [{"command": "print('ready')"}]


def test_compaction_generation_budget_is_separate_from_memory_size(tmp_path: Path, context_api):
    model, state = context_api
    model.config.model_kwargs = {"max_tokens": 256}
    agent = new_agent(tmp_path, model)
    agent.messages = [{"role": "system", "content": "rule " * 640}, {"role": "user", "content": "fact " * 1800}]
    original = copy.deepcopy(agent.messages)
    state.update(
        enforce_cap=True,
        responses=[
            ("Facts and pending work retained.", "analysis " * 120, "stop"),
            ("```python\npass\n```", "", "stop"),
        ],
    )
    agent.query()
    event = agent.compactions[0]
    assert event["output_limit"] > event["response"]["extra"]["usage"]["completion_tokens"] > event["memory_limit"]
    assert event["after_tokens"] <= event["target_tokens"]
    assert event["status"] == "accepted" and len(inference_calls(state)) == 2
    assert agent.messages[:2] == original
    compaction, resumed = inference_calls(state)
    assert compaction["max_tokens"] == event["output_limit"] and resumed["max_tokens"] == 256
    assert compaction["messages"][0] == resumed["messages"][0] == original[0]
    assert "including any reasoning" in compaction["messages"][-1]["content"]
    assert agent.messages[-1]["extra"]["actions"] == [{"command": "pass"}]


def test_compaction_sampling_overrides_are_counted_and_do_not_change_actions(tmp_path: Path, context_api):
    model, state = context_api
    model.config.model_kwargs = {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"}
    overrides = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none", "max_tokens": 1000}
    agent = new_agent(tmp_path, model, compaction_kwargs=overrides)
    agent.messages = history()
    state["responses"] = [
        ("Facts, failed fix A, and pending fix B retained.", "", "stop"),
        ("```python\npass\n```", "", "stop"),
    ]
    agent.query()
    compaction, resumed = inference_calls(state)
    assert all(compaction[key] == value for key, value in overrides.items())
    assert resumed["chat_template_kwargs"] == {"enable_thinking": True} and resumed["reasoning_effort"] == "high"
    assert agent.config.compaction_kwargs == overrides and model.config.model_kwargs["reasoning_effort"] == "high"
    for index, (path, payload) in enumerate(state["calls"]):
        if path == "/v1/chat/completions":
            assert state["calls"][index - 1] == ("/v1/chat/completions/input_tokens", payload)


def test_length_errors_expose_reasoning_usage_and_preserve_alias(tmp_path: Path, context_api):
    model, state = context_api
    state["routes"]["/v1/chat/completions"] = (
        200,
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": None, "reasoning": "still thinking"},
                    "finish_reason": "length",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 13,
                "completion_tokens_details": {"reasoning_tokens": 13},
            },
        },
    )
    with pytest.raises(FormatError) as error:
        model.query([{"role": "user", "content": "test"}], max_tokens=32)
    assert error.value.messages[0]["extra"]["reasoning_content"] == "still thinking"
    for detail in (
        "finish_reason=length",
        "output_limit=32",
        "completion_tokens=13",
        "reasoning_tokens=13",
        "text_chars=0",
    ):
        assert detail in error.value.messages[0]["content"]
    agent = new_agent(tmp_path, model)
    agent.messages = history()
    with pytest.raises(ContextLimitExceeded) as error:
        agent.query()
    for detail in (
        "finish_reason=length",
        "completion_tokens=13",
        "reasoning_tokens=13",
        "counted_input=",
        "context_window=16384",
    ):
        assert detail in error.value.messages[0]["content"]
    saved = json.loads(agent.config.output_path.read_text())
    assert saved["compactions"][0]["response"]["reasoning_content"] == "still thinking"
    assert saved["compactions"][0]["status"] == "rejected" and saved["messages"] == history()
    assert len(inference_calls(state)) == 2


@pytest.mark.parametrize(
    ("counter", "limit_key"),
    [
        (counter, key)
        for counter in ("native", "template-count", "tokenize")
        for key in ("max_tokens", "max_completion_tokens", "n_predict")
    ],
)
def test_counts_match_final_payload_and_recount_changed_caps(tmp_path: Path, context_api, counter, limit_key):
    model, state = context_api
    model.config.model_kwargs = {
        limit_key: 32768,
        "tools": [{"type": "function", "function": {"name": "inspect"}}],
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True},
    }

    def budget_prompt(payload):
        cap = payload.get("max_completion_tokens", payload.get("max_tokens", payload.get("n_predict")))
        return chat_prompt(payload) + f"\nReasoning budget={cap}\n" + "budget " * (32768 // cap)

    state["template"] = budget_prompt
    if counter != "native":
        state["routes"]["/v1/chat/completions/input_tokens"] = (404, {})
        state["template_count"] = counter == "template-count"
    state["responses"] = [
        ("[1-3] Preserve λ-17; no network. A failed on encoding. Pending: B, tests.", "", "stop"),
        ("```python\npass\n```", "", "stop"),
    ]
    agent = new_agent(tmp_path, model)
    agent.messages = history()
    agent.query()
    assert len(inference_calls(state)) == 2
    count_route = "/v1/chat/completions/input_tokens" if counter == "native" else "/apply-template"
    cap_key = "max_completion_tokens" if limit_key == "max_completion_tokens" else "max_tokens"
    counted = []
    for path, payload in state["calls"]:
        if path == count_route:
            counted.append(payload)
        elif path == "/v1/chat/completions":
            assert counted[-1] == payload
            caps = [item[cap_key] for item in counted if cap_key in item and item[cap_key] != 32768]
            assert len(caps) > 1 and all(a > b for a, b in zip(caps, caps[1:]))
            assert "n_predict" not in payload
            assert payload["reasoning_effort"] == "high"
            assert payload["chat_template_kwargs"] == {"enable_thinking": True}
            assert payload["tools"] == model.config.model_kwargs["tools"]
            assert len(budget_prompt(payload).encode()) + 1 + payload[cap_key] + 128 <= state["context"]
            counted.clear()
    compaction, resumed = inference_calls(state)
    assert compaction["tool_choice"] == "none" and resumed["cache_prompt"] is False
    assert agent.compactions[0]["input_tokens"] == len(budget_prompt(compaction).encode()) + 1
    assert agent.compactions[0]["resume_metrics"]["prefill_tokens"] == len(budget_prompt(resumed).encode()) + 1
    paths = [path for path, _ in state["calls"]]
    assert ("/tokenize" in paths) == (counter == "tokenize")
    assert ("/apply-template" in paths) == (counter != "native")


@pytest.mark.parametrize(("status", "count"), [(404, 0), (405, 321), (501, 81)])
def test_missing_count_route_uses_template_count_or_exact_tokenization(context_api, status, count):
    model, state = context_api
    messages = [{"role": "user", "content": "Unicode λ; <special>"}]
    state["routes"]["/v1/chat/completions/input_tokens"] = (status, {})
    state["routes"]["/apply-template"] = (200, {"n_tokens": count, "prompt": "must not tokenize"})
    assert model.count_tokens(messages, max_tokens=123) == count
    assert [path for path, _ in state["calls"]] == ["/v1/chat/completions/input_tokens", "/apply-template"]
    assert state["calls"][0][1] == state["calls"][1][1]
    assert state["calls"][1][1]["max_tokens"] == 123
    del state["routes"]["/apply-template"]
    assert model.count_tokens(messages, max_tokens=321) == count_payload({"messages": messages})
    assert state["calls"][-1] == (
        "/tokenize",
        {"model": "primary", "content": chat_prompt(state["calls"][-2][1]), "add_special": True, "parse_special": True},
    )


@pytest.mark.parametrize(
    ("status", "route"),
    [
        (status, route)
        for status in (400, 401, 403, 422, 429, 500, 503)
        for route in ("/v1/chat/completions/input_tokens", "/apply-template")
    ],
)
def test_count_errors_do_not_fall_back(context_api, status, route):
    model, state = context_api
    if route == "/apply-template":
        state["routes"]["/v1/chat/completions/input_tokens"] = (404, {})
    state["routes"][route] = (status, {"error": "invalid count request"})
    with pytest.raises(LlamaCppHTTPError, match=f"HTTP {status}.*invalid count request"):
        model.count_tokens([{"role": "user", "content": "test"}], max_tokens=123)
    assert [path for path, _ in state["calls"]] == ["/v1/chat/completions/input_tokens"] + (
        [route] if route == "/apply-template" else []
    )


@pytest.mark.parametrize(
    ("count", "route", "key"),
    [
        (count, route, key)
        for count in (None, -1, True, 1.5, "12")
        for route, key in (("/v1/chat/completions/input_tokens", "input_tokens"), ("/apply-template", "n_tokens"))
    ],
)
def test_invalid_counts_do_not_fall_back(context_api, count, route, key):
    model, state = context_api
    if route == "/apply-template":
        state["routes"]["/v1/chat/completions/input_tokens"] = (404, {})
    state["routes"][route] = (200, {key: count, "prompt": "must not tokenize"})
    with pytest.raises(LlamaCppProtocolError, match="nonnegative integer"):
        model.count_tokens([{"role": "user", "content": "test"}])
    assert state["calls"][-1][0] == route
    assert len(state["calls"]) == (2 if route == "/apply-template" else 1)


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({}, "nonnegative integer"),
        ([], "JSON object"),
        ({"tokens": [1, 2]}, "nonnegative integer"),
        ({"n_tokens": 2}, "nonnegative integer"),
    ],
)
def test_malformed_native_count_response_does_not_fall_back(context_api, body, error):
    model, state = context_api
    state["routes"]["/v1/chat/completions/input_tokens"] = (200, body)
    with pytest.raises(LlamaCppProtocolError, match=error):
        model.count_tokens([{"role": "user", "content": "test"}])
    assert len(state["calls"]) == 1


@pytest.mark.parametrize(
    ("summary", "finish", "error"),
    [("partial", "length", "complete memory"), ("", "stop", "complete memory"), ("huge " * 1200, "stop", "above its")],
)
def test_invalid_compaction_is_saved_without_replacing_active_history(
    tmp_path: Path, context_api, summary, finish, error
):
    model, state = context_api
    agent = new_agent(tmp_path, model)
    agent.messages = history()
    original = copy.deepcopy(agent.messages)
    state["responses"] = [(summary, "reasoning retained", finish)]
    with pytest.raises(ContextLimitExceeded) as exc:
        agent.query()
    assert error in exc.value.messages[0]["content"]
    assert agent.active_messages == agent.messages == original
    assert len(inference_calls(state)) == 1
    saved = json.loads(agent.config.output_path.read_text())
    assert saved["messages"] == original
    assert saved["compactions"][0]["status"] == "rejected"
    assert saved["compactions"][0]["response"]["reasoning_content"] == "reasoning retained"


def test_actual_counts_headroom_threshold_and_impossible_context(tmp_path: Path, context_api):
    model, state = context_api
    agent = new_agent(tmp_path, model)
    agent.messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "λ" * 50}]
    assert model.count_tokens(agent.messages) == count_payload({"messages": agent.messages})
    assert agent.compact(agent.messages) == agent.messages
    assert inference_calls(state) == []
    agent.messages = [{"role": "system", "content": "fixed " * 2300}]
    with pytest.raises(ContextLimitExceeded) as exc:
        agent.query()
    assert "System instructions" in exc.value.messages[0]["content"]
    agent.messages = history() + [{"role": "user", "content": "too big " * 3000}]
    with pytest.raises(ContextLimitExceeded) as exc:
        agent.query()
    assert "generation headroom" in exc.value.messages[0]["content"]
    assert inference_calls(state) == []


def test_compaction_counts_against_step_limit_and_second_compaction_uses_active_memory(tmp_path: Path, context_api):
    model, state = context_api
    agent = new_agent(tmp_path, model, step_limit=1)
    agent.messages = history()
    state["responses"] = [("Old facts with provenance [1-3].", "", "stop")]
    with pytest.raises(LimitsExceeded):
        agent.query()
    assert len(inference_calls(state)) == 1 and len(agent.active_messages) == 2
    agent.config.step_limit = 0
    agent.add_messages({"role": "user", "content": "Later correction: keep old facts. " + "new " * 3100})
    state["responses"] = [
        ("Merged old facts [compaction 0] and later correction [4].", "", "stop"),
        ("```python\npass\n```", "", "stop"),
    ]
    agent.query()
    request = inference_calls(state)[1]
    assert "Old facts with provenance" in request["messages"][1]["content"]
    assert "compaction 0" in request["messages"][1]["content"]
    assert "Later correction" in request["messages"][2]["content"]
    assert "data data" not in str(request)
    assert "data data" in agent.messages[1]["content"]
    assert len(agent.compactions) == 2


def test_compaction_hook_controls_model_input_only(tmp_path: Path):
    class RecordingModel(DeterministicModel):
        def query(self, messages, **kwargs):
            self.received = messages
            return super().query(messages, **kwargs)

    class CustomAgent(DefaultAgent):
        def compact(self, messages):
            return [{"role": "user", "content": "custom compacted prompt"}]

    model = RecordingModel(
        outputs=[make_output("done", [{"command": "print('COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT')"}])]
    )
    agent = CustomAgent(
        model, LocalEnvironment(output_dir=tmp_path), system_template="system", instance_template="{{task}}"
    )
    assert agent.run("original task")["exit_status"] == "Submitted"
    assert model.received == [{"role": "user", "content": "custom compacted prompt"}]
    assert agent.messages[1]["content"] == "original task"


def test_exact_hook_and_shared_action_ceiling_without_tokenizer_fallback(tmp_path: Path, context_api):
    model, state = context_api
    state["no_tokenizer"] = True
    messages = [{"role": "user", "content": "Unicode λ keeps its actual token cost."}]
    with pytest.raises(LlamaCppError, match="model.token_counter"):
        model.count_tokens(messages)
    assert inference_calls(state) == []
    model.config.context_window = state["context"]
    model.config.token_counter = "tests.agents.test_compaction:count_payload"
    model.config.model_kwargs = {"max_tokens": 4096, "max_completion_tokens": 256}
    before = len(state["calls"])
    agent = new_agent(tmp_path, model)
    agent.messages = messages
    state["responses"] = [("```python\npass\n```", "", "stop")]
    agent.query()
    payload = inference_calls(state)[0]
    assert payload["max_completion_tokens"] == 256 and "max_tokens" not in payload
    assert len(state["calls"]) == before + 1
    assert count_payload(payload) + payload["max_completion_tokens"] < state["context"]


def test_failed_compaction_is_not_retried_and_preserves_input(tmp_path: Path, context_api):
    model, state = context_api
    state["failure"] = True
    agent = new_agent(tmp_path, model)
    agent.messages = history()
    with pytest.raises(LlamaCppError, match="HTTP 503"):
        agent.query()
    assert agent.active_messages == history()
    assert len(inference_calls(state)) == agent.n_calls == 1
    saved = json.loads(agent.config.output_path.read_text())
    assert saved["compactions"][0]["status"] == "incomplete"
    assert saved["messages"] == history()


def test_exhausted_reasoning_leaves_room_for_global_compaction(tmp_path: Path, context_api):
    model, state = context_api
    agent = new_agent(tmp_path, model)
    state["responses"] = [
        ("no action", "fill generation budget", "length"),
        (
            "Task: fix regression. The previous response exhausted its reasoning allowance without producing an action. Still need the fix and tests.",
            "",
            "stop",
        ),
        ("```python\nprint('COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT')\n```", "", "stop"),
    ]
    assert agent.run("fix regression")["exit_status"] == "Submitted"
    first, compacted, resumed = inference_calls(state)
    assert first["max_tokens"] < state["context"] * 0.75
    assert compacted["max_tokens"] > 1000
    assert count_payload(compacted) + compacted["max_tokens"] + 128 <= state["context"]
    assert "Rejected model response" in str(compacted["messages"])
    assert "Still need the fix" in resumed["messages"][1]["content"]
    assert len(agent.compactions) == 1 and agent.n_calls == 3
    saved = json.loads(agent.config.output_path.read_text())
    assert saved["messages"][2]["extra"]["reasoning_content"] == "x" * (first["max_tokens"] - len("no action"))
