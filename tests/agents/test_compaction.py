import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import ContextLimitExceeded, LimitsExceeded
from minisweagent.models.llamacpp_model import LlamaCppError, LlamaCppModel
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
    state = {"context": 16384, "responses": [], "calls": [], "saved_before_request": None}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.reply({"default_generation_settings": {"n_ctx": state["context"]}})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["calls"].append((self.path, payload))
            if self.path == "/tokenize" and state.get("no_tokenizer"):
                self.reply({}, status=404)
            elif self.path == "/apply-template":
                self.reply({"prompt": chat_prompt(payload)})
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
                if reason == "fill generation budget":
                    reason = "x" * (payload["max_tokens"] - len(content.encode()))
                self.reply(
                    {
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": content, "reasoning_content": reason},
                                "finish_reason": finish,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": count_payload(payload),
                            "completion_tokens": len((content + reason).encode()),
                        },
                        "timings": {"prompt_n": count_payload(payload), "prompt_ms": 20, "predicted_per_second": 500},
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
