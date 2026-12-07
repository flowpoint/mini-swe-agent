import json
from pathlib import Path

import pytest

from tests.environments.test_retrieval import retrieval_plugin as retrieval_plugin
from tests.run.test_setup import chat_response, run_cli
from tests.run.test_setup import model_api as model_api


@pytest.mark.parametrize(
    ("language", "source"),
    [
        ("python", 'from mini_retrieval import search; print(search("quartz"))'),
        ("bash", '"$MINI_RETRIEVAL_PYTHON" -m mini_retrieval quartz'),
    ],
)
@pytest.mark.parametrize(
    ("options", "configured", "enabled"),
    [
        (["--retrieval"], False, True),
        (["--no-retrieval"], True, False),
        ([], True, True),
        ([], False, False),
        (["--retrieval-backend", "knowledge:search"], False, True),
        (["--retrieval-backend", "knowledge:search", "--no-retrieval"], True, False),
    ],
)
def test_cli_retrieval_prompt_actions_and_history(
    tmp_path: Path, retrieval_plugin: Path, model_api, language, source, options, configured, enabled
):
    url, routes, calls = model_api
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = tmp_path / "settings.yaml"
    config.write_text(
        json.dumps(
            {
                "model": {"base_url": f"{url}/v1", "model_name": "test:model", "context_window": 16384},
                "environment": {
                    "cwd": str(workspace),
                    "language": language,
                    "retrieval": configured,
                    "retrieval_backend": "bad:backend" if "--retrieval-backend" in options else "knowledge:search",
                    "retrieval_kwargs": {"endpoint": url + "/search", "collection": "docs"},
                    "env": {"PYTHONPATH": str(retrieval_plugin)},
                },
            }
        )
    )
    if not enabled:
        source = 'print("disabled")' if language == "python" else "echo disabled"
    routes["/llama/search"] = (200, [{"source": "https://docs.example/quartz", "content": "Useful documentation"}])
    routes["/llama/v1/chat/completions"] = (200, chat_response(f"```{language}\n{source}\n```"))
    result = run_cli(tmp_path, "-c", "mini.yaml", "-c", str(config), "-t", "Find quartz", "--step-limit", "1", *options)
    assert result.returncode == 3, result.stderr
    assert [call[0] for call in calls] == ["GET", "POST"] + (["GET"] if enabled else [])
    assert ("mini_retrieval" in calls[1][2]["messages"][0]["content"]) is enabled
    trajectory = json.loads((tmp_path / "data/mini-swe-agent/trajectories/latest.traj.json").read_text())
    settings = trajectory["info"]["config"]["environment"]
    assert settings["retrieval"] is enabled and settings["retrieval_backend"] == "knowledge:search"
    assert settings["retrieval_kwargs"]["collection"] == "docs"
    observation = trajectory["messages"][-2]
    expected = 'Source: "https://docs.example/quartz"\nUseful documentation\n' if enabled else "disabled\n"
    assert observation["extra"]["raw_output"] == expected
    assert Path(observation["extra"]["output_path"]).read_text() == expected
    assert list(workspace.iterdir()) == []


def test_cli_rejects_retrieval_without_backend_before_model_probe(tmp_path: Path, model_api):
    _, _, calls = model_api
    result = run_cli(tmp_path, "-c", "mini.yaml", "--retrieval", "-t", "Find useful references")
    assert result.returncode != 0
    assert "Retrieval requires --retrieval-backend or environment.retrieval_backend as module:function" in result.stderr
    assert calls == []
    assert not (tmp_path / "data").exists()
