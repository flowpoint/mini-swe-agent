import json
from pathlib import Path

import pytest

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
    [(["--retrieval"], False, True), (["--no-retrieval"], True, False), ([], True, True), ([], False, False)],
)
def test_cli_retrieval_prompt_actions_and_history(
    tmp_path: Path, model_api, language: str, source: str, options: list[str], configured: bool, enabled: bool
):
    url, routes, calls = model_api
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "reference.md").write_text("quartz source material\n")
    config = tmp_path / "settings.yaml"
    config.write_text(
        json.dumps(
            {
                "model": {"base_url": f"{url}/v1", "model_name": "test:model"},
                "environment": {"cwd": str(workspace), "language": language, "retrieval": configured},
            }
        )
    )
    if not enabled:
        source = 'print("disabled")' if language == "python" else "echo disabled"
    routes["/llama/v1/chat/completions"] = (200, chat_response(f"```{language}\n{source}\n```"))
    result = run_cli(tmp_path, "-c", "mini.yaml", "-c", str(config), "-t", "Find quartz", "--step-limit", "1", *options)
    assert result.returncode == 3, result.stderr
    assert [call[0] for call in calls] == ["GET", "POST"]
    assert ("mini_retrieval" in calls[-1][2]["messages"][0]["content"]) is enabled
    trajectory = json.loads((tmp_path / "data/mini-swe-agent/trajectories/latest.traj.json").read_text())
    assert trajectory["info"]["config"]["environment"]["retrieval"] is enabled
    observation = trajectory["messages"][-2]
    expected = "reference.md:1-1\n1: quartz source material\n" if enabled else "disabled\n"
    assert observation["extra"]["raw_output"] == expected
    assert Path(observation["extra"]["output_path"]).read_text() == expected
    assert sorted(path.name for path in workspace.iterdir()) == ["reference.md"]
