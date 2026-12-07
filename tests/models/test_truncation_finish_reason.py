"""Verify finish reasons are available to fenced-text format-error templates."""

import pytest

from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments.targets import TARGETS
from minisweagent.exceptions import FormatError
from minisweagent.models.actions_text import parse_regex_actions
from minisweagent.models.llamacpp_model import LlamaCppModel

_TEMPLATE = "{% if finish_reason == 'length' %}cut off{% else %}{{ error }}{% endif %}"


def test_finish_reason_reported_on_zero_actions():
    with pytest.raises(FormatError) as exc:
        parse_regex_actions(
            "no action here",
            action_regex=r"```bash\n(.*?)\n```",
            format_error_template=_TEMPLATE,
            template_kwargs={"finish_reason": "length"},
        )
    assert exc.value.messages[0]["content"] == "cut off"


def test_without_template_kwargs_still_works():
    with pytest.raises(FormatError) as exc:
        parse_regex_actions(
            "nope",
            action_regex=r"```bash\n(.*?)\n```",
            format_error_template="{{ error }}",
        )
    assert "found 0" in exc.value.messages[0]["content"]


@pytest.mark.parametrize(
    ("config_name", "language"),
    [(config, language) for config in (None, "mini.yaml", "default.yaml") for language in ("python", "bash")],
)
@pytest.mark.parametrize(
    ("kind", "count"),
    [("missing_close", 0), ("multiple", 2), ("wrong_language", 0), ("empty", 1)],
)
def test_length_stop_keeps_actual_format_error(config_name, language, kind, count):
    config = get_config_from_spec(builtin_config_dir / config_name)["model"] if config_name else {}
    config.pop("model_class", None)
    model = LlamaCppModel(**config)
    target = TARGETS[language]
    complete = f"```{language}\n{target.example}\n```"
    content = {
        "missing_close": complete.removesuffix("\n```"),
        "multiple": f"{complete}\n{complete}",
        "wrong_language": "```unrecognized\ncode\n```",
        "empty": f"```{language}\n \n```",
    }[kind]
    for finish_reason in ("length", "stop", None):
        with pytest.raises(FormatError) as exc:
            model.parse_actions(content, target=target, finish_reason=finish_reason)
        message = exc.value.messages[0]
        assert f"Expected exactly 1 nonempty action, found {count}." in message["content"]
        assert ("Generation stopped at a token limit (finish_reason=length)." in message["content"]) is (
            finish_reason == "length"
        )
        assert "cut off before" not in message["content"]
        assert message["extra"]["n_actions"] == count
        assert message["extra"]["model_response"] == content
        assert model.parse_actions(complete, target=target, finish_reason=finish_reason) == [
            {"command": target.example}
        ]
