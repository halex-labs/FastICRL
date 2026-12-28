import logging

import pytest
from unittest.mock import MagicMock, patch

from fasticrl import StructuredOutputError, TrainingAbortedError
from fasticrl.learner.core import LearnerAgent
from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.reward.core import RewardAgent
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.strategist.core import StrategistAgent
from fasticrl.strategist.models.strategy_output import StrategyOutput
from fasticrl.structured_output import JSON_ONLY_HINT, run_structured


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_out(content, finish_reason=None, output_tokens=None, reasoning=None):
    """A RunOutput-like object as agno returns it."""
    out = MagicMock()
    out.content = content
    out.model_provider_data = (
        {"finish_reason": finish_reason} if finish_reason is not None else None
    )
    out.metrics = MagicMock(output_tokens=output_tokens)
    out.reasoning_content = reasoning
    return out


class FakeRun:
    """Returns the given contents one per call and records the prompts."""

    def __init__(self, *contents):
        self.outputs = [c if isinstance(c, MagicMock) else run_out(c) for c in contents]
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.outputs[len(self.prompts) - 1]


VALID = RewardOutput(reward=7)


# ---------------------------------------------------------------------------
# run_structured
# ---------------------------------------------------------------------------

class TestRunStructured:
    def test_valid_reply_returned_unchanged_with_one_call(self):
        run = FakeRun(VALID)
        result = run_structured(MagicMock(), run, "prompt", RewardOutput)
        assert result is VALID
        assert run.prompts == ["prompt"]

    def test_empty_reply_is_retried_with_hint(self):
        run = FakeRun("", VALID)
        result = run_structured(MagicMock(), run, "prompt", RewardOutput)
        assert result is VALID
        assert len(run.prompts) == 2
        assert run.prompts[0] == "prompt"
        assert run.prompts[1] == "prompt" + JSON_ONLY_HINT

    def test_non_json_reply_is_retried(self):
        run = FakeRun("Sure! Here is my answer.", VALID)
        assert run_structured(MagicMock(), run, "p", RewardOutput) is VALID

    def test_json_string_is_parsed(self):
        run = FakeRun('{"reward": 4}')
        assert run_structured(MagicMock(), run, "p", RewardOutput) == RewardOutput(reward=4)

    def test_dict_is_validated(self):
        run = FakeRun({"reward": 3})
        assert run_structured(MagicMock(), run, "p", RewardOutput) == RewardOutput(reward=3)

    def test_json_violating_schema_is_retried(self):
        run = FakeRun('{"reward": 99}', VALID)
        assert run_structured(MagicMock(), run, "p", RewardOutput) is VALID

    def test_none_content_is_retried(self):
        run = FakeRun(None, VALID)
        assert run_structured(MagicMock(), run, "p", RewardOutput) is VALID

    def test_gives_up_after_retries(self):
        run = FakeRun("not json", "not json", "not json", VALID)
        with pytest.raises(StructuredOutputError) as info:
            run_structured(MagicMock(), run, "p", RewardOutput, retries=2)
        assert len(run.prompts) == 3
        error = info.value
        assert error.attempts == 3
        assert error.schema is RewardOutput
        assert error.content_type == "str"
        assert error.content_length == len("not json")

    def test_zero_retries_means_one_call(self):
        run = FakeRun("", VALID)
        with pytest.raises(StructuredOutputError):
            run_structured(MagicMock(), run, "p", RewardOutput, retries=0)
        assert len(run.prompts) == 1

    def test_negative_retries_rejected(self):
        with pytest.raises(ValueError):
            run_structured(MagicMock(), FakeRun(VALID), "p", RewardOutput, retries=-1)

    def test_error_carries_diagnostics(self):
        run = FakeRun(run_out("", finish_reason="length", output_tokens=8192,
                              reasoning="x" * 30000))
        with pytest.raises(StructuredOutputError) as info:
            run_structured(MagicMock(), run, "p", RewardOutput, retries=0)
        error = info.value
        assert error.finish_reason == "length"
        assert error.output_tokens == 8192
        assert error.reasoning_chars == 30000
        assert error.content_length == 0
        assert "finish_reason=length" in str(error)

    def test_unknown_finish_reason_without_provider_data(self):
        run = FakeRun("")
        with pytest.raises(StructuredOutputError) as info:
            run_structured(MagicMock(), run, "p", RewardOutput, retries=0)
        assert info.value.finish_reason == "unknown"

    def test_error_names_agent(self):
        agent = MagicMock()
        agent.name = "my_reward_agent"
        with pytest.raises(StructuredOutputError) as info:
            run_structured(agent, FakeRun(""), "p", RewardOutput, retries=0)
        assert info.value.agent_name == "my_reward_agent"
        assert "my_reward_agent" in str(info.value)

    def test_agent_class_name_used_without_name(self):
        class SomeAgent:
            name = None

        with pytest.raises(StructuredOutputError) as info:
            run_structured(SomeAgent(), FakeRun(""), "p", RewardOutput, retries=0)
        assert info.value.agent_name == "SomeAgent"

    def test_invalid_reply_logged_as_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="fasticrl"):
            run_structured(MagicMock(), FakeRun("", VALID), "p", RewardOutput)
        assert "not a valid RewardOutput" in caplog.text


# ---------------------------------------------------------------------------
# Agents with a mocked model reply
# ---------------------------------------------------------------------------

def make_agent(cls, retries=2):
    with patch("agno.agent.Agent.__init__", return_value=None):
        return cls(model=MagicMock(), structured_output_retries=retries)


LEARNER_OUT = LearnerOutput(decision="EXPLORE", reflection="r", learning_output="42")
STRATEGY_OUT = StrategyOutput(strategy="be precise")

AGENT_CASES = [
    (
        LearnerAgent,
        lambda a: a.generate_learning_output(
            buffer_as_xml="", task="t", task_description="d", strategy=""
        ),
        LEARNER_OUT,
    ),
    (
        RewardAgent,
        lambda a: a.generate_reward_output(task="t", output="o"),
        VALID,
    ),
    (
        StrategistAgent,
        lambda a: a.generate_new_strategy(
            task_description="d", existing_strategy="", buffer_as_xml=""
        ),
        STRATEGY_OUT,
    ),
]


@pytest.mark.parametrize("cls, call, valid", AGENT_CASES)
class TestAgentsCheckOutput:
    def test_stores_retries(self, cls, call, valid):
        assert make_agent(cls, retries=5).structured_output_retries == 5

    def test_default_retries(self, cls, call, valid):
        with patch("agno.agent.Agent.__init__", return_value=None):
            assert cls(model=MagicMock()).structured_output_retries == 2

    def test_empty_then_valid(self, cls, call, valid):
        agent = make_agent(cls)
        with patch("agno.agent.Agent.run",
                   side_effect=[run_out(""), run_out(valid)]) as mock_run:
            assert call(agent) is valid
        assert mock_run.call_count == 2
        assert mock_run.call_args_list[1][0][0].endswith(JSON_ONLY_HINT)

    def test_non_json_raises_structured_output_error(self, cls, call, valid):
        agent = make_agent(cls, retries=1)
        with patch("agno.agent.Agent.run",
                   return_value=run_out("I think the answer is...")) as mock_run:
            with pytest.raises(StructuredOutputError) as info:
                call(agent)
        assert mock_run.call_count == 2
        assert info.value.agent_name == cls.__name__


# ---------------------------------------------------------------------------
# The original failure: empty learner reply during auto_learn
# ---------------------------------------------------------------------------

class TestEmptyLearnerReplyInTraining:
    """Real agents, only agno's Agent.run is faked. Before, an empty learner
    reply crashed with "'str' object has no attribute 'learning_output'"."""

    def _learner(self, **kwargs):
        from fasticrl import ICRLLearner

        return ICRLLearner(
            learner_model=MagicMock(),
            reward_model=MagicMock(),
            task_description="Solve arithmetic",
            tasks=["1+1", "2+2", "3+3", "4+4"],
            **kwargs,
        )

    def test_empty_reply_skips_attempt(self):
        learner = self._learner(structured_output_retries=1)
        learner_replies = iter(["", ""] + [LEARNER_OUT] * 6)  # task 1 fails twice

        def fake_run(self, prompt):
            if isinstance(self, LearnerAgent):
                return run_out(next(learner_replies))
            return run_out(VALID)

        with patch("agno.agent.Agent.run", new=fake_run):
            learner.auto_learn(episodes=4)

        assert [a.task for a in learner.buffer] == ["2+2", "3+3", "4+4"]
        assert learner.skipped_attempts == 1
        assert learner.successful_attempts == 3
        assert learner.episode == 4

    def test_always_empty_aborts_with_clear_error(self):
        learner = self._learner(structured_output_retries=0)

        def fake_run(self, prompt):
            if isinstance(self, LearnerAgent):
                return run_out("")
            return run_out(VALID)

        with patch("agno.agent.Agent.run", new=fake_run):
            with pytest.raises(TrainingAbortedError) as info:
                learner.auto_learn(episodes=4, max_consecutive_failures=3)

        assert isinstance(info.value.last_error, StructuredOutputError)
        assert info.value.last_error.agent_name == "LearnerAgent"
        assert learner.buffer == []
