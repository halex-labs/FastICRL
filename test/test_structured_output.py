from unittest.mock import MagicMock, patch

import pytest

from fasticrl.icrl_learner import ICRLLearner
from fasticrl.learner.core import LearnerAgent
from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.models.structured import StructuredOutputError, run_structured
from fasticrl.reward.core import RewardAgent
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.strategist.core import StrategistAgent

VALID = LearnerOutput(decision="EXPLOIT", reflection="r", learning_output="poem")


def _runs(*contents):
    """A run() stub returning the given contents one after another."""
    return MagicMock(side_effect=[MagicMock(content=c) for c in contents])


class TestRunStructured:
    def test_returns_valid_instance_without_retry(self):
        run = _runs(VALID)
        assert run_structured(run, "p", LearnerOutput) is VALID
        run.assert_called_once_with("p")

    def test_parses_dict_and_json_string(self):
        assert run_structured(_runs(VALID.model_dump()), "p", LearnerOutput) == VALID
        assert run_structured(_runs(VALID.model_dump_json()), "p", LearnerOutput) == VALID

    def test_retries_empty_string_then_succeeds(self):
        run = _runs("", VALID)
        assert run_structured(run, "p", LearnerOutput, max_attempts=3) is VALID
        assert run.call_count == 2

    def test_raises_after_max_attempts(self):
        run = _runs("", None, "not json")
        with pytest.raises(StructuredOutputError, match="LearnerOutput after 3"):
            run_structured(run, "p", LearnerOutput, max_attempts=3)
        assert run.call_count == 3

    def test_rejects_invalid_schema_values(self):
        with pytest.raises(StructuredOutputError):
            run_structured(_runs({"reward": 42}), "p", RewardOutput, max_attempts=1)

    def test_max_attempts_must_be_positive(self):
        with pytest.raises(ValueError):
            run_structured(_runs(), "p", LearnerOutput, max_attempts=0)


@pytest.mark.parametrize(
    "agent_cls, call",
    [
        (LearnerAgent, lambda a: a.generate_learning_output("", "t", "d", "s")),
        (RewardAgent, lambda a: a.generate_reward_output("t", "o")),
        (StrategistAgent, lambda a: a.generate_new_strategy("d", "s", "")),
    ],
)
def test_agents_raise_instead_of_returning_raw_string(mock_model, agent_cls, call):
    with patch("agno.agent.Agent.__init__", return_value=None):
        agent = agent_cls(model=mock_model, max_attempts=2)
    with patch("agno.agent.Agent.run", return_value=MagicMock(content="")) as run:
        with pytest.raises(StructuredOutputError):
            call(agent)
    assert run.call_count == 2


def _learner(mock_model, tasks):
    with patch("fasticrl.icrl_learner.LearnerAgent"), \
         patch("fasticrl.icrl_learner.RewardAgent"), \
         patch("fasticrl.icrl_learner.StrategistAgent"):
        learner = ICRLLearner(
            learner_model=mock_model,
            reward_model=mock_model,
            strategy_model=mock_model,
            task_description="poems",
            tasks=tasks,
        )
    learner.reward_agent.generate_reward_output.return_value = RewardOutput(reward=7)
    return learner


class TestAutoLearnSkipsFailedAttempts:
    def test_failed_attempt_is_skipped(self, mock_model):
        learner = _learner(mock_model, ["a", "b", "c"])
        learner.learner_agent.generate_learning_output.side_effect = [
            VALID, StructuredOutputError("empty"), VALID,
        ]
        learner.auto_learn()
        assert [a.task for a in learner.buffer] == ["a", "c"]
        assert learner.episode == 3

    def test_failed_reward_is_skipped(self, mock_model):
        learner = _learner(mock_model, ["a", "b"])
        learner.learner_agent.generate_learning_output.return_value = VALID
        learner.reward_agent.generate_reward_output.side_effect = [
            StructuredOutputError("empty"), RewardOutput(reward=5),
        ]
        learner.auto_learn()
        assert [a.task for a in learner.buffer] == ["b"]

    def test_batch_mode_skips_failed_attempt(self, mock_model):
        learner = _learner(mock_model, ["a", "b"])

        def gen(task, **_):
            if task == "a":
                raise StructuredOutputError("empty")
            return VALID

        learner.learner_agent.generate_learning_output.side_effect = gen
        learner.auto_learn(episodes=1, batch_size=2)
        assert [a.task for a in learner.buffer] == ["b"]

    def test_raises_when_every_attempt_fails(self, mock_model):
        learner = _learner(mock_model, ["a", "b"])
        learner.learner_agent.generate_learning_output.side_effect = StructuredOutputError("x")
        with pytest.raises(StructuredOutputError, match="all 2 attempt"):
            learner.auto_learn()

    def test_other_errors_still_propagate(self, mock_model):
        learner = _learner(mock_model, ["a"])
        learner.learner_agent.generate_learning_output.side_effect = ConnectionError("down")
        with pytest.raises(ConnectionError):
            learner.auto_learn()


class TestUpdateStrategyFailure:
    def test_keeps_current_strategy(self, mock_model):
        learner = _learner(mock_model, ["a"])
        learner.strategy = "old"
        learner.strategist_agent.generate_new_strategy.side_effect = StructuredOutputError("x")
        assert learner.update_strategy() is False
        assert learner.strategy == "old"

    def test_returns_true_on_success(self, mock_model, strategy_output):
        learner = _learner(mock_model, ["a"])
        learner.strategist_agent.generate_new_strategy.return_value = strategy_output
        assert learner.update_strategy() is True
        assert learner.strategy == strategy_output.strategy
