import pytest
from pydantic import ValidationError

from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.models.agent_save_state import AgentSaveState
from fasticrl.models.attempt import Attempt, attempts_as_xml
from fasticrl.models.strategy_entry import StrategyEntry
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.strategist.models.strategy_output import StrategyOutput


class TestAttempt:
    def test_valid_creation(self):
        attempt = Attempt(task="task", output="output", reward=5)
        assert attempt.task == "task"
        assert attempt.output == "output"
        assert attempt.reward == 5

    def test_serialization(self):
        attempt = Attempt(task="t", output="o", reward=3)
        assert attempt.model_dump() == {"task": "t", "output": "o", "reward": 3}

    def test_roundtrip(self):
        original = Attempt(task="t", output="o", reward=7)
        restored = Attempt.model_validate(original.model_dump())
        assert restored == original

    def test_missing_field_raises(self):
        with pytest.raises(ValidationError):
            Attempt(task="t", output="o")


class TestRewardOutput:
    def test_valid_mid_range(self):
        out = RewardOutput(reward=5)
        assert out.reward == 5

    def test_boundary_min(self):
        out = RewardOutput(reward=0)
        assert out.reward == 0

    def test_boundary_max(self):
        out = RewardOutput(reward=10)
        assert out.reward == 10

    def test_above_max_raises(self):
        with pytest.raises(ValidationError):
            RewardOutput(reward=11)

    def test_negative_raises(self):
        with pytest.raises(ValidationError):
            RewardOutput(reward=-1)


class TestLearnerOutput:
    def test_valid_creation(self):
        out = LearnerOutput(learning_output="some response")
        assert out.learning_output == "some response"

    def test_only_learning_output_field(self):
        assert set(LearnerOutput.model_fields) == {"learning_output"}

    def test_empty_learning_output(self):
        out = LearnerOutput(learning_output="")
        assert out.learning_output == ""

    def test_multiline_output(self):
        text = "line one\nline two\nline three"
        out = LearnerOutput(learning_output=text)
        assert out.learning_output == text


class TestStrategyOutput:
    def test_valid_creation(self):
        out = StrategyOutput(strategy="be concise", deltas=["Added: concise"])
        assert out.strategy == "be concise"
        assert out.deltas == ["Added: concise"]

    def test_deltas_default_empty(self):
        out = StrategyOutput(strategy="")
        assert out.deltas == []

    def test_deltas_listed_before_strategy(self):
        assert list(StrategyOutput.model_fields) == ["deltas", "strategy", "explorations"]

    def test_explorations_default_empty(self):
        assert StrategyOutput(strategy="").explorations == []


class TestStrategyEntry:
    def test_defaults(self):
        entry = StrategyEntry(strategy="s")
        assert entry.deltas == []

    def test_explorations_default_empty(self):
        assert StrategyEntry(strategy="s").explorations == []

    def test_field_order(self):
        assert list(StrategyEntry.model_fields) == ["strategy", "deltas", "explorations"]

    def test_roundtrip(self):
        entry = StrategyEntry(strategy="s", deltas=["a", "b"], explorations=["e"])
        assert StrategyEntry.model_validate(entry.model_dump()) == entry


class TestAttemptsAsXml:
    def test_empty_returns_empty_string(self):
        assert attempts_as_xml([]) == ""

    def test_renders_attempts_in_xml(self, sample_attempts):
        xml = attempts_as_xml(sample_attempts)
        assert xml.count("<attempt>") == 2
        assert "Task: solve 1+1" in xml
        assert "Output: 2" in xml
        assert "Reward: 9" in xml
        assert "Explored" not in xml

    def test_renders_exploration(self):
        xml = attempts_as_xml(
            [Attempt(task="t", output="o", reward=7, exploration="Try A")]
        )
        assert xml.index("Task: t") < xml.index("Explored: Try A") < xml.index("Output: o")


class TestAttempt:
    def test_exploration_defaults_to_none(self):
        assert Attempt(task="t", output="o", reward=1).exploration is None


class TestAgentSaveState:
    def test_defaults(self):
        state = AgentSaveState(task_description="desc")
        assert state.strategies == []
        assert state.strategy == ""

    def test_strategy_is_newest_entry(self):
        state = AgentSaveState(
            task_description="desc",
            strategies=[StrategyEntry(strategy="new"), StrategyEntry(strategy="old")],
        )
        assert state.strategy == "new"

    def test_coerces_dicts(self):
        state = AgentSaveState.model_validate(
            {
                "task_description": "desc",
                "strategies": [{"strategy": "s", "deltas": ["d"]}],
            }
        )
        assert state.strategies == [StrategyEntry(strategy="s", deltas=["d"])]

    def test_dump_has_only_description_and_strategies(self):
        state = AgentSaveState(task_description="desc")
        assert set(state.model_dump()) == {"task_description", "strategies"}

    def test_serialization_roundtrip(self):
        original = AgentSaveState(
            task_description="arithmetic",
            strategies=[StrategyEntry(strategy="be brief", deltas=["Added: brevity"])],
        )
        restored = AgentSaveState.model_validate(original.model_dump(mode="json"))
        assert restored == original


class TestAgentSaveStateV1Migration:
    def test_strategy_becomes_single_entry(self):
        state = AgentSaveState.model_validate(
            {
                "task_description": "desc",
                "strategy": "old",
                "buffer": [{"task": "t", "output": "o", "reward": 5}],
            }
        )
        assert state.strategies == [StrategyEntry(strategy="old", deltas=[])]

    def test_empty_strategy_gives_no_entries(self):
        state = AgentSaveState.model_validate(
            {"task_description": "desc", "strategy": "", "buffer": []}
        )
        assert state.strategies == []


class TestAgentSaveStateEvalSystemMessage:
    def test_works_on_bare_save_state(self):
        state = AgentSaveState(task_description="desc")
        message = state.eval_system_message()
        assert isinstance(message, str)
        assert len(message) > 0

    def test_starts_with_task_description(self):
        state = AgentSaveState(task_description="unique_domain_xyz")
        assert state.eval_system_message().startswith("unique_domain_xyz")

    def test_contains_eval_framing(self):
        state = AgentSaveState(task_description="desc")
        message = state.eval_system_message()
        assert "In-Context Reinforcement Learning" in message
        assert "frozen" in message

    def test_contains_only_newest_strategy(self):
        state = AgentSaveState(
            task_description="desc",
            strategies=[
                StrategyEntry(strategy="unique_strategy_uvw", deltas=["delta_text"]),
                StrategyEntry(strategy="older_strategy"),
            ],
        )
        message = state.eval_system_message()
        assert "# Learned Strategy" in message
        assert "unique_strategy_uvw" in message
        assert "older_strategy" not in message
        assert "delta_text" not in message

    def test_no_attempts_section(self):
        state = AgentSaveState(
            task_description="desc", strategies=[StrategyEntry(strategy="s")]
        )
        message = state.eval_system_message()
        assert "Past Attempts" not in message
        assert "EXPLORE" not in message
