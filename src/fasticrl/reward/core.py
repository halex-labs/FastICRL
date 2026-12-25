from agno.agent import Agent
from agno.models.base import Model

from fasticrl.models.structured import DEFAULT_MAX_ATTEMPTS, run_structured
from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.reward.prompts import ICRL_REWARD_INPUT_PROMPT, ICRL_REWARD_SYSTEM_PROMPT


class RewardAgent(Agent):

    def __init__(
        self, model: Model, max_attempts: int = DEFAULT_MAX_ATTEMPTS, **kwargs
    ):
        super().__init__(**kwargs)

        self.model = model
        self.output_schema = RewardOutput
        self.system_message = ICRL_REWARD_SYSTEM_PROMPT
        self.max_attempts = max_attempts

    def generate_reward_output(self, task: str, output: str) -> RewardOutput:
        """Raises StructuredOutputError if the model returns no valid
        RewardOutput within ``max_attempts`` calls."""
        return run_structured(
            super().run,
            ICRL_REWARD_INPUT_PROMPT.format(task=task, output=output),
            RewardOutput,
            max_attempts=self.max_attempts,
            agent_name="RewardAgent",
        )
