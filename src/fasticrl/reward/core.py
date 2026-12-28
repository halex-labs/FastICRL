from agno.agent import Agent
from agno.models.base import Model

from fasticrl.reward.models.reward_output import RewardOutput
from fasticrl.reward.prompts import ICRL_REWARD_INPUT_PROMPT, ICRL_REWARD_SYSTEM_PROMPT
from fasticrl.structured_output import run_structured


class RewardAgent(Agent):

    def __init__(self, model: Model, structured_output_retries: int = 2, **kwargs):
        super().__init__(**kwargs)

        self.model = model
        self.output_schema = RewardOutput
        self.system_message = ICRL_REWARD_SYSTEM_PROMPT
        self.structured_output_retries = structured_output_retries

    def generate_reward_output(self, task: str, output: str) -> RewardOutput:
        prompt = ICRL_REWARD_INPUT_PROMPT.format(task=task, output=output)
        return run_structured(
            self, super().run, prompt, RewardOutput, self.structured_output_retries
        )
