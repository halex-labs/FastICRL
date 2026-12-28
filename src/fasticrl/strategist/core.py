from agno.agent import Agent
from agno.models.base import Model

from fasticrl.strategist.models.strategy_output import StrategyOutput
from fasticrl.strategist.prompts import (
    ICRL_STRATEGY_INPUT_PROMPT,
    ICRL_STRATEGY_SYSTEM_PROMPT,
)
from fasticrl.structured_output import run_structured


class StrategistAgent(Agent):

    def __init__(self, model: Model, structured_output_retries: int = 2, **kwargs):
        super().__init__(**kwargs)

        self.model = model
        self.system_message = ICRL_STRATEGY_SYSTEM_PROMPT
        self.output_schema = StrategyOutput
        self.structured_output_retries = structured_output_retries

    def generate_new_strategy(
        self, task_description: str, existing_strategy: str, buffer_as_xml: str
    ) -> StrategyOutput:
        prompt = ICRL_STRATEGY_INPUT_PROMPT.format(
            task_description=task_description,
            strategy=existing_strategy,
            attempts=buffer_as_xml,
        )
        return run_structured(
            self, super().run, prompt, StrategyOutput, self.structured_output_retries
        )
