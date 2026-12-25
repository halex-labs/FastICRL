from agno.agent import Agent
from agno.models.base import Model

from fasticrl.models.structured import DEFAULT_MAX_ATTEMPTS, run_structured
from fasticrl.strategist.models.strategy_output import StrategyOutput
from fasticrl.strategist.prompts import (
    ICRL_STRATEGY_INPUT_PROMPT,
    ICRL_STRATEGY_SYSTEM_PROMPT,
)


class StrategistAgent(Agent):

    def __init__(
        self, model: Model, max_attempts: int = DEFAULT_MAX_ATTEMPTS, **kwargs
    ):
        super().__init__(**kwargs)

        self.model = model
        self.system_message = ICRL_STRATEGY_SYSTEM_PROMPT
        self.output_schema = StrategyOutput
        self.max_attempts = max_attempts

    def generate_new_strategy(
        self, task_description: str, existing_strategy: str, buffer_as_xml: str
    ) -> StrategyOutput:
        """Raises StructuredOutputError if the model returns no valid
        StrategyOutput within ``max_attempts`` calls."""
        return run_structured(
            super().run,
            ICRL_STRATEGY_INPUT_PROMPT.format(
                task_description=task_description,
                strategy=existing_strategy,
                attempts=buffer_as_xml,
            ),
            StrategyOutput,
            max_attempts=self.max_attempts,
            agent_name="StrategistAgent",
        )
