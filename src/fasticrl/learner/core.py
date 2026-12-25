from agno.agent import Agent
from agno.models.base import Model

from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.learner.prompts import (
    ICRL_LEARNING_INPUT_PROMPT,
    ICRL_LEARNING_SYSTEM_PROMPT,
)
from fasticrl.models.structured import DEFAULT_MAX_ATTEMPTS, run_structured


class LearnerAgent(Agent):

    def __init__(
        self, model: Model, max_attempts: int = DEFAULT_MAX_ATTEMPTS, **kwargs
    ):
        super().__init__(**kwargs)

        self.model = model
        self.output_schema = LearnerOutput
        self.system_message = ICRL_LEARNING_SYSTEM_PROMPT
        self.max_attempts = max_attempts

    def generate_learning_output(
        self, buffer_as_xml: str, task: str, task_description: str, strategy: str
    ) -> LearnerOutput:
        """Raises StructuredOutputError if the model returns no valid
        LearnerOutput within ``max_attempts`` calls."""
        return run_structured(
            super().run,
            ICRL_LEARNING_INPUT_PROMPT.format(
                attempts=buffer_as_xml,
                task=task,
                task_description=task_description,
                strategy=strategy,
            ),
            LearnerOutput,
            max_attempts=self.max_attempts,
            agent_name="LearnerAgent",
        )
