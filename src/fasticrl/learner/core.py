from agno.agent import Agent
from agno.models.base import Model

from fasticrl.learner.models.learn_output import LearnerOutput
from fasticrl.learner.prompts import (
    ICRL_LEARNING_EXPLORATION_BLOCK,
    ICRL_LEARNING_INPUT_PROMPT,
    ICRL_LEARNING_SYSTEM_PROMPT,
)
from fasticrl.structured_output import run_structured


class LearnerAgent(Agent):

    def __init__(self, model: Model, structured_output_retries: int = 2, **kwargs):
        super().__init__(**kwargs)

        self.model = model
        self.output_schema = LearnerOutput
        self.system_message = ICRL_LEARNING_SYSTEM_PROMPT
        self.structured_output_retries = structured_output_retries

    def generate_learning_output(
        self,
        task: str,
        task_description: str,
        strategy: str,
        exploration: str | None = None,
    ) -> LearnerOutput:
        prompt = ICRL_LEARNING_INPUT_PROMPT.format(
            task=task,
            task_description=task_description,
            strategy=strategy,
        )
        if exploration:
            prompt += "\n\n" + ICRL_LEARNING_EXPLORATION_BLOCK.format(
                exploration=exploration
            )
        return run_structured(
            self, super().run, prompt, LearnerOutput, self.structured_output_retries
        )
