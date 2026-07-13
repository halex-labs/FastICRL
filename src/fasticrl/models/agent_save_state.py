from typing import Annotated

from pydantic import BaseModel, Field

from fasticrl.learner.prompts import ICRL_EVAL_SYSTEM_PROMPT
from fasticrl.models.attempt import Attempt


class AgentSaveState(BaseModel):
    task_description: Annotated[str, Field()]
    strategy: Annotated[str, Field(default="")]
    buffer: Annotated[list[Attempt], Field(default_factory=list)]
    system_context: Annotated[str, Field(default="")]

    def attempts_as_xml(self) -> str:
        attempts = ""
        for attempt in self.buffer:
            attempts += (
                "<attempt>\n"
                + f"\tTask: {attempt.task}\n\tOutput: {attempt.output}\n\tReward: {str(attempt.reward)}"
                + "\n</attempt>\n"
            )
        return attempts.strip()

    def eval_system_message(self) -> str:
        sections = []
        if self.system_context:
            sections.append(self.system_context)
        sections.append(ICRL_EVAL_SYSTEM_PROMPT)
        if self.strategy:
            sections.append("# Learned Strategy\n\n" + self.strategy)
        if self.buffer:
            sections.append(
                "# Past Attempts (Experience Buffer)\n\n" + self.attempts_as_xml()
            )
        return "\n\n".join(sections)
