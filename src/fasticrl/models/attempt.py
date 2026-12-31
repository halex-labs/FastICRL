from pydantic import Field
from pydantic import BaseModel


class Attempt(BaseModel):
    task: str = Field()
    output: str = Field()
    reward: int = Field()


def attempts_as_xml(attempts: list[Attempt]) -> str:
    rendered = ""
    for attempt in attempts:
        rendered += (
            "<attempt>\n"
            + f"\tTask: {attempt.task}\n\tOutput: {attempt.output}\n\tReward: {str(attempt.reward)}"
            + "\n</attempt>\n"
        )
    return rendered.strip()
