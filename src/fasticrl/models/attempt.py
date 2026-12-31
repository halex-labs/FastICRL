from pydantic import Field
from pydantic import BaseModel


class Attempt(BaseModel):
    task: str = Field()
    output: str = Field()
    reward: int = Field()
    # The exploration idea this attempt tried, if any.
    exploration: str | None = Field(default=None)


def attempts_as_xml(attempts: list[Attempt]) -> str:
    rendered = ""
    for attempt in attempts:
        explored = (
            f"\tExplored: {attempt.exploration}\n" if attempt.exploration else ""
        )
        rendered += (
            "<attempt>\n"
            + f"\tTask: {attempt.task}\n"
            + explored
            + f"\tOutput: {attempt.output}\n\tReward: {str(attempt.reward)}"
            + "\n</attempt>\n"
        )
    return rendered.strip()
