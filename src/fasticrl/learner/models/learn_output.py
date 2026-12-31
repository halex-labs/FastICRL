from typing import Annotated
from pydantic import BaseModel, Field


class LearnerOutput(BaseModel):
    learning_output: Annotated[
        str,
        Field(description="The actual response to the task. No meta-commentary — only the answer."),
    ]
