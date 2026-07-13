from pydantic import Field
from typing import Annotated
from pydantic import BaseModel


class RewardOutput(BaseModel):
    reward: Annotated[
        int,
        Field(
            description="Reward to the given output. Must be in range from 0 - 10.",
            ge=0,
            le=10,
        ),
    ]
