from pydantic import Field
from typing import Annotated
from pydantic import BaseModel


class StrategyOutput(BaseModel):

    # Listed before `strategy` so the model states its changes first and then
    # writes the strategy that applies exactly those changes.
    deltas: Annotated[
        list[str],
        Field(
            default_factory=list,
            description=(
                "The changes made to the existing strategy, one short directive "
                "per item (what was added, changed or removed, and why)."
            ),
        ),
    ]
    strategy: Annotated[
        str,
        Field(description="The complete revised strategy, with all deltas applied."),
    ]
    # Listed after `strategy` because the ideas build on the new strategy.
    explorations: Annotated[
        list[str],
        Field(
            default_factory=list,
            description=(
                "2-4 concrete, testable approaches that are not yet part of the "
                "strategy and could improve it. Each is tried in a later attempt."
            ),
        ),
    ]
