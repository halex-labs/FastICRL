from typing import Annotated

from pydantic import BaseModel, Field


class StrategyEntry(BaseModel):
    """One version of the learned strategy, with the changes that produced it
    from the version before and the ideas to explore while it is current."""

    strategy: Annotated[str, Field()]
    deltas: Annotated[list[str], Field(default_factory=list)]
    explorations: Annotated[list[str], Field(default_factory=list)]
