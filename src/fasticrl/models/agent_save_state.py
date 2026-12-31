from typing import Annotated, Any

from pydantic import BaseModel, Field, model_validator

from fasticrl.learner.prompts import ICRL_EVAL_SYSTEM_PROMPT
from fasticrl.models.strategy_entry import StrategyEntry


class AgentSaveState(BaseModel):
    task_description: Annotated[str, Field()]
    # Newest strategy first.
    strategies: Annotated[list[StrategyEntry], Field(default_factory=list)]

    @model_validator(mode="before")
    @classmethod
    def _migrate_v1(cls, data: Any) -> Any:
        """Accept the 1.x format (a single ``strategy`` string plus a
        ``buffer`` of attempts): the strategy becomes the only entry, the
        buffer is dropped."""
        if not isinstance(data, dict) or "strategies" in data:
            return data
        if "strategy" not in data and "buffer" not in data:
            return data
        data = dict(data)
        strategy = data.pop("strategy", "") or ""
        data.pop("buffer", None)
        data["strategies"] = (
            [{"strategy": strategy, "deltas": []}] if strategy else []
        )
        return data

    @property
    def strategy(self) -> str:
        return self.strategies[0].strategy if self.strategies else ""

    def eval_system_message(self) -> str:
        sections = []
        if self.task_description:
            sections.append(self.task_description)
        sections.append(ICRL_EVAL_SYSTEM_PROMPT)
        if self.strategy:
            sections.append("# Learned Strategy\n\n" + self.strategy)
        return "\n\n".join(sections)
