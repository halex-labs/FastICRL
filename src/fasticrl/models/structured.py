import logging
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("fasticrl")

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_ATTEMPTS = 3


class StructuredOutputError(RuntimeError):
    """The model did not return a valid instance of the requested schema,
    even after retrying."""


def _coerce(content: Any, schema: type[T]) -> T | None:
    if isinstance(content, schema):
        return content
    try:
        if isinstance(content, dict):
            return schema.model_validate(content)
        if isinstance(content, str) and content.strip():
            return schema.model_validate_json(content)
    except ValidationError:
        pass
    return None


def run_structured(
    run: Callable[[str], Any],
    prompt: str,
    schema: type[T],
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    agent_name: str = "agent",
) -> T:
    """Call ``run(prompt)`` until its ``content`` is a valid ``schema``.

    agno does not raise when a structured response cannot be parsed (for
    example an empty reply after the model spent its whole token budget on
    reasoning); it returns the raw string as ``content``. Passing that on
    breaks later with an unrelated ``AttributeError``, so the content is
    checked here and the call retried.

    Raises:
        StructuredOutputError: no valid output after ``max_attempts`` calls.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    content: Any = None
    for attempt in range(1, max_attempts + 1):
        content = run(prompt).content
        parsed = _coerce(content, schema)
        if parsed is not None:
            return parsed
        logger.warning(
            "%s returned no valid %s (attempt %d/%d): %s",
            agent_name,
            schema.__name__,
            attempt,
            max_attempts,
            _preview(content),
        )

    raise StructuredOutputError(
        f"{agent_name} returned no valid {schema.__name__} after "
        f"{max_attempts} attempt(s); last content: {_preview(content)}"
    )


def _preview(content: Any, limit: int = 200) -> str:
    if content is None:
        return "<None>"
    text = content if isinstance(content, str) else repr(content)
    if not text.strip():
        return "<empty>"
    return text if len(text) <= limit else text[:limit] + "..."
