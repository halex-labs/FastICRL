"""Checked structured-output calls.

When a model's reply cannot be parsed into an agent's ``output_schema`` (an
empty reply because reasoning used up ``max_tokens``, truncated JSON, ...),
agno does not raise: it logs "Failed to convert response to output_schema"
and hands back the raw string as ``RunOutput.content``. Code that trusts the
content then fails much later with errors like ``'str' object has no
attribute 'learning_output'``. ``run_structured`` checks the content right
away, retries the call and finally raises ``StructuredOutputError``.
"""

import logging
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("fasticrl")

SchemaT = TypeVar("SchemaT", bound=BaseModel)

JSON_ONLY_HINT = (
    "\n\nIMPORTANT: Your previous reply was empty or not valid JSON. "
    "Respond ONLY with the JSON object matching the schema — no other text."
)


class StructuredOutputError(RuntimeError):
    """The model gave no reply matching the expected schema, even after
    retrying.

    ``finish_reason`` is only known if something stored it in
    ``RunOutput.model_provider_data["finish_reason"]`` (agno drops it by
    default); otherwise it is ``"unknown"``. ``finish_reason == "length"``
    together with a high ``reasoning_chars`` means the model spent its whole
    token budget on reasoning.
    """

    def __init__(
        self,
        agent_name: str,
        schema: type[BaseModel],
        attempts: int,
        content: Any,
        finish_reason: str | None = None,
        output_tokens: int | None = None,
        reasoning_chars: int | None = None,
    ):
        self.agent_name = agent_name
        self.schema = schema
        self.attempts = attempts
        self.content_type = type(content).__name__
        self.content_length = len(content) if isinstance(content, str) else None
        self.finish_reason = finish_reason or "unknown"
        self.output_tokens = output_tokens
        self.reasoning_chars = reasoning_chars
        super().__init__(
            f"{agent_name}: no valid {schema.__name__} after {attempts} call(s) "
            f"(finish_reason={self.finish_reason}, "
            f"content={self.content_type} of length {self.content_length}, "
            f"output_tokens={output_tokens}, reasoning_chars={reasoning_chars})"
        )


class TrainingAbortedError(RuntimeError):
    """``ICRLLearner.auto_learn`` gave up: too many training attempts failed
    in a row, or not a single attempt succeeded. The last underlying error is
    available as ``last_error`` (and as ``__cause__``)."""

    def __init__(
        self, reason: str, skipped: int, successful: int, last_error: Exception
    ):
        self.skipped = skipped
        self.successful = successful
        self.last_error = last_error
        super().__init__(
            f"Training aborted: {reason} "
            f"({skipped} attempt(s) skipped, {successful} succeeded). "
            f"Last error: {last_error}"
        )


def _coerce(content: Any, schema: type[SchemaT]) -> SchemaT | None:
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


def _diagnostics(run_out: Any) -> dict:
    provider_data = getattr(run_out, "model_provider_data", None)
    if not isinstance(provider_data, dict):
        provider_data = {}
    metrics = getattr(run_out, "metrics", None)
    reasoning = getattr(run_out, "reasoning_content", None)
    output_tokens = getattr(metrics, "output_tokens", None)
    return dict(
        finish_reason=provider_data.get("finish_reason"),
        output_tokens=output_tokens if isinstance(output_tokens, int) else None,
        reasoning_chars=len(reasoning) if isinstance(reasoning, str) and reasoning else None,
    )


def run_structured(
    agent: Any,
    run: Callable[[str], Any],
    prompt: str,
    schema: type[SchemaT],
    retries: int = 2,
) -> SchemaT:
    """Call ``run(prompt)`` and return its content as ``schema``.

    A reply that is not ``schema`` (nor a dict / JSON string validating
    against it) is retried up to ``retries`` times, with a hint to answer
    with the JSON object only. Raises ``StructuredOutputError`` if no call
    gave a valid reply. ``agent`` is only used for its name in messages.
    """
    if retries < 0:
        raise ValueError("retries must not be negative")
    name = getattr(agent, "name", None) or type(agent).__name__
    calls = retries + 1

    for call in range(1, calls + 1):
        run_out = run(prompt if call == 1 else prompt + JSON_ONLY_HINT)
        result = _coerce(run_out.content, schema)
        if result is not None:
            if call > 1:
                logger.info(
                    "%s: valid %s on call %d/%d", name, schema.__name__, call, calls
                )
            return result
        diagnostics = _diagnostics(run_out)
        logger.warning(
            "%s: reply is not a valid %s (call %d/%d, content %s of length %s, "
            "finish_reason=%s, output_tokens=%s, reasoning_chars=%s) — %s",
            name,
            schema.__name__,
            call,
            calls,
            type(run_out.content).__name__,
            len(run_out.content) if isinstance(run_out.content, str) else None,
            diagnostics["finish_reason"] or "unknown",
            diagnostics["output_tokens"],
            diagnostics["reasoning_chars"],
            "retrying" if call < calls else "giving up",
        )

    raise StructuredOutputError(name, schema, calls, run_out.content, **diagnostics)
