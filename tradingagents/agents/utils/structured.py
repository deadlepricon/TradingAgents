"""Shared helpers for invoking an agent with structured output and a graceful fallback.

Every agent that produces a typed decision follows the same pattern:

1. At agent creation, wrap the LLM with ``with_structured_output(Schema)`` so
   the model returns a typed Pydantic instance. If the provider does not
   support structured output, the wrap is skipped and the agent uses free-text
   generation instead.
2. At invocation, run the structured call and render the result back to the
   markdown that the rest of the system parses.

The rendered markdown is a **contract**, not decoration. ``parse_rating`` reads
``**Rating**:`` out of it, the memory log tags entries with that rating, and
``hedge_fund.trade_rules.build_position_plan`` regexes ``**Stop Loss**`` and
``**Take Profit**`` out of it into the levels that govern real automatic exits.

The previous version broke that contract on the error path. When a provider
returned ``None`` from a structured call — which deepseek does intermittently,
on multiple schemas and multiple models — ``render(None)`` raised, the handler
swallowed it, and the fallback returned the model's raw prose. That prose
carries no ``**Stop Loss**`` line, so the position silently took the
config-default percentage stop instead of the ATR-derived one, which is exactly
the fixed-percentage stop the ATR work existed to remove.

The behavioural eval suite caught this at roughly one call in three to six.

Three changes close it:

* A ``None`` or wrong-typed result is recognised explicitly rather than being
  discovered by letting ``render`` raise, so the failure is legible in logs.
* The structured call is retried once, because the failure is intermittent.
* The free-text fallback asks for JSON matching the schema, parses it, and
  renders through the same path — so the markdown contract survives the
  fallback instead of being abandoned by it.

Only if that JSON parse also fails does raw prose get returned, and that path
logs an error rather than a warning because downstream parsing will silently
degrade.
"""

from __future__ import annotations

import json
import logging
import re
from enum import Enum
from typing import Any, Callable, Optional, TypeVar, get_args, get_origin

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def bind_structured(llm: Any, schema: type[T], agent_name: str) -> Optional[Any]:
    """Return ``llm.with_structured_output(schema)`` or ``None`` if unsupported.

    Logs a warning when the binding fails so the user understands the agent
    will use free-text generation for every call instead of one-shot fallback.
    """
    try:
        return llm.with_structured_output(schema)
    except (NotImplementedError, AttributeError) as exc:
        logger.warning(
            "%s: provider does not support with_structured_output (%s); "
            "falling back to free-text generation",
            agent_name, exc,
        )
        return None


# ---------------------------------------------------------------------------
# JSON fallback contract
# ---------------------------------------------------------------------------


def _field_hint(annotation: Any) -> str:
    """Describe a field's expected JSON shape in a few words."""
    origin = get_origin(annotation)
    args = get_args(annotation)

    # Optional[X] / Union[X, None]
    if origin is not None and type(None) in args:
        inner = [a for a in args if a is not type(None)]
        if inner:
            return f"{_field_hint(inner[0])} or null"
        return "null"

    if origin in (list, set, tuple):
        inner = _field_hint(args[0]) if args else "string"
        return f"array of {inner}"

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return "one of: " + " | ".join(repr(m.value) for m in annotation)

    if annotation is bool:
        return "true or false"
    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    return "string"


def json_contract(schema: type[BaseModel]) -> str:
    """Build a free-text instruction that reproduces the schema as JSON.

    Used only on the fallback path. Derived from the schema rather than
    hand-written per agent so a new field cannot be silently dropped from the
    fallback while remaining present in the structured path.
    """
    lines = [
        "",
        "",
        "---",
        "Return ONLY valid JSON — no markdown fences, no commentary before or "
        "after. Use exactly these keys:",
        "{",
    ]
    fields = list(schema.model_fields.items())
    for index, (name, field) in enumerate(fields):
        hint = _field_hint(field.annotation)
        comma = "," if index < len(fields) - 1 else ""
        lines.append(f'  "{name}": <{hint}>{comma}')
    lines.append("}")
    return "\n".join(lines)


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_blob(text: str) -> str:
    """Pull a JSON object out of model output, fenced or bare."""
    text = (text or "").strip()
    fenced = _FENCED_JSON_RE.search(text)
    if fenced:
        return fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _message_text(response: Any) -> str:
    """Extract plain text from whatever the provider returned."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


# ---------------------------------------------------------------------------
# Invocation
# ---------------------------------------------------------------------------


def _try_structured(
    structured_llm: Any,
    schema: Optional[type[T]],
    prompt: Any,
    agent_name: str,
    attempt: int,
) -> Optional[T]:
    """One structured attempt. Returns a valid instance or None."""
    try:
        result = structured_llm.invoke(prompt)
    except Exception as exc:  # noqa: BLE001 — any provider failure is retryable
        logger.warning(
            "%s: structured-output call raised on attempt %d (%s)",
            agent_name, attempt, exc,
        )
        return None

    if result is None:
        # Observed intermittently from deepseek across several schemas. Left
        # unhandled this silently cost the caller its markdown contract.
        logger.warning(
            "%s: structured output returned None on attempt %d", agent_name, attempt
        )
        return None

    if schema is not None and not isinstance(result, schema):
        logger.warning(
            "%s: structured output returned %s, expected %s, on attempt %d",
            agent_name, type(result).__name__, schema.__name__, attempt,
        )
        return None

    return result


def invoke_structured_or_freetext(
    structured_llm: Optional[Any],
    plain_llm: Any,
    prompt: Any,
    render: Callable[[T], str],
    agent_name: str,
    schema: Optional[type[T]] = None,
    *,
    retries: int = 1,
) -> str:
    """Produce the agent's rendered markdown, preserving the contract on failure.

    ``prompt`` is whatever the underlying LLM accepts (a string, or a list of
    message dicts). The same value is forwarded to every path so the fallback
    sees what the structured call did.

    ``schema`` enables the JSON fallback. It is optional only so existing
    callers keep working; without it the fallback can still return prose but
    cannot rebuild the typed object, so agents whose output is parsed
    downstream should always pass it.
    """
    if structured_llm is not None:
        for attempt in range(1, retries + 2):
            result = _try_structured(
                structured_llm, schema, prompt, agent_name, attempt
            )
            if result is not None:
                try:
                    return render(result)
                except Exception as exc:  # noqa: BLE001 — bad render, not bad call
                    logger.warning(
                        "%s: could not render structured result (%s)",
                        agent_name, exc,
                    )
                    break

    # Fallback: ask for the same object as JSON so the contract survives.
    if schema is not None:
        json_prompt = _with_suffix(prompt, json_contract(schema))
        try:
            response = plain_llm.invoke(json_prompt)
            parsed = schema.model_validate_json(
                extract_json_blob(_message_text(response))
            )
            logger.info(
                "%s: recovered a valid %s via the JSON fallback",
                agent_name, schema.__name__,
            )
            return render(parsed)
        except (ValidationError, ValueError, TypeError) as exc:
            logger.warning(
                "%s: JSON fallback did not parse (%s); returning raw text",
                agent_name, exc,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: JSON fallback call failed (%s)", agent_name, exc)

    # Last resort. Downstream parsing of ratings and price levels will not find
    # what it needs in free prose, so this is an error rather than a warning.
    logger.error(
        "%s: returning unstructured prose — downstream rating and price-level "
        "parsing will fall back to defaults for this decision",
        agent_name,
    )
    response = plain_llm.invoke(prompt)
    return _message_text(response)


def _with_suffix(prompt: Any, suffix: str) -> Any:
    """Append *suffix* to a prompt, whatever shape the caller used."""
    if isinstance(prompt, str):
        return prompt + suffix
    if isinstance(prompt, list) and prompt:
        appended = list(prompt)
        last = appended[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            appended[-1] = {**last, "content": last["content"] + suffix}
            return appended
        # LangChain message objects: append a trailing human turn instead of
        # mutating one, since their content may not be a plain string.
        return appended + [{"role": "user", "content": suffix.strip()}]
    return prompt
