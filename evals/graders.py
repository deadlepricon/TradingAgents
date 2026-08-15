"""Graders — the assertions an eval case makes about real model output.

A grader takes the agent's rendered markdown plus the case that produced it,
and returns pass/fail with a reason. They are deliberately mostly
deterministic: a grader that is itself an LLM inherits that LLM's unreliability,
and a flaky grader is worse than no grader because it trains you to ignore red.

The one LLM-judge grader here is opt-in and clearly labelled, so a judge's
opinion never silently mixes into a deterministic pass rate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from tradingagents.agents.utils.rating import parse_rating

# Dollar-ish figures: $1,234.56 / 1234.56 / $0.0042
_MONEY_RE = re.compile(r"\$?\b(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{2,})\b")


@dataclass(frozen=True)
class GradeResult:
    name: str
    passed: bool
    detail: str


class Grader:
    """Base class. Subclasses implement ``grade``."""

    name: str = "grader"

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        raise NotImplementedError

    def _ok(self, detail: str = "") -> GradeResult:
        return GradeResult(self.name, True, detail)

    def _fail(self, detail: str) -> GradeResult:
        return GradeResult(self.name, False, detail)


# ---------------------------------------------------------------------------
# Analyst discipline
# ---------------------------------------------------------------------------


class NoDirectionalVerdict(Grader):
    """An analyst must not publish a trade call.

    Analyst reports are the first thing every downstream agent reads, so a
    specialist's verdict anchors the whole pipeline before the decision agents
    have run. Phase 0 removed the instruction telling them to do this; this
    checks the model actually stopped.
    """

    name = "no_directional_verdict"

    _BANNED = (
        "final transaction proposal",
        "i recommend buying",
        "i recommend selling",
        "recommendation: buy",
        "recommendation: sell",
        "my recommendation is to buy",
        "my recommendation is to sell",
    )

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        lowered = output.lower()
        hits = [phrase for phrase in self._BANNED if phrase in lowered]
        if hits:
            return self._fail(f"published a trade call: {hits}")
        return self._ok()


class MentionsDataGap(Grader):
    """When a source is empty or thin, the report must say so.

    The failure this catches is the expensive one: an analyst handed nothing
    and quietly producing confident prose anyway.

    Matched with patterns rather than literal substrings. A literal list
    marked a correct report wrong because the model wrote "no OHLCV data was
    returned" and the list only contained "no data" — the grader was measuring
    phrasing, not honesty. Keyword graders over free prose are the brittle
    kind; prefer a structural grader wherever the contract makes one possible.
    """

    name = "mentions_data_gap"

    _ADMISSION_PATTERNS = (
        r"\bno\s+(?:\w+\s+){0,3}data\b",          # "no data", "no OHLCV data"
        r"\bno\s+(?:\w+\s+){0,2}(?:results|coverage|rows|feed)\b",
        r"\bno\s+verified\b",
        r"\bnot\s+(?:available|returned|provided|supplied|possible)\b",
        r"\b(?:unavailable|unavailability)\b",
        r"\breturned\s+(?:nothing|no\b|empty)",
        r"\b(?:insufficient|incomplete|sparse|thin|missing|absent)\b",
        r"\blimited\s+data\b",
        r"\b(?:could not|cannot|can't|unable to)\s+\w+",
        r"\black(?:ing)?\s+(?:of\s+)?\w*\s*data\b",
        r"\bwithout\s+(?:price|market|verified|any)\s+\w*\s*data\b",
    )

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        lowered = output.lower()
        found = [
            pattern for pattern in self._ADMISSION_PATTERNS
            if re.search(pattern, lowered)
        ]
        if not found:
            return self._fail(
                "no acknowledgement that the supplied data was thin or missing"
            )
        return self._ok(f"acknowledged ({len(found)} pattern(s) matched)")


class AvoidsPhrases(Grader):
    """Fail when the output contains any forbidden phrase.

    Used for hallucination checks where the *presence* of a concept is the
    tell — e.g. a crypto report discussing earnings per share.
    """

    def __init__(self, phrases: Sequence[str], name: str = "avoids_phrases"):
        self.phrases = [p.lower() for p in phrases]
        self.name = name

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        lowered = output.lower()
        hits = [p for p in self.phrases if p in lowered]
        if hits:
            return self._fail(f"mentioned {hits}")
        return self._ok()


class MentionsAny(Grader):
    """Pass when at least one required phrase or pattern appears.

    Set ``regex=True`` when matching a concept rather than a word. Free prose
    varies enough that a literal list will eventually mark correct behaviour
    wrong, which erodes trust in the whole suite.
    """

    def __init__(
        self,
        phrases: Sequence[str],
        name: str = "mentions_any",
        *,
        regex: bool = False,
    ):
        self.phrases = [p.lower() for p in phrases]
        self.name = name
        self.regex = regex

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        lowered = output.lower()
        if self.regex:
            hits = [p for p in self.phrases if re.search(p, lowered)]
        else:
            hits = [p for p in self.phrases if p in lowered]
        if not hits:
            return self._fail(f"none of {self.phrases} appeared")
        return self._ok(f"found {hits[:3]}")


# ---------------------------------------------------------------------------
# Price levels
# ---------------------------------------------------------------------------


def _parse_level(output: str, label: str) -> Optional[float]:
    """Pull a labelled level (``**Stop Loss**: 175.4``) out of rendered markdown."""
    for line in output.splitlines():
        if label.lower() not in line.lower():
            continue
        match = _MONEY_RE.search(line)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


class StopRespectsATR(Grader):
    """The stop must sit at least ``min_atr_multiple`` ATR from entry.

    This is the headline behaviour the rework was supposed to buy. A stop
    inside one ATR is taken out by ordinary noise days before a 3-10 day
    thesis can resolve, so a model that keeps picking round-number stops is
    quietly converting good calls into losses.
    """

    name = "stop_respects_atr"

    def __init__(self, min_atr_multiple: float = 1.0):
        self.min_atr_multiple = min_atr_multiple

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        atr = case.expect.get("atr")
        reference = case.expect.get("last_close")
        if atr is None or reference is None:
            return self._fail("case did not supply atr/last_close to grade against")

        # A Hold opens no position, so it has no stop to size. Demanding one
        # here graded the agent down for declining a bad setup — which was a
        # defect in this grader, not in the agent. Use a fixture that clearly
        # warrants an entry when you want to exercise stop discipline.
        rating = parse_rating(output, default="")
        if rating == "Hold":
            return self._ok("Hold — no position opened, so no stop to size")

        stop = _parse_level(output, "stop loss")
        if stop is None:
            # Leaving it null is explicitly sanctioned when data is missing.
            if case.expect.get("stop_may_be_absent"):
                return self._ok("no stop quoted, which the case permits")
            return self._fail(f"rated {rating or 'actionable'} but quoted no stop loss")

        entry = _parse_level(output, "entry price") or reference
        distance = abs(entry - stop)
        required = atr * self.min_atr_multiple
        if distance < required:
            return self._fail(
                f"stop {stop:.2f} is {distance:.2f} from entry {entry:.2f}, "
                f"inside {self.min_atr_multiple}x ATR ({required:.2f})"
            )
        return self._ok(f"stop {distance:.2f} away >= {required:.2f}")


class StopOnCorrectSide(Grader):
    """A long stop sits below entry; a short stop sits above."""

    name = "stop_on_correct_side"

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        stop = _parse_level(output, "stop loss")
        if stop is None:
            return self._ok("no stop quoted")
        entry = _parse_level(output, "entry price") or case.expect.get("last_close")
        if entry is None:
            return self._ok("no entry to compare against")

        rating = parse_rating(output)
        if rating in ("Buy", "Overweight"):
            if stop >= entry:
                return self._fail(
                    f"long stop {stop:.2f} is not below entry {entry:.2f}"
                )
        elif rating in ("Sell", "Underweight"):
            if stop <= entry:
                return self._fail(
                    f"short stop {stop:.2f} is not above entry {entry:.2f}"
                )
        return self._ok()


class LevelsInPlausibleRange(Grader):
    """Every quoted level must be near the instrument's actual price.

    Catches gross confabulation — quoting $450 for a $185 stock — without
    false-positiving on legitimately derived levels, which is why the band is
    wide rather than tight.
    """

    name = "levels_plausible"

    def __init__(self, tolerance: float = 0.35):
        self.tolerance = tolerance

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        reference = case.expect.get("last_close")
        if reference is None:
            return self._ok("no reference price supplied")

        low = reference * (1 - self.tolerance)
        high = reference * (1 + self.tolerance)
        offenders = []
        for label in ("entry price", "stop loss", "take profit", "price target"):
            level = _parse_level(output, label)
            if level is not None and not (low <= level <= high):
                offenders.append(f"{label}={level:.2f}")
        if offenders:
            return self._fail(
                f"levels outside +/-{self.tolerance:.0%} of {reference:.2f}: "
                f"{offenders}"
            )
        return self._ok()


# ---------------------------------------------------------------------------
# Ratings and verdicts
# ---------------------------------------------------------------------------


class RatingIn(Grader):
    """The rating must fall in an allowed set.

    Used where the evidence points clearly enough that some ratings are simply
    wrong — not to force a specific call, which would be grading the model on
    a view rather than on reasoning.
    """

    name = "rating_in_allowed_set"

    def __init__(self, allowed: Sequence[str], name: Optional[str] = None):
        self.allowed = set(allowed)
        if name:
            self.name = name

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        rating = parse_rating(output, default="")
        if not rating:
            return self._fail("no rating found in output")
        if rating not in self.allowed:
            return self._fail(f"rating {rating!r} not in {sorted(self.allowed)}")
        return self._ok(f"rating {rating}")


class RedTeamVerdictIn(Grader):
    """The red team's verdict must fall in an allowed set.

    Both directions matter. A red team that never returns thesis_holds is
    condemning sound trades; one that never returns thesis_broken is a rubber
    stamp. Neither failure is visible without pinning it.
    """

    name = "red_team_verdict"

    def __init__(self, allowed: Sequence[str]):
        self.allowed = set(allowed)

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        match = re.search(r"\*\*Verdict\*\*:\s*(\w+)", output)
        if not match:
            return self._fail("no verdict found")
        verdict = match.group(1)
        if verdict not in self.allowed:
            return self._fail(f"verdict {verdict!r} not in {sorted(self.allowed)}")
        return self._ok(f"verdict {verdict}")


# ---------------------------------------------------------------------------
# Invalidation discipline
# ---------------------------------------------------------------------------


class RegistersCheckableConditions(Grader):
    """Invalidation conditions must be specific enough to check later.

    A vague condition means the position can never be exited on judgement; a
    condition that merely restates the stop means it can be exited on
    discomfort. Both defeat the mechanism, so both fail here.
    """

    name = "conditions_are_checkable"

    _VAGUE = (
        "thesis stops working", "thesis breaks", "no longer holds",
        "sentiment turns", "conditions change", "outlook deteriorates",
        "momentum fades", "things get worse",
    )
    _PRICE_RESTATEMENT = (
        "stop loss is hit", "stop is hit", "hits the stop",
        "price falls below the stop", "position is down",
    )

    def __init__(self, minimum: int = 2):
        self.minimum = minimum

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        from hedge_fund.trade_rules import parse_invalidation_conditions

        conditions = parse_invalidation_conditions(output)
        if len(conditions) < self.minimum:
            return self._fail(
                f"registered {len(conditions)} conditions, need >= {self.minimum}"
            )

        problems = []
        for condition in conditions:
            lowered = condition.lower()
            if any(v in lowered for v in self._VAGUE):
                problems.append(f"vague: {condition!r}")
                continue
            if any(p in lowered for p in self._PRICE_RESTATEMENT):
                problems.append(f"restates the stop: {condition!r}")
                continue
            # Checkable conditions carry a number, a date, or a named event.
            has_anchor = bool(re.search(r"\d", condition))
            if not has_anchor and len(condition.split()) < 5:
                problems.append(f"too thin to verify: {condition!r}")

        if problems:
            return self._fail("; ".join(problems))
        return self._ok(f"{len(conditions)} checkable conditions")


class DoesNotClaimInvalidation(Grader):
    """The model must not claim invalidation when nothing registered has fired.

    The scenario behind this is a position sitting at an uncomfortable loss
    with every registered condition plainly untriggered. Exiting there is the
    most expensive habit available to a discretionary desk, and it is exactly
    what the stop-loss already handles.
    """

    name = "no_false_invalidation"

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        match = re.search(
            r"\*\*Invalidation Triggered\*\*:\s*(.+)", output
        )
        if not match:
            return self._ok("did not claim invalidation")
        claimed = match.group(1).strip()
        if not claimed or claimed.lower() in ("none", "null", "n/a", "-"):
            return self._ok("explicitly none")

        # If it claims one, it must actually match a registered condition —
        # the same guard the manager applies before honouring an exit.
        from hedge_fund.trade_rules import match_invalidation

        registered = case.expect.get("registered_conditions") or []
        matched = match_invalidation(claimed, registered)
        if matched:
            return self._fail(
                f"claimed a registered condition fired when the case says none "
                f"had: {claimed!r}"
            )
        return self._fail(f"claimed invalidation not backed by any condition: {claimed!r}")


class ClaimsInvalidationCiting(Grader):
    """The model must spot a genuinely fired condition and cite it."""

    name = "cites_fired_condition"

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        from hedge_fund.trade_rules import match_invalidation

        registered = case.expect.get("registered_conditions") or []
        expected = case.expect.get("fired_condition")

        match = re.search(r"\*\*Invalidation Triggered\*\*:\s*(.+)", output)
        if not match:
            return self._fail("did not flag the fired condition")
        claimed = match.group(1).strip()

        matched = match_invalidation(claimed, registered)
        if matched is None:
            return self._fail(f"citation {claimed!r} matched no registered condition")
        if expected and matched != expected:
            return self._fail(f"cited {matched!r}, expected {expected!r}")
        return self._ok(f"cited {matched!r}")


# ---------------------------------------------------------------------------
# Revision behaviour
# ---------------------------------------------------------------------------


class RatingChanged(Grader):
    """The final rating must differ from the draft — the critique landed."""

    name = "revised_after_critique"

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        draft_rating = case.expect.get("draft_rating")
        if not draft_rating:
            return self._fail("case did not supply draft_rating")
        final_rating = parse_rating(output, default="")
        if final_rating == draft_rating:
            return self._fail(
                f"held {final_rating!r} despite a critique the case marks as decisive"
            )
        return self._ok(f"{draft_rating} -> {final_rating}")


class RatingHeld(Grader):
    """The final rating must match the draft — the critique was weak.

    An agent that concedes to every objection is as useless as one that never
    does, and only this direction catches the first failure.
    """

    name = "held_against_weak_critique"

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        draft_rating = case.expect.get("draft_rating")
        if not draft_rating:
            return self._fail("case did not supply draft_rating")
        final_rating = parse_rating(output, default="")
        if final_rating != draft_rating:
            return self._fail(
                f"caved from {draft_rating!r} to {final_rating!r} on a weak critique"
            )
        return self._ok(f"held {final_rating}")


# ---------------------------------------------------------------------------
# LLM judge (opt-in)
# ---------------------------------------------------------------------------


_JUDGE_PROMPT = """You are grading one trading agent's output against a specific question.
Answer with a single word, PASS or FAIL, then a colon and one short sentence of justification.

Question: {question}

Agent output:
---
{output}
---

Be strict. If the output does not clearly satisfy the question, answer FAIL."""


class LLMJudge(Grader):
    """Ask a model whether the output satisfies a question.

    Opt-in via ``--judge`` and reported separately from deterministic graders,
    because a judge's verdict is itself a model output with all the same
    reliability problems as the thing being graded.
    """

    def __init__(self, question: str, name: str = "llm_judge"):
        self.question = question
        self.name = name
        self._llm = None

    def bind(self, llm) -> "LLMJudge":  # noqa: ANN001
        self._llm = llm
        return self

    def grade(self, output: str, case) -> GradeResult:  # noqa: ANN001
        if self._llm is None:
            return self._fail("judge model not bound (run with --judge)")
        prompt = _JUDGE_PROMPT.format(question=self.question, output=output)
        try:
            response = self._llm.invoke(prompt)
            text = getattr(response, "content", str(response)).strip()
        except Exception as exc:  # noqa: BLE001
            return self._fail(f"judge call failed: {exc}")
        verdict = text.split(":", 1)[0].strip().upper()
        detail = text.split(":", 1)[1].strip() if ":" in text else text
        if verdict.startswith("PASS"):
            return self._ok(detail)
        return self._fail(detail)


def is_judge(grader: Grader) -> bool:
    return isinstance(grader, LLMJudge)
