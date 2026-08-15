"""Execute eval cases against real models and collect graded results.

Two properties matter here and are enforced rather than hoped for:

**Offline.** Cases supply frozen market data, so a run measures the model, not
whatever yfinance returned this morning, and results stay comparable across
weeks. Tool-using analysts are run with their tool budget already exhausted,
which is existing production machinery (``max_tool_rounds``) rather than a
test-only code path — the agent writes its report from the data in the prompt,
which is exactly the behaviour being graded.

**Sampled.** Models are stochastic, so a single run of a case tells you very
little. Each case runs N times and reports a pass rate against a threshold.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from evals.cases import (
    AGENT_CATALYST,
    AGENT_MARKET,
    AGENT_PM_DRAFT,
    AGENT_PM_FINAL,
    AGENT_RED_TEAM,
    EvalCase,
)
from evals.graders import GradeResult, is_judge

logger = logging.getLogger(__name__)


@dataclass
class SampleResult:
    """One invocation of one case."""

    sample: int
    output: str
    grades: List[GradeResult]
    elapsed: float
    error: Optional[str] = None

    @property
    def passed(self) -> bool:
        return not self.error and all(g.passed for g in self.grades)


@dataclass
class CaseResult:
    """All samples for one case."""

    case: EvalCase
    samples: List[SampleResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        if not self.samples:
            return 0.0
        return sum(1 for s in self.samples if s.passed) / len(self.samples)

    @property
    def passed(self) -> bool:
        return self.pass_rate >= self.case.threshold

    def grader_rates(self) -> Dict[str, float]:
        """Pass rate per individual grader — shows *which* behaviour slipped."""
        totals: Dict[str, List[bool]] = {}
        for sample in self.samples:
            for grade in sample.grades:
                totals.setdefault(grade.name, []).append(grade.passed)
        return {
            name: sum(results) / len(results) for name, results in totals.items()
        }

    def failure_details(self, limit: int = 3) -> List[str]:
        details = []
        for sample in self.samples:
            if sample.error:
                details.append(f"sample {sample.sample}: ERROR {sample.error}")
                continue
            for grade in sample.grades:
                if not grade.passed:
                    details.append(
                        f"sample {sample.sample}: {grade.name} — {grade.detail}"
                    )
        return details[:limit]


def _build_llm(config: dict, model: Optional[str] = None):
    """Create a raw LLM client from the project's normal factory."""
    from tradingagents.llm_clients import create_llm_client

    kwargs: dict = {}
    temperature = config.get("temperature")
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    timeout = config.get("llm_timeout")
    if timeout:
        kwargs["timeout"] = float(timeout)

    client = create_llm_client(
        provider=config.get("llm_provider", "openai"),
        model=model or config.get("deep_think_llm"),
        base_url=config.get("backend_url"),
        **kwargs,
    )
    return client.get_llm()


def _invoke_agent(case: EvalCase, llm) -> str:  # noqa: ANN001
    """Run the agent this case targets and return its rendered output."""
    from tradingagents.agents.analysts.catalyst_analyst import create_catalyst_analyst
    from tradingagents.agents.analysts.market_analyst import create_market_analyst
    from tradingagents.agents.managers.instrument_pm import create_instrument_pm
    from tradingagents.agents.risk_mgmt.red_team import create_red_team

    if case.agent == AGENT_MARKET:
        return create_market_analyst(llm)(case.state).get("market_report", "")
    if case.agent == AGENT_CATALYST:
        return create_catalyst_analyst(llm)(case.state).get("catalyst_report", "")
    if case.agent == AGENT_PM_DRAFT:
        return create_instrument_pm(llm, phase="draft")(case.state).get(
            "draft_decision", ""
        )
    if case.agent == AGENT_PM_FINAL:
        return create_instrument_pm(llm, phase="final")(case.state).get(
            "final_trade_decision", ""
        )
    if case.agent == AGENT_RED_TEAM:
        return create_red_team(llm)(case.state).get("red_team_critique", "")
    raise ValueError(f"unknown agent for case {case.id}: {case.agent}")


def _run_sample(case: EvalCase, llm, index: int) -> SampleResult:  # noqa: ANN001
    started = time.monotonic()
    try:
        output = _invoke_agent(case, llm)
    except Exception as exc:  # noqa: BLE001 — a broken case must not sink the run
        logger.warning("Case %s sample %d failed: %s", case.id, index, exc)
        return SampleResult(
            sample=index, output="", grades=[],
            elapsed=time.monotonic() - started, error=str(exc),
        )

    elapsed = time.monotonic() - started
    if not output.strip():
        return SampleResult(
            sample=index, output="", grades=[], elapsed=elapsed,
            error="agent produced no output",
        )

    grades = [grader.grade(output, case) for grader in case.graders]
    return SampleResult(sample=index, output=output, grades=grades, elapsed=elapsed)


def run_cases(
    cases: List[EvalCase],
    *,
    config: dict,
    samples: int = 3,
    model: Optional[str] = None,
    judge_model: Optional[str] = None,
    concurrency: int = 4,
    on_case_done=None,
) -> List[CaseResult]:
    """Run every case ``samples`` times and grade the output.

    Tool-using analysts are forced to write from the prompt by setting
    ``max_tool_rounds`` to 0 for the duration of the run, so no case can reach
    the network for market data.
    """
    from tradingagents.dataflows.config import get_config, set_config

    llm = _build_llm(config, model)

    # Bind any LLM judges to their own model so a judge failure is attributable.
    judge_llm = None
    for case in cases:
        for grader in case.graders:
            if is_judge(grader):
                if judge_llm is None:
                    judge_llm = _build_llm(config, judge_model or model)
                grader.bind(judge_llm)

    previous = dict(get_config() or {})
    eval_config = dict(previous)
    eval_config.update(config)
    # Force analysts to report from prompt data — no tool calls, no network.
    eval_config["max_tool_rounds"] = 0
    set_config(eval_config)

    results: List[CaseResult] = []
    try:
        for case in cases:
            result = CaseResult(case=case)
            workers = max(1, min(concurrency, samples))
            if workers == 1:
                for i in range(samples):
                    result.samples.append(_run_sample(case, llm, i))
            else:
                with ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix=f"eval-{case.id}"
                ) as pool:
                    futures = {
                        pool.submit(_run_sample, case, llm, i): i
                        for i in range(samples)
                    }
                    for future in as_completed(futures):
                        result.samples.append(future.result())
                result.samples.sort(key=lambda s: s.sample)

            results.append(result)
            if on_case_done is not None:
                on_case_done(result)
    finally:
        set_config(previous)

    return results
