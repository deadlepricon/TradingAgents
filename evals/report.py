"""Rendering and baseline comparison for eval runs.

The comparison path is the point of the whole suite. An absolute pass rate is
mildly interesting; "the stop-respects-ATR case dropped from 100% to 40% after
that prompt edit" is what actually protects the system.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from evals.runner import CaseResult


def to_dict(results: List[CaseResult], meta: Optional[dict] = None) -> dict:
    """Serialise a run for storage and later comparison."""
    return {
        "meta": meta or {},
        "cases": {
            r.case.id: {
                "agent": r.case.agent,
                "description": r.case.description,
                "tags": r.case.tags,
                "threshold": r.case.threshold,
                "pass_rate": r.pass_rate,
                "passed": r.passed,
                "samples": len(r.samples),
                "graders": r.grader_rates(),
                "failures": r.failure_details(limit=5),
                "mean_seconds": (
                    sum(s.elapsed for s in r.samples) / len(r.samples)
                    if r.samples else 0.0
                ),
            }
            for r in results
        },
    }


def save(results: List[CaseResult], path: Path, meta: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_dict(results, meta), indent=2), encoding="utf-8")


def _bar(rate: float, width: int = 10) -> str:
    filled = round(rate * width)
    return "█" * filled + "·" * (width - filled)


def render_table(results: List[CaseResult]) -> str:
    """Human-readable per-case summary."""
    lines = [
        "",
        f"{'case':<42} {'rate':>6}  {'':<10} {'thr':>5}  result",
        "-" * 78,
    ]
    for r in sorted(results, key=lambda x: (x.passed, x.case.id)):
        mark = "PASS" if r.passed else "FAIL"
        lines.append(
            f"{r.case.id:<42} {r.pass_rate:>5.0%}  {_bar(r.pass_rate):<10} "
            f"{r.case.threshold:>4.0%}  {mark}"
        )
    return "\n".join(lines)


def render_failures(results: List[CaseResult]) -> str:
    """Detail for every failing case, including which grader slipped."""
    failing = [r for r in results if not r.passed]
    if not failing:
        return "\nAll cases passed.\n"

    lines = ["", "Failures", "=" * 78]
    for r in failing:
        lines.append(f"\n{r.case.id}  ({r.pass_rate:.0%} < {r.case.threshold:.0%})")
        lines.append(f"  {r.case.description}")
        rates = r.grader_rates()
        for name, rate in sorted(rates.items(), key=lambda kv: kv[1]):
            if rate < 1.0:
                lines.append(f"    {name}: {rate:.0%}")
        for detail in r.failure_details(limit=3):
            lines.append(f"    - {detail}")
    return "\n".join(lines)


def render_summary(results: List[CaseResult]) -> str:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    by_tag: Dict[str, List[bool]] = {}
    for r in results:
        for tag in r.case.tags:
            by_tag.setdefault(tag, []).append(r.passed)

    lines = ["", f"Overall: {passed}/{total} cases passed"]
    if by_tag:
        parts = [
            f"{tag} {sum(v)}/{len(v)}" for tag, v in sorted(by_tag.items())
        ]
        lines.append("By tag:  " + "  |  ".join(parts))

    critical = [r for r in results if "critical" in r.case.tags and not r.passed]
    if critical:
        lines.append("")
        lines.append(
            "CRITICAL cases failing: " + ", ".join(r.case.id for r in critical)
        )
    return "\n".join(lines)


@dataclass
class Delta:
    case_id: str
    before: float
    after: float

    @property
    def change(self) -> float:
        return self.after - self.before


def compare(results: List[CaseResult], baseline_path: Path) -> str:
    """Diff this run against a saved one and surface regressions first."""
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return f"\nCould not read baseline {baseline_path}: {exc}\n"

    base_cases = baseline.get("cases", {})
    regressions: List[Delta] = []
    improvements: List[Delta] = []
    new_cases: List[str] = []

    for r in results:
        prior = base_cases.get(r.case.id)
        if prior is None:
            new_cases.append(r.case.id)
            continue
        delta = Delta(r.case.id, prior.get("pass_rate", 0.0), r.pass_rate)
        if delta.change < -0.001:
            regressions.append(delta)
        elif delta.change > 0.001:
            improvements.append(delta)

    dropped = [cid for cid in base_cases if cid not in {r.case.id for r in results}]

    lines = ["", f"Compared against {baseline_path.name}", "=" * 78]
    if regressions:
        lines.append("\nREGRESSIONS")
        for d in sorted(regressions, key=lambda x: x.change):
            lines.append(
                f"  {d.case_id:<42} {d.before:.0%} -> {d.after:.0%}  ({d.change:+.0%})"
            )
    if improvements:
        lines.append("\nImprovements")
        for d in sorted(improvements, key=lambda x: -x.change):
            lines.append(
                f"  {d.case_id:<42} {d.before:.0%} -> {d.after:.0%}  ({d.change:+.0%})"
            )
    if new_cases:
        lines.append("\nNew cases: " + ", ".join(new_cases))
    if dropped:
        lines.append("Not run this time: " + ", ".join(dropped))
    if not (regressions or improvements or new_cases or dropped):
        lines.append("\nNo change.")
    return "\n".join(lines)
