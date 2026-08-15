"""CLI for the agent eval suite.

    python -m evals.main --list
    python -m evals.main --dry-run
    python -m evals.main --samples 3
    python -m evals.main --tag critical --samples 5
    python -m evals.main --baseline evals/results/baseline.json

Every run costs real API calls: roughly ``cases x samples`` of them. Start with
``--dry-run`` to see the plan and ``--tag critical`` to spend the budget where a
regression would actually hurt.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from evals import cases as case_module
from evals import report as report_module
from evals.runner import run_cases

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="evals", description="Behavioural evals for the trading agents"
    )
    parser.add_argument("--samples", type=int, default=3,
                        help="Runs per case; models are stochastic (default 3)")
    parser.add_argument("--case", action="append", default=None,
                        help="Run only these case ids (repeatable)")
    parser.add_argument("--agent", action="append", default=None,
                        help="Run only cases targeting these agents (repeatable)")
    parser.add_argument("--tag", action="append", default=None,
                        help="Run only cases with these tags (repeatable)")
    parser.add_argument("--model", default=None,
                        help="Override the model under test")
    parser.add_argument("--tier", choices=("quiet", "active"), default="quiet",
                        help=(
                            "Which production model tier to evaluate. The live "
                            "session swaps deep_think_llm per cycle, so this "
                            "picks the same model the desk would use "
                            "(default: quiet)"
                        ))
    parser.add_argument("--judge", action="store_true",
                        help="Also run LLM-judged cases (extra cost, softer signal)")
    parser.add_argument("--judge-model", default=None,
                        help="Model for the LLM judge (defaults to --model)")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Parallel samples per case (default 4)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Compare results against a previous saved run")
    parser.add_argument("--save", type=Path, default=None,
                        help="Write results JSON here (default: evals/results/<ts>.json)")
    parser.add_argument("--no-save", action="store_true", help="Do not write results")
    parser.add_argument("--list", action="store_true", help="List cases and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would run, make no API calls")
    parser.add_argument("--show-output", action="store_true",
                        help="Print each failing sample's full output")
    parser.add_argument("--fail-under", type=float, default=None,
                        help="Exit non-zero if the pass fraction is below this")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def _select(args):
    selected = case_module.all_cases()
    if args.judge:
        selected += case_module.judge_cases()
    if args.case:
        wanted = set(args.case)
        selected = [c for c in selected if c.id in wanted]
    if args.agent:
        wanted = set(args.agent)
        selected = [c for c in selected if c.agent in wanted]
    if args.tag:
        wanted = set(args.tag)
        selected = [c for c in selected if wanted & set(c.tags)]
    return selected


def main(argv=None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    selected = _select(args)
    if not selected:
        print("No cases matched the given filters.", file=sys.stderr)
        return 2

    if args.list:
        for case in selected:
            tags = ",".join(case.tags) or "-"
            print(f"{case.id:<42} {case.agent:<16} [{tags}]")
            print(f"    {case.description}")
        return 0

    calls = len(selected) * args.samples
    print(
        f"{len(selected)} cases x {args.samples} samples = ~{calls} model calls"
    )
    if args.dry_run:
        for case in selected:
            print(f"  {case.id:<42} {case.agent}")
        print("\nDry run — no API calls made.")
        return 0

    from tradingagents.default_config import DEFAULT_CONFIG
    from hedge_fund.config import (
        ACTIVE_THINK_LLM,
        QUIET_THINK_LLM,
        TRADINGAGENTS_CONFIG_OVERRIDES,
    )

    config = DEFAULT_CONFIG.copy()
    config.update(TRADINGAGENTS_CONFIG_OVERRIDES)

    # Default to what the desk actually runs. HedgeFundSession._apply_model_tier
    # overwrites deep_think_llm every cycle with one of the tier models, so
    # DEFAULT_CONFIG's value is never the model these agents see in production —
    # evaluating it would measure something the fund does not use.
    if args.model:
        model = args.model
    elif args.tier == "active":
        model = ACTIVE_THINK_LLM
    else:
        model = QUIET_THINK_LLM
    config["deep_think_llm"] = model
    config["quick_think_llm"] = QUIET_THINK_LLM
    print(f"provider={config.get('llm_provider')} model={model} (tier={args.tier})\n")

    def _progress(result):
        mark = "ok  " if result.passed else "FAIL"
        print(f"  [{mark}] {result.case.id:<42} {result.pass_rate:.0%}")

    results = run_cases(
        selected,
        config=config,
        samples=args.samples,
        model=args.model,
        judge_model=args.judge_model,
        concurrency=args.concurrency,
        on_case_done=_progress,
    )

    print(report_module.render_table(results))
    print(report_module.render_failures(results))
    print(report_module.render_summary(results))

    if args.show_output:
        for r in results:
            if r.passed:
                continue
            for sample in r.samples:
                if not sample.passed and sample.output:
                    print(f"\n--- {r.case.id} sample {sample.sample} ---")
                    print(sample.output)

    if args.baseline:
        print(report_module.compare(results, args.baseline))

    if not args.no_save:
        path = args.save or (
            DEFAULT_RESULTS_DIR
            / f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.json"
        )
        report_module.save(
            results,
            path,
            meta={
                "provider": config.get("llm_provider"),
                "model": model,
                "samples": args.samples,
                "run_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(f"\nSaved: {path}")

    passed = sum(1 for r in results if r.passed)
    fraction = passed / len(results)
    if args.fail_under is not None and fraction < args.fail_under:
        print(
            f"\nPass fraction {fraction:.0%} below --fail-under {args.fail_under:.0%}",
            file=sys.stderr,
        )
        return 1
    critical_failures = [
        r for r in results if "critical" in r.case.tags and not r.passed
    ]
    return 1 if critical_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
