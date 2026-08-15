"""Behavioural eval suite for the trading agents.

The 581 unit tests run against mock LLMs, so they verify wiring: that a node
writes the key the next node reads, that a prompt contains the text it should.
They cannot tell you whether the model, handed a real prompt, actually behaves
the way the prompt intends.

That gap matters because the expensive failures here are invisible. A pipeline
that quietly picks stops inside one ATR, a red team that condemns every trade,
a PM that exits a position on discomfort rather than on evidence — all three
look perfectly healthy in the logs and pass every existing test, and all three
cost money on every cycle.

This suite runs the real agents against frozen scenarios whose correct handling
can be stated in advance, samples each one several times because models are
stochastic, and reports a pass rate that can be compared across runs.

    python -m evals.main --list
    python -m evals.main --tag critical --samples 5
    python -m evals.main --baseline evals/results/baseline.json

It complements rather than replaces ``backtest/``: this measures judgement on
fixed inputs, the backtest measures P&L over real history.
"""
