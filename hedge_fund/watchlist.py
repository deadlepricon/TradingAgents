"""JSON-backed watchlist of tickers for the hedge fund manager."""

import json
import logging
from pathlib import Path
from typing import List

from hedge_fund.config import DEFAULT_WATCHLIST, WATCHLIST_PATH

logger = logging.getLogger(__name__)


class Watchlist:
    """Persistent list of tickers to analyze on every cycle.

    Persists to ``watchlist.json`` under ``HF_HOME``. On first run the default
    watchlist from ``config.py`` is written to disk.
    """

    def __init__(self, path: Path = WATCHLIST_PATH) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._tickers: List[str] = []
        self.load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load watchlist from JSON, or seed from defaults if missing."""
        if not self._path.exists():
            self._tickers = list(DEFAULT_WATCHLIST)
            self.save()
            logger.info("Watchlist initialised with defaults: %s", self._tickers)
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._tickers = data.get("tickers", list(DEFAULT_WATCHLIST))
        except Exception as exc:
            logger.error("Failed to load watchlist: %s — using defaults", exc)
            self._tickers = list(DEFAULT_WATCHLIST)

    def save(self) -> None:
        """Atomically save watchlist to JSON via tmp-file + replace."""
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"tickers": self._tickers}, indent=2), encoding="utf-8"
        )
        tmp.replace(self._path)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, ticker: str) -> bool:
        """Add *ticker* to the watchlist. Returns False if already present."""
        ticker = ticker.upper()
        if ticker in self._tickers:
            logger.info("%s is already in the watchlist", ticker)
            return False
        self._tickers.append(ticker)
        self.save()
        logger.info("Added %s to watchlist", ticker)
        return True

    def remove(self, ticker: str) -> bool:
        """Remove *ticker* from the watchlist. Returns False if not found."""
        ticker = ticker.upper()
        if ticker not in self._tickers:
            logger.info("%s is not in the watchlist", ticker)
            return False
        self._tickers.remove(ticker)
        self.save()
        logger.info("Removed %s from watchlist", ticker)
        return True

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def list(self) -> List[str]:
        """Return a copy of the current ticker list."""
        return list(self._tickers)

    def __len__(self) -> int:
        return len(self._tickers)

    def __repr__(self) -> str:
        return f"Watchlist({self._tickers})"
