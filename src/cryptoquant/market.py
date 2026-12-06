"""Typed market data structures, asset precision, CSV loading, and synthetic OHLCV."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

DEFAULT_DECIMALS: dict[str, int] = {
    "USD": 2,
    "USDT": 2,
    "USDC": 2,
    "BTC": 8,
    "ETH": 6,
    "SOL": 6,
}


@dataclass(frozen=True, slots=True)
class AssetAmount:
    """Decimal-precision currency quantity modernized from upstream Currency types."""

    symbol: str
    amount: Decimal
    decimals: int | None = None

    def __post_init__(self) -> None:
        normalized_symbol = self.symbol.strip().upper()
        precision = (
            self.decimals
            if self.decimals is not None
            else DEFAULT_DECIMALS.get(normalized_symbol, 8)
        )
        quant = Decimal(10) ** -precision
        rounded = Decimal(self.amount).quantize(quant, rounding=ROUND_HALF_UP)
        object.__setattr__(self, "symbol", normalized_symbol)
        object.__setattr__(self, "decimals", precision)
        object.__setattr__(self, "amount", rounded)

    def __str__(self) -> str:
        return f"{self.amount} {self.symbol}"


@dataclass(frozen=True, slots=True)
class OHLCVBar:
    """Single OHLCV candlestick bar."""

    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def __post_init__(self) -> None:
        if self.open <= 0 or self.high <= 0 or self.low <= 0 or self.close <= 0:
            raise ValueError("OHLC prices must be strictly positive.")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError("OHLC bar violates high >= max(open, close) >= min >= low.")
        if self.volume < 0:
            raise ValueError("Volume cannot be negative.")


@dataclass(frozen=True, slots=True)
class MarketSeries:
    """Immutable OHLCV time series with vectorized NumPy accessors."""

    symbol: str
    bars: tuple[OHLCVBar, ...]

    def __post_init__(self) -> None:
        if not self.bars:
            raise ValueError("MarketSeries requires at least one OHLCV bar.")

    def __len__(self) -> int:
        return len(self.bars)

    @property
    def timestamps(self) -> np.ndarray:
        return np.array([bar.timestamp for bar in self.bars], dtype=np.int64)

    @property
    def opens(self) -> np.ndarray:
        return np.array([bar.open for bar in self.bars], dtype=np.float64)

    @property
    def highs(self) -> np.ndarray:
        return np.array([bar.high for bar in self.bars], dtype=np.float64)

    @property
    def lows(self) -> np.ndarray:
        return np.array([bar.low for bar in self.bars], dtype=np.float64)

    @property
    def closes(self) -> np.ndarray:
        return np.array([bar.close for bar in self.bars], dtype=np.float64)

    @property
    def volumes(self) -> np.ndarray:
        return np.array([bar.volume for bar in self.bars], dtype=np.float64)

    @classmethod
    def from_closes(
        cls,
        closes: Sequence[float] | np.ndarray,
        *,
        symbol: str = "BTC/USD",
        start_ts: int = 1_700_000_000,
        step_seconds: int = 86_400,
    ) -> MarketSeries:
        """Construct a MarketSeries directly from a sequence of close prices."""
        arr = np.asarray(closes, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("closes must be a non-empty 1D sequence.")
        bars = tuple(
            OHLCVBar(
                timestamp=start_ts + idx * step_seconds,
                open=float(price),
                high=float(price),
                low=float(price),
                close=float(price),
                volume=100.0,
            )
            for idx, price in enumerate(arr)
        )
        return cls(symbol=symbol, bars=bars)

    @classmethod
    def from_csv(cls, path: str | Path, *, symbol: str | None = None) -> MarketSeries:
        """Load OHLCV bars from a CSV file (close-only or full OHLCV headers)."""
        csv_path = Path(path)
        bars: list[OHLCVBar] = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file {csv_path} is missing a header row.")
            fields = {name.strip().lower(): name for name in reader.fieldnames}
            if "close" not in fields:
                raise ValueError("CSV must contain at least a 'close' column.")

            for idx, row in enumerate(reader):
                close_val = float(row[fields["close"]])
                open_val = float(row[fields["open"]]) if "open" in fields else close_val
                high_val = (
                    float(row[fields["high"]])
                    if "high" in fields
                    else max(open_val, close_val)
                )
                low_val = (
                    float(row[fields["low"]])
                    if "low" in fields
                    else min(open_val, close_val)
                )
                ts_val = (
                    int(float(row[fields["timestamp"]]))
                    if "timestamp" in fields
                    else 1_700_000_000 + idx * 86_400
                )
                vol_val = float(row[fields["volume"]]) if "volume" in fields else 0.0
                bars.append(
                    OHLCVBar(
                        timestamp=ts_val,
                        open=open_val,
                        high=high_val,
                        low=low_val,
                        close=close_val,
                        volume=vol_val,
                    )
                )

        resolved_symbol = symbol or csv_path.stem.upper()
        return cls(symbol=resolved_symbol, bars=tuple(bars))


def generate_synthetic_ohlcv(
    bars: int = 240,
    *,
    start_price: float = 40_000.0,
    regime: str = "mixed",
    seed: int = 42,
    symbol: str = "BTC/USD",
    start_ts: int = 1_700_000_000,
    step_seconds: int = 86_400,
) -> MarketSeries:
    """Generate deterministic offline OHLCV data for backtesting and demos."""
    if bars < 2:
        raise ValueError("bars must be at least 2.")
    if start_price <= 0:
        raise ValueError("start_price must be positive.")

    rng = np.random.default_rng(seed)
    prev_close = float(start_price)
    ohlcv_bars: list[OHLCVBar] = []

    for idx in range(bars):
        if regime == "trending":
            drift = 0.0025
            vol = 0.015
        elif regime == "mean_reverting":
            reversion = 0.08 * (start_price - prev_close) / start_price
            drift = reversion + 0.012 * np.sin(idx / 5.0)
            vol = 0.014
        elif regime == "volatile":
            drift = 0.001 * np.sin(idx / 4.0)
            vol = 0.035
        elif regime == "mixed":
            phase = idx / max(bars, 1)
            cycle = 0.008 * np.sin(idx / 8.0)
            if phase < 0.30:
                drift = 0.003 + cycle
            elif phase < 0.55:
                drift = -0.0025 + cycle
            elif phase < 0.75:
                drift = 0.0005 + 0.01 * np.sin(idx / 4.0)
            else:
                drift = 0.004 + cycle
            vol = 0.018
        else:
            raise ValueError(
                f"Unknown regime {regime!r}; choose 'mixed', 'trending', "
                "'mean_reverting', or 'volatile'."
            )

        ret = drift + float(rng.normal(0.0, vol))
        open_p = prev_close * float(1.0 + rng.normal(0.0, 0.002))
        close_p = max(1e-4, prev_close * float(np.exp(ret)))
        wick_up = abs(float(rng.normal(0.0, vol * 0.6)))
        wick_down = abs(float(rng.normal(0.0, vol * 0.6)))
        high_p = max(open_p, close_p) * (1.0 + wick_up)
        low_p = max(1e-4, min(open_p, close_p) * (1.0 - wick_down))
        volume = float(1_000.0 * (1.0 + abs(ret) * 40.0 + rng.uniform(0.0, 0.5)))

        ohlcv_bars.append(
            OHLCVBar(
                timestamp=start_ts + idx * step_seconds,
                open=round(open_p, 6),
                high=round(high_p, 6),
                low=round(low_p, 6),
                close=round(close_p, 6),
                volume=round(volume, 4),
            )
        )
        prev_close = close_p

    return MarketSeries(symbol=symbol, bars=tuple(ohlcv_bars))
