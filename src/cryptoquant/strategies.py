"""Quantitative trading strategies emitting typed BUY/SELL/HOLD signals."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np

from cryptoquant.indicators import bollinger_bands, ema, macd, rsi
from cryptoquant.market import MarketSeries, OHLCVBar


class SignalType(StrEnum):
    """Typed trading signal emitted on each market bar."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True, slots=True)
class TradeSignal:
    """Signal annotation for a specific bar index."""

    index: int
    signal: SignalType
    price: float
    reason: str = ""
    confidence: float = 1.0


MarketInput = MarketSeries | Sequence[OHLCVBar] | Sequence[float] | np.ndarray


def _extract_closes(data: MarketInput) -> np.ndarray:
    if isinstance(data, MarketSeries):
        return data.closes
    if isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Price array must be a non-empty 1D sequence.")
        return arr
    seq = list(data)
    if not seq:
        raise ValueError("Market input cannot be empty.")
    if isinstance(seq[0], OHLCVBar):
        return np.array([bar.close for bar in seq], dtype=np.float64)  # type: ignore[union-attr]
    return np.asarray(seq, dtype=np.float64)


class Strategy(ABC):
    """Abstract base class for deterministic signal-generating strategies."""

    name: str = "Strategy"

    @abstractmethod
    def generate_trade_signals(self, data: MarketInput) -> list[TradeSignal]:
        """Generate one TradeSignal per bar in the input series."""

    def generate_signals(self, data: MarketInput) -> list[SignalType]:
        """Return only the SignalType sequence aligned with input bars."""
        return [item.signal for item in self.generate_trade_signals(data)]


class EMACrossoverStrategy(Strategy):
    """Trend-following fast/slow EMA crossover strategy."""

    def __init__(self, fast_period: int = 12, slow_period: int = 26) -> None:
        if fast_period < 1 or slow_period < 2 or fast_period >= slow_period:
            raise ValueError("Require 1 <= fast_period < slow_period.")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.name = f"EMA({fast_period}/{slow_period})"

    def generate_trade_signals(self, data: MarketInput) -> list[TradeSignal]:
        closes = _extract_closes(data)
        fast = ema(closes, self.fast_period)
        slow = ema(closes, self.slow_period)

        signals: list[TradeSignal] = []
        for idx in range(closes.size):
            price = float(closes[idx])
            if idx == 0 or not (
                np.isfinite(fast[idx - 1])
                and np.isfinite(slow[idx - 1])
                and np.isfinite(fast[idx])
                and np.isfinite(slow[idx])
            ):
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
                continue

            if fast[idx - 1] <= slow[idx - 1] and fast[idx] > slow[idx]:
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.BUY,
                        price=price,
                        reason="ema_bullish_cross",
                    )
                )
            elif fast[idx - 1] >= slow[idx - 1] and fast[idx] < slow[idx]:
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.SELL,
                        price=price,
                        reason="ema_bearish_cross",
                    )
                )
            else:
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
        return signals


class RSIMeanReversionStrategy(Strategy):
    """Mean-reversion strategy entering oversold and exiting overbought RSI extremes."""

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
    ) -> None:
        if period < 1:
            raise ValueError("period must be positive.")
        if not (0.0 < oversold < overbought < 100.0):
            raise ValueError("Require 0 < oversold < overbought < 100.")
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
        self.name = f"RSI({period}, {oversold:.0f}/{overbought:.0f})"

    def generate_trade_signals(self, data: MarketInput) -> list[TradeSignal]:
        closes = _extract_closes(data)
        values = rsi(closes, self.period)

        signals: list[TradeSignal] = []
        for idx in range(closes.size):
            price = float(closes[idx])
            val = float(values[idx])
            if not np.isfinite(val):
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
            elif val <= self.oversold:
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.BUY,
                        price=price,
                        reason=f"rsi_oversold({val:.1f})",
                    )
                )
            elif val >= self.overbought:
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.SELL,
                        price=price,
                        reason=f"rsi_overbought({val:.1f})",
                    )
                )
            else:
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
        return signals


class BollingerBreakoutStrategy(Strategy):
    """Bollinger Bands volatility breakout (or optional mean-reversion) strategy."""

    def __init__(
        self,
        window: int = 20,
        num_std: float = 2.0,
        mode: Literal["breakout", "reversion"] = "breakout",
    ) -> None:
        if window < 2:
            raise ValueError("window must be at least 2.")
        if num_std <= 0:
            raise ValueError("num_std must be positive.")
        if mode not in {"breakout", "reversion"}:
            raise ValueError("mode must be 'breakout' or 'reversion'.")
        self.window = window
        self.num_std = num_std
        self.mode = mode
        self.name = f"Bollinger({window}, {num_std:.1f}std, {mode})"

    def generate_trade_signals(self, data: MarketInput) -> list[TradeSignal]:
        closes = _extract_closes(data)
        bands = bollinger_bands(closes, window=self.window, num_std=self.num_std)

        signals: list[TradeSignal] = []
        for idx in range(closes.size):
            price = float(closes[idx])
            upper = float(bands.upper[idx])
            lower = float(bands.lower[idx])
            if not (np.isfinite(upper) and np.isfinite(lower)):
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
                continue

            above_upper = price > upper
            below_lower = price < lower
            if self.mode == "breakout":
                if above_upper:
                    sig = SignalType.BUY
                    reason = "upper_band_breakout"
                elif below_lower:
                    sig = SignalType.SELL
                    reason = "lower_band_breakdown"
                else:
                    sig = SignalType.HOLD
                    reason = ""
            else:
                if below_lower:
                    sig = SignalType.BUY
                    reason = "lower_band_reversion"
                elif above_upper:
                    sig = SignalType.SELL
                    reason = "upper_band_reversion"
                else:
                    sig = SignalType.HOLD
                    reason = ""

            signals.append(TradeSignal(index=idx, signal=sig, price=price, reason=reason))
        return signals


class MACDMomentumStrategy(Strategy):
    """Momentum strategy trading MACD line vs signal line crossovers."""

    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
    ) -> None:
        if fast_period < 1 or slow_period < 2 or fast_period >= slow_period:
            raise ValueError("Require 1 <= fast_period < slow_period.")
        if signal_period < 1:
            raise ValueError("signal_period must be positive.")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.name = f"MACD({fast_period},{slow_period},{signal_period})"

    def generate_trade_signals(self, data: MarketInput) -> list[TradeSignal]:
        closes = _extract_closes(data)
        res = macd(closes, fast=self.fast_period, slow=self.slow_period, signal=self.signal_period)
        hist = res.histogram

        signals: list[TradeSignal] = []
        for idx in range(closes.size):
            price = float(closes[idx])
            if idx == 0 or not (np.isfinite(hist[idx - 1]) and np.isfinite(hist[idx])):
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
                continue

            if hist[idx - 1] <= 0.0 and hist[idx] > 0.0:
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.BUY,
                        price=price,
                        reason="macd_bullish_cross",
                    )
                )
            elif hist[idx - 1] >= 0.0 and hist[idx] < 0.0:
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.SELL,
                        price=price,
                        reason="macd_bearish_cross",
                    )
                )
            else:
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=price))
        return signals


class GeometricGridStrategy(Strategy):
    """Geometric grid strategy buying downward level crossings and selling upward ones."""

    def __init__(
        self,
        lower_price: float | None = None,
        upper_price: float | None = None,
        num_grids: int = 8,
        band_pct: float = 0.15,
    ) -> None:
        if num_grids < 2:
            raise ValueError("num_grids must be at least 2.")
        if (lower_price is None) != (upper_price is None):
            raise ValueError("Specify both lower_price and upper_price, or neither.")
        if (
            lower_price is not None
            and upper_price is not None
            and (lower_price <= 0 or lower_price >= upper_price)
        ):
            raise ValueError("Require 0 < lower_price < upper_price.")
        if not (0.0 < band_pct < 0.95):
            raise ValueError("band_pct must be strictly in (0, 0.95).")
        self.lower_price = lower_price
        self.upper_price = upper_price
        self.num_grids = num_grids
        self.band_pct = band_pct
        self.name = f"GeometricGrid({num_grids})"

    def grid_levels(self, anchor_price: float) -> np.ndarray:
        """Compute geometrically spaced grid price levels."""
        if self.lower_price is not None and self.upper_price is not None:
            low, high = self.lower_price, self.upper_price
        else:
            if anchor_price <= 0:
                raise ValueError("anchor_price must be positive.")
            low = anchor_price * (1.0 - self.band_pct)
            high = anchor_price * (1.0 + self.band_pct)
        ratio = (high / low) ** (1.0 / self.num_grids)
        return np.array([low * (ratio**k) for k in range(self.num_grids + 1)], dtype=np.float64)

    def generate_trade_signals(self, data: MarketInput) -> list[TradeSignal]:
        closes = _extract_closes(data)
        levels = self.grid_levels(float(closes[0]))

        signals: list[TradeSignal] = [
            TradeSignal(index=0, signal=SignalType.HOLD, price=float(closes[0]))
        ]
        for idx in range(1, closes.size):
            prev_p = float(closes[idx - 1])
            curr_p = float(closes[idx])
            if curr_p < prev_p and np.any((levels < prev_p) & (levels >= curr_p)):
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.BUY,
                        price=curr_p,
                        reason="grid_down_cross",
                    )
                )
            elif curr_p > prev_p and np.any((levels > prev_p) & (levels <= curr_p)):
                signals.append(
                    TradeSignal(
                        index=idx,
                        signal=SignalType.SELL,
                        price=curr_p,
                        reason="grid_up_cross",
                    )
                )
            else:
                signals.append(TradeSignal(index=idx, signal=SignalType.HOLD, price=curr_p))
        return signals
