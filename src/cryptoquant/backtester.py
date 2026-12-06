"""Event-driven backtesting and paper-execution simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from cryptoquant.config import LiveTradingGuardrailError
from cryptoquant.market import MarketSeries, OHLCVBar
from cryptoquant.metrics import PerformanceMetrics, compute_metrics
from cryptoquant.strategies import MarketInput, SignalType, Strategy


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Configuration for paper execution simulation, risk stops, and sizing."""

    initial_capital: float = 10_000.0
    maker_fee_bps: float = 10.0
    taker_fee_bps: float = 10.0
    slippage_bps: float = 5.0
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    sizing_method: Literal["fixed_fraction", "kelly_fraction"] = "fixed_fraction"
    fixed_fraction: float = 0.95
    kelly_win_rate: float = 0.55
    kelly_payoff_ratio: float = 1.5
    kelly_scale: float = 0.5
    min_position_fraction: float = 0.0
    max_position_fraction: float = 1.0
    execution_role: Literal["taker", "maker"] = "taker"
    paper_mode: bool = True
    dry_run: bool = True

    def __post_init__(self) -> None:
        if not self.paper_mode or not self.dry_run:
            raise LiveTradingGuardrailError(
                "Backtester enforces paper_mode=True and dry_run=True; live routing is disabled."
            )
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if self.maker_fee_bps < 0 or self.taker_fee_bps < 0 or self.slippage_bps < 0:
            raise ValueError("Fees and slippage must be non-negative.")
        if self.stop_loss_pct is not None and not (0.0 < self.stop_loss_pct < 1.0):
            raise ValueError("stop_loss_pct must be strictly in (0, 1).")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be positive.")
        if self.trailing_stop_pct is not None and not (0.0 < self.trailing_stop_pct < 1.0):
            raise ValueError("trailing_stop_pct must be strictly in (0, 1).")
        if not (0.0 <= self.min_position_fraction <= self.max_position_fraction <= 1.0):
            raise ValueError(
                "Require 0.0 <= min_position_fraction <= max_position_fraction <= 1.0."
            )
        if not (0.0 < self.fixed_fraction <= 1.0):
            raise ValueError("fixed_fraction must be in (0, 1].")
        if self.sizing_method not in {"fixed_fraction", "kelly_fraction"}:
            raise ValueError("sizing_method must be 'fixed_fraction' or 'kelly_fraction'.")
        if self.execution_role not in {"taker", "maker"}:
            raise ValueError("execution_role must be 'taker' or 'maker'.")


def compute_kelly_fraction(
    win_rate: float,
    payoff_ratio: float,
    *,
    scale: float = 0.5,
    min_fraction: float = 0.0,
    max_fraction: float = 1.0,
) -> float:
    """Compute bounded fractional Kelly position sizing in [min_fraction, max_fraction]."""
    if not (0.0 <= win_rate <= 1.0):
        raise ValueError("win_rate must be in [0.0, 1.0].")
    if payoff_ratio <= 0.0:
        raise ValueError("payoff_ratio must be strictly positive.")
    if scale < 0.0:
        raise ValueError("scale must be non-negative.")
    if not (0.0 <= min_fraction <= max_fraction <= 1.0):
        raise ValueError("Require 0.0 <= min_fraction <= max_fraction <= 1.0.")

    raw_kelly = win_rate - ((1.0 - win_rate) / payoff_ratio)
    scaled = max(0.0, raw_kelly * scale)
    return min(max_fraction, max(min_fraction, scaled))


@dataclass(frozen=True, slots=True)
class PaperOrderEvent:
    """Simulated paper-trading order fill event."""

    bar_index: int
    timestamp: int
    side: Literal["BUY", "SELL"]
    quantity: float
    price: float
    fee: float
    reason: str
    paper_mode: bool = True


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Completed round-trip long trade record."""

    entry_index: int
    exit_index: int
    entry_timestamp: int
    exit_timestamp: int
    entry_price: float
    exit_price: float
    quantity: float
    gross_pnl: float
    fees_paid: float
    net_pnl: float
    return_pct: float
    exit_reason: str


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Complete backtest execution output including equity curve, trades, and metrics."""

    strategy_name: str
    symbol: str
    config: BacktestConfig
    equity_curve: np.ndarray
    timestamps: np.ndarray
    trades: tuple[TradeRecord, ...]
    orders: tuple[PaperOrderEvent, ...]
    final_equity: float
    open_position_qty: float
    metrics: PerformanceMetrics


def _normalize_market_series(data: MarketInput, symbol: str = "ASSET/USD") -> MarketSeries:
    if isinstance(data, MarketSeries):
        return data
    if isinstance(data, np.ndarray):
        return MarketSeries.from_closes(data, symbol=symbol)
    seq = list(data)
    if not seq:
        raise ValueError("Cannot backtest an empty market series.")
    if isinstance(seq[0], OHLCVBar):
        return MarketSeries(symbol=symbol, bars=tuple(seq))  # type: ignore[arg-type]
    return MarketSeries.from_closes(seq, symbol=symbol)  # type: ignore[arg-type]


class Backtester:
    """Event-driven bar-by-bar backtester and paper-execution simulator."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def _fee_and_slippage_rates(self) -> tuple[float, float]:
        cfg = self.config
        if cfg.execution_role == "maker":
            return cfg.maker_fee_bps / 10_000.0, 0.0
        return cfg.taker_fee_bps / 10_000.0, cfg.slippage_bps / 10_000.0

    def _position_fraction(self) -> float:
        cfg = self.config
        if cfg.sizing_method == "fixed_fraction":
            return min(
                cfg.max_position_fraction,
                max(cfg.min_position_fraction, cfg.fixed_fraction),
            )
        return compute_kelly_fraction(
            cfg.kelly_win_rate,
            cfg.kelly_payoff_ratio,
            scale=cfg.kelly_scale,
            min_fraction=cfg.min_position_fraction,
            max_fraction=cfg.max_position_fraction,
        )

    def run(
        self,
        data: MarketInput,
        strategy: Strategy,
        *,
        symbol: str = "BTC/USD",
        periods_per_year: float = 365.0,
    ) -> BacktestResult:
        """Simulate strategy signals bar-by-bar in strict paper-execution mode."""
        series = _normalize_market_series(data, symbol=symbol)
        signals = strategy.generate_signals(series)
        if len(signals) != len(series):
            raise ValueError("Strategy signal count must match market bar count.")

        cfg = self.config
        fee_rate, slip_rate = self._fee_and_slippage_rates()

        cash = float(cfg.initial_capital)
        qty = 0.0
        entry_idx = -1
        entry_ts = 0
        entry_exec_price = 0.0
        entry_cost_total = 0.0
        entry_fee = 0.0
        peak_price = 0.0

        equity_curve = np.empty(len(series), dtype=np.float64)
        trades: list[TradeRecord] = []
        orders: list[PaperOrderEvent] = []

        for idx, (bar, signal) in enumerate(zip(series.bars, signals, strict=True)):
            if qty > 0.0:
                exit_ref: float | None = None
                exit_reason = ""

                stop_trigger = (
                    entry_exec_price * (1.0 - cfg.stop_loss_pct)
                    if cfg.stop_loss_pct is not None
                    else None
                )
                trail_trigger = (
                    peak_price * (1.0 - cfg.trailing_stop_pct)
                    if cfg.trailing_stop_pct is not None
                    else None
                )
                tp_trigger = (
                    entry_exec_price * (1.0 + cfg.take_profit_pct)
                    if cfg.take_profit_pct is not None
                    else None
                )

                active_stops: list[tuple[float, str]] = []
                if stop_trigger is not None and bar.low <= stop_trigger:
                    active_stops.append((stop_trigger, "stop_loss"))
                if trail_trigger is not None and bar.low <= trail_trigger:
                    active_stops.append((trail_trigger, "trailing_stop"))

                if active_stops:
                    trigger_price, exit_reason = max(active_stops, key=lambda item: item[0])
                    exit_ref = bar.open if bar.open <= trigger_price else trigger_price
                elif tp_trigger is not None and bar.high >= tp_trigger:
                    exit_ref = bar.open if bar.open >= tp_trigger else tp_trigger
                    exit_reason = "take_profit"
                else:
                    peak_price = max(peak_price, bar.high)
                    if signal is SignalType.SELL:
                        exit_ref = bar.close
                        exit_reason = "signal"

                if exit_ref is not None:
                    exec_sell = exit_ref * (1.0 - slip_rate)
                    gross_proceeds = qty * exec_sell
                    exit_fee = gross_proceeds * fee_rate
                    net_proceeds = gross_proceeds - exit_fee
                    cash += net_proceeds

                    gross_pnl = (exec_sell - entry_exec_price) * qty
                    total_fees = entry_fee + exit_fee
                    net_pnl = net_proceeds - entry_cost_total
                    ret_pct = net_pnl / entry_cost_total if entry_cost_total > 0 else 0.0

                    orders.append(
                        PaperOrderEvent(
                            bar_index=idx,
                            timestamp=bar.timestamp,
                            side="SELL",
                            quantity=qty,
                            price=exec_sell,
                            fee=exit_fee,
                            reason=exit_reason,
                        )
                    )
                    trades.append(
                        TradeRecord(
                            entry_index=entry_idx,
                            exit_index=idx,
                            entry_timestamp=entry_ts,
                            exit_timestamp=bar.timestamp,
                            entry_price=entry_exec_price,
                            exit_price=exec_sell,
                            quantity=qty,
                            gross_pnl=gross_pnl,
                            fees_paid=total_fees,
                            net_pnl=net_pnl,
                            return_pct=ret_pct,
                            exit_reason=exit_reason,
                        )
                    )
                    qty = 0.0
                    entry_idx = -1
                    entry_exec_price = 0.0
                    entry_cost_total = 0.0
                    entry_fee = 0.0
                    peak_price = 0.0

            elif signal is SignalType.BUY:
                alloc_fraction = self._position_fraction()
                budget = min(cash, cash * alloc_fraction)
                if budget > 0.0:
                    exec_buy = bar.close * (1.0 + slip_rate)
                    qty = budget / (exec_buy * (1.0 + fee_rate))
                    buy_notional = qty * exec_buy
                    entry_fee = buy_notional * fee_rate
                    entry_cost_total = buy_notional + entry_fee
                    cash = max(0.0, cash - entry_cost_total)
                    entry_idx = idx
                    entry_ts = bar.timestamp
                    entry_exec_price = exec_buy
                    peak_price = bar.close

                    orders.append(
                        PaperOrderEvent(
                            bar_index=idx,
                            timestamp=bar.timestamp,
                            side="BUY",
                            quantity=qty,
                            price=exec_buy,
                            fee=entry_fee,
                            reason="signal",
                        )
                    )

            equity_curve[idx] = cash + qty * bar.close

        final_eq = float(equity_curve[-1])
        metrics = compute_metrics(
            equity_curve,
            trades,
            periods_per_year=periods_per_year,
        )
        return BacktestResult(
            strategy_name=strategy.name,
            symbol=series.symbol,
            config=cfg,
            equity_curve=equity_curve,
            timestamps=series.timestamps,
            trades=tuple(trades),
            orders=tuple(orders),
            final_equity=final_eq,
            open_position_qty=qty,
            metrics=metrics,
        )
