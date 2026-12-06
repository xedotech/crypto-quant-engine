"""Portfolio performance analytics and Markdown/JSON tearsheet exporters."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np


class TradeLike(Protocol):
    """Minimal trade interface consumed by metrics computation."""

    @property
    def net_pnl(self) -> float: ...

    @property
    def fees_paid(self) -> float: ...


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Comprehensive equity curve and trade-level risk/return metrics."""

    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration: int
    num_trades: int
    win_rate: float
    profit_factor: float
    expectancy: float
    avg_win: float
    avg_loss: float
    total_fees: float
    initial_equity: float
    final_equity: float

    def to_dict(self, *, json_safe: bool = False) -> dict[str, Any]:
        """Convert metrics to a dictionary, optionally sanitizing +/-inf for strict JSON."""

        def _clean(val: float) -> float | None:
            if json_safe and not math.isfinite(val):
                return None
            return val

        return {
            "initial_equity": self.initial_equity,
            "final_equity": self.final_equity,
            "total_return": _clean(self.total_return),
            "cagr": _clean(self.cagr),
            "sharpe_ratio": _clean(self.sharpe_ratio),
            "sortino_ratio": _clean(self.sortino_ratio),
            "calmar_ratio": _clean(self.calmar_ratio),
            "max_drawdown": _clean(self.max_drawdown),
            "max_drawdown_duration": self.max_drawdown_duration,
            "num_trades": self.num_trades,
            "win_rate": _clean(self.win_rate),
            "profit_factor": _clean(self.profit_factor),
            "expectancy": _clean(self.expectancy),
            "avg_win": _clean(self.avg_win),
            "avg_loss": _clean(self.avg_loss),
            "total_fees": _clean(self.total_fees),
        }


def _max_drawdown_stats(equity: np.ndarray) -> tuple[float, int]:
    running_max = np.maximum.accumulate(equity)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = np.where(running_max > 0.0, (running_max - equity) / running_max, 0.0)
    max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0

    max_duration = 0
    current_duration = 0
    for eq, peak in zip(equity, running_max, strict=True):
        if eq < peak - 1e-12:
            current_duration += 1
            if current_duration > max_duration:
                max_duration = current_duration
        else:
            current_duration = 0

    return max_dd, max_duration


def compute_metrics(
    equity_curve: Sequence[float] | np.ndarray,
    trades: Sequence[TradeLike] = (),
    *,
    periods_per_year: float = 365.0,
    risk_free_rate: float = 0.0,
) -> PerformanceMetrics:
    """Compute risk-adjusted returns, drawdown statistics, and trade metrics."""
    equity = np.asarray(equity_curve, dtype=np.float64)
    if equity.ndim != 1 or equity.size < 2:
        raise ValueError("equity_curve must be a 1D sequence with at least 2 points.")
    if not np.all(np.isfinite(equity)) or equity[0] <= 0.0:
        raise ValueError("equity_curve must contain finite values with positive initial equity.")
    if periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be positive.")

    initial_eq = float(equity[0])
    final_eq = float(equity[-1])
    total_return = (final_eq / initial_eq) - 1.0

    n_periods = equity.size - 1
    if final_eq <= 0.0:
        cagr = -1.0
    else:
        cagr = (final_eq / initial_eq) ** (periods_per_year / n_periods) - 1.0

    prev = equity[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.where(prev > 0.0, np.diff(equity) / prev, 0.0)

    rf_per_period = risk_free_rate / periods_per_year
    excess = returns - rf_per_period
    mean_excess = float(np.mean(excess))

    std_dev = float(np.std(excess, ddof=1)) if excess.size > 1 else 0.0
    sharpe = (mean_excess / std_dev) * math.sqrt(periods_per_year) if std_dev > 1e-15 else 0.0

    downside_diff = np.minimum(0.0, excess)
    downside_dev = float(np.sqrt(np.mean(downside_diff**2)))
    if downside_dev > 1e-15:
        sortino = (mean_excess / downside_dev) * math.sqrt(periods_per_year)
    elif mean_excess > 1e-15:
        sortino = math.inf
    else:
        sortino = 0.0

    max_dd, max_dd_dur = _max_drawdown_stats(equity)
    calmar = (cagr / max_dd) if max_dd > 1e-15 else 0.0

    pnls = [float(t.net_pnl) for t in trades]
    fees = sum(float(t.fees_paid) for t in trades)
    num_trades = len(pnls)
    wins = [p for p in pnls if p > 0.0]
    losses = [p for p in pnls if p < 0.0]

    win_rate = (len(wins) / num_trades) if num_trades > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = math.inf
    else:
        profit_factor = 0.0

    expectancy = (sum(pnls) / num_trades) if num_trades > 0 else 0.0
    avg_win = (sum(wins) / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0

    return PerformanceMetrics(
        total_return=total_return,
        cagr=cagr,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        max_drawdown_duration=max_dd_dur,
        num_trades=num_trades,
        win_rate=win_rate,
        profit_factor=profit_factor,
        expectancy=expectancy,
        avg_win=avg_win,
        avg_loss=avg_loss,
        total_fees=fees,
        initial_equity=initial_eq,
        final_equity=final_eq,
    )


def _fmt_float(val: float, decimals: int = 2, suffix: str = "") -> str:
    if math.isinf(val):
        return "inf"
    if math.isnan(val):
        return "nan"
    return f"{val:.{decimals}f}{suffix}"


def to_markdown_tearsheet(
    metrics: PerformanceMetrics,
    *,
    title: str = "Crypto Quant Engine Tearsheet",
    strategy_name: str = "Unknown",
    symbol: str = "BTC/USD",
) -> str:
    """Render performance metrics as a clean GitHub-flavored Markdown tearsheet."""
    lines = [
        f"# {title}",
        "",
        f"- **Strategy**: `{strategy_name}`",
        f"- **Symbol**: `{symbol}`",
        "- **Mode**: `paper (simulation)`",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Initial Equity | ${metrics.initial_equity:,.2f} |",
        f"| Final Equity | ${metrics.final_equity:,.2f} |",
        f"| Total Return | {_fmt_float(metrics.total_return * 100.0, 2, '%')} |",
        f"| CAGR | {_fmt_float(metrics.cagr * 100.0, 2, '%')} |",
        f"| Sharpe Ratio | {_fmt_float(metrics.sharpe_ratio, 3)} |",
        f"| Sortino Ratio | {_fmt_float(metrics.sortino_ratio, 3)} |",
        f"| Calmar Ratio | {_fmt_float(metrics.calmar_ratio, 3)} |",
        f"| Max Drawdown | {_fmt_float(metrics.max_drawdown * 100.0, 2, '%')} |",
        f"| Max Drawdown Duration | {metrics.max_drawdown_duration} bars |",
        f"| Closed Trades | {metrics.num_trades} |",
        f"| Win Rate | {_fmt_float(metrics.win_rate * 100.0, 2, '%')} |",
        f"| Profit Factor | {_fmt_float(metrics.profit_factor, 3)} |",
        f"| Expectancy / Trade | ${metrics.expectancy:,.2f} |",
        f"| Average Win | ${metrics.avg_win:,.2f} |",
        f"| Average Loss | ${metrics.avg_loss:,.2f} |",
        f"| Total Fees Paid | ${metrics.total_fees:,.2f} |",
    ]
    return "\n".join(lines) + "\n"


def to_json_tearsheet(
    metrics: PerformanceMetrics,
    *,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Serialize metrics and optional metadata to RFC-compliant JSON."""
    payload: dict[str, Any] = {
        "metadata": metadata or {},
        "metrics": metrics.to_dict(json_safe=True),
    }
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def export_tearsheet(
    metrics: PerformanceMetrics,
    output_path: str | Path,
    *,
    fmt: Literal["markdown", "json"] = "markdown",
    strategy_name: str = "Unknown",
    symbol: str = "BTC/USD",
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a tearsheet artifact to disk as Markdown or JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "markdown":
        content = to_markdown_tearsheet(
            metrics,
            strategy_name=strategy_name,
            symbol=symbol,
        )
    elif fmt == "json":
        content = to_json_tearsheet(
            metrics,
            metadata={"strategy": strategy_name, "symbol": symbol, **(metadata or {})},
        )
    else:
        raise ValueError(f"Unsupported tearsheet format: {fmt!r}")
    path.write_text(content, encoding="utf-8")
    return path
