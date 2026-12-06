"""Offline command-line interface for Crypto Quant Engine."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from cryptoquant.arbitrage import ArbitrageGraph, build_sample_market, opportunities_to_dict
from cryptoquant.backtester import BacktestConfig, Backtester
from cryptoquant.config import TradingConfig
from cryptoquant.market import MarketSeries, generate_synthetic_ohlcv
from cryptoquant.metrics import to_json_tearsheet, to_markdown_tearsheet
from cryptoquant.strategies import (
    BollingerBreakoutStrategy,
    EMACrossoverStrategy,
    GeometricGridStrategy,
    MACDMomentumStrategy,
    RSIMeanReversionStrategy,
    Strategy,
)


def _build_strategy(name: str) -> Strategy:
    strategies: dict[str, Strategy] = {
        "ema": EMACrossoverStrategy(),
        "rsi": RSIMeanReversionStrategy(),
        "bollinger": BollingerBreakoutStrategy(),
        "macd": MACDMomentumStrategy(),
        "grid": GeometricGridStrategy(),
    }
    return strategies[name]


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for cryptoquant CLI."""
    parser = argparse.ArgumentParser(
        prog="cryptoquant",
        description="Paper-first crypto quantitative backtesting & Bellman-Ford arbitrage CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="Run an offline paper backtest and generate a tearsheet.")
    bt.add_argument(
        "--strategy",
        choices=["ema", "rsi", "bollinger", "macd", "grid"],
        default="ema",
        help="Quantitative strategy to evaluate (default: ema).",
    )
    bt.add_argument("--csv", type=Path, default=None, help="Optional OHLCV CSV file path.")
    bt.add_argument("--symbol", default="BTC/USD", help="Market symbol label.")
    bt.add_argument("--bars", type=int, default=240, help="Synthetic bar count if no CSV given.")
    bt.add_argument(
        "--regime",
        choices=["mixed", "trending", "mean_reverting", "volatile"],
        default="mixed",
        help="Synthetic price regime.",
    )
    bt.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic OHLCV.")
    bt.add_argument("--capital", type=float, default=10_000.0, help="Initial paper capital.")
    bt.add_argument("--fee-bps", type=float, default=10.0, help="Taker/maker fee in bps.")
    bt.add_argument("--slippage-bps", type=float, default=5.0, help="Slippage in bps.")
    bt.add_argument("--stop-loss", type=float, default=None, help="Stop-loss fraction (e.g. 0.05).")
    bt.add_argument(
        "--take-profit",
        type=float,
        default=None,
        help="Take-profit fraction (e.g. 0.12).",
    )
    bt.add_argument(
        "--trailing-stop",
        type=float,
        default=None,
        help="Trailing-stop fraction (e.g. 0.06).",
    )
    bt.add_argument(
        "--sizing",
        choices=["fixed", "kelly"],
        default="fixed",
        help="Position sizing method.",
    )
    bt.add_argument(
        "--format",
        choices=["markdown", "json"],
        default="markdown",
        help="Tearsheet output format.",
    )
    bt.add_argument("--out", type=Path, default=None, help="Optional output file path.")

    arb = sub.add_parser(
        "arb-scan",
        help="Scan exchange graph for triangular/cross-pair arbitrage via Bellman-Ford.",
    )
    arb.add_argument(
        "--rates-json",
        type=Path,
        default=None,
        help="Optional JSON file defining edges/pairs.",
    )
    arb.add_argument("--fee-bps", type=float, default=10.0, help="Default taker fee in bps.")
    arb.add_argument(
        "--capital",
        type=float,
        default=10_000.0,
        help="Simulated starting capital for cycle projection.",
    )
    arb.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format.",
    )

    demo = sub.add_parser("demo", help="Run a full offline showcase of backtesting & arbitrage.")
    demo.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic demo series.")
    return parser


def _run_backtest(args: argparse.Namespace) -> int:
    series = (
        MarketSeries.from_csv(args.csv, symbol=args.symbol)
        if args.csv is not None
        else generate_synthetic_ohlcv(
            bars=args.bars,
            regime=args.regime,
            seed=args.seed,
            symbol=args.symbol,
        )
    )
    sizing_method: Literal["fixed_fraction", "kelly_fraction"] = (
        "kelly_fraction" if args.sizing == "kelly" else "fixed_fraction"
    )
    cfg = BacktestConfig(
        initial_capital=args.capital,
        maker_fee_bps=args.fee_bps,
        taker_fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        trailing_stop_pct=args.trailing_stop,
        sizing_method=sizing_method,
    )
    strategy = _build_strategy(args.strategy)
    result = Backtester(cfg).run(series, strategy, symbol=series.symbol)

    if args.format == "json":
        output = to_json_tearsheet(
            result.metrics,
            metadata={
                "strategy": result.strategy_name,
                "symbol": result.symbol,
                "paper_mode": True,
                "bars": len(series),
            },
        )
    else:
        output = to_markdown_tearsheet(
            result.metrics,
            strategy_name=result.strategy_name,
            symbol=result.symbol,
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0


def _run_arb_scan(args: argparse.Namespace) -> int:
    graph = (
        ArbitrageGraph.from_json_file(args.rates_json, default_taker_fee_bps=args.fee_bps)
        if args.rates_json is not None
        else build_sample_market(profitable=True, taker_fee_bps=args.fee_bps)
    )
    opportunities = graph.detect_opportunities()

    if args.format == "json":
        payload = {
            "paper_mode": True,
            "fee_bps": args.fee_bps,
            "opportunities": opportunities_to_dict(opportunities),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Scanned {len(graph.nodes)} assets / {len(graph.edges)} directed edges (paper mode):")
    if not opportunities:
        print("No profitable arbitrage cycles found after taker fees.")
        return 0

    for idx, opp in enumerate(opportunities, start=1):
        sim = opp.simulate_trade(args.capital)
        path_str = " -> ".join(opp.cycle)
        print(
            f"[{idx}] {path_str} | Net ROI: {opp.net_roi * 100:.4f}% "
            f"({opp.net_roi_bps:.2f} bps) | ${args.capital:,.2f} -> ${sim['end_amount']:,.2f} "
            f"(+${sim['net_profit']:,.2f})"
        )
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    cfg = TradingConfig.from_env({})
    cfg.assert_paper_safe()
    series = generate_synthetic_ohlcv(bars=240, regime="mixed", seed=args.seed, symbol="BTC/USD")

    print("=== Crypto Quant Engine (Offline Paper Simulation Demo) ===")
    print(
        f"Guardrail config: mode={cfg.mode.value}, dry_run={cfg.dry_run}, "
        f"allow_live={cfg.allow_live}"
    )
    print("")

    bt_cfg = BacktestConfig(
        initial_capital=10_000.0,
        taker_fee_bps=10.0,
        slippage_bps=5.0,
        stop_loss_pct=0.05,
        take_profit_pct=0.12,
        sizing_method="kelly_fraction",
    )
    runner = Backtester(bt_cfg)

    for key in ("ema", "rsi", "bollinger", "macd", "grid"):
        res = runner.run(series, _build_strategy(key), symbol=series.symbol)
        m = res.metrics
        print(
            f"{res.strategy_name:<28} | Final: ${m.final_equity:>9,.2f} | "
            f"Return: {m.total_return * 100:>6.2f}% | Sharpe: {m.sharpe_ratio:>5.2f} | "
            f"MaxDD: {m.max_drawdown * 100:>5.2f}% | Trades: {m.num_trades:>2}"
        )

    print("")
    ema_res = runner.run(series, EMACrossoverStrategy(), symbol=series.symbol)
    print(
        to_markdown_tearsheet(
            ema_res.metrics,
            title="Demo Tearsheet (EMA Crossover + Kelly Sizing)",
            strategy_name=ema_res.strategy_name,
            symbol=ema_res.symbol,
        )
    )

    graph = build_sample_market(profitable=True, taker_fee_bps=10.0)
    opps = graph.detect_opportunities()
    print("=== Bellman-Ford Triangular Arbitrage Scan ===")
    for opp in opps:
        sim = opp.simulate_trade(10_000.0)
        print(
            f"Cycle {' -> '.join(opp.cycle)}: "
            f"Net ROI = {opp.net_roi * 100:.4f}% (+${sim['net_profit']:,.2f} on $10,000)"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "backtest":
        return _run_backtest(args)
    if args.command == "arb-scan":
        return _run_arb_scan(args)
    if args.command == "demo":
        return _run_demo(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
