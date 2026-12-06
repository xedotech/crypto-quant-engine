"""Comprehensive test suite for Crypto Quant Engine."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from cryptoquant.arbitrage import ArbitrageGraph, build_sample_market
from cryptoquant.backtester import (
    BacktestConfig,
    Backtester,
    compute_kelly_fraction,
)
from cryptoquant.cli import main as cli_main
from cryptoquant.config import ExecutionMode, LiveTradingGuardrailError, TradingConfig
from cryptoquant.indicators import atr, bollinger_bands, ema, macd, rsi, sma
from cryptoquant.market import AssetAmount, MarketSeries, OHLCVBar, generate_synthetic_ohlcv
from cryptoquant.metrics import (
    compute_metrics,
    export_tearsheet,
    to_json_tearsheet,
    to_markdown_tearsheet,
)
from cryptoquant.strategies import (
    BollingerBreakoutStrategy,
    EMACrossoverStrategy,
    GeometricGridStrategy,
    MACDMomentumStrategy,
    RSIMeanReversionStrategy,
    SignalType,
    Strategy,
    TradeSignal,
)


class _ScriptedStrategy(Strategy):
    """Deterministic helper strategy emitting pre-defined signals."""

    name = "Scripted"

    def __init__(self, scripted: list[SignalType]) -> None:
        self._scripted = scripted

    def generate_trade_signals(self, data: object) -> list[TradeSignal]:
        return [
            TradeSignal(index=i, signal=sig, price=100.0)
            for i, sig in enumerate(self._scripted)
        ]


def test_security_guardrails_block_live_by_default() -> None:
    cfg = TradingConfig.from_env({})
    assert cfg.mode is ExecutionMode.PAPER
    assert cfg.dry_run is True
    assert cfg.allow_live is False
    cfg.assert_paper_safe()

    with pytest.raises(LiveTradingGuardrailError):
        cfg.assert_paper_safe(live_requested=True)

    live_attempt = TradingConfig(
        mode=ExecutionMode.LIVE,
        dry_run=False,
        allow_live=False,
        api_key="dummy-key",
        api_secret="dummy-secret",
    )
    with pytest.raises(LiveTradingGuardrailError):
        live_attempt.assert_paper_safe()

    with pytest.raises(LiveTradingGuardrailError):
        BacktestConfig(paper_mode=False)


def test_trading_config_redacts_secrets_and_reads_env_file(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CRYPTOQUANT_MODE=paper\n"
        "CRYPTOQUANT_API_KEY=sample_key_value\n"
        "CRYPTOQUANT_API_SECRET=sample_secret_value\n",
        encoding="utf-8",
    )
    cfg = TradingConfig.from_env(env={}, env_file=env_file)
    redacted = cfg.redacted_dict()
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["api_secret"] == "***REDACTED***"
    assert "sample_key_value" not in repr(cfg)
    assert "sample_secret_value" not in repr(cfg)


def test_asset_amount_and_synthetic_ohlcv_determinism() -> None:
    usd = AssetAmount("usd", Decimal("123.456"))
    btc = AssetAmount("btc", Decimal("0.123456789"))
    assert str(usd) == "123.46 USD"
    assert str(btc) == "0.12345679 BTC"

    s1 = generate_synthetic_ohlcv(bars=60, seed=7)
    s2 = generate_synthetic_ohlcv(bars=60, seed=7)
    assert np.array_equal(s1.closes, s2.closes)
    assert np.all(s1.highs >= np.maximum(s1.opens, s1.closes))
    assert np.all(s1.lows <= np.minimum(s1.opens, s1.closes))


def test_sma_and_ema_calculations() -> None:
    prices = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    sma_3 = sma(prices, 3)
    assert np.isnan(sma_3[0]) and np.isnan(sma_3[1])
    np.testing.assert_allclose(sma_3[2:], [20.0, 30.0, 40.0])

    ema_3 = ema(prices, 3)
    assert np.isnan(ema_3[0]) and np.isnan(ema_3[1])
    # Seed is SMA([10, 20, 30]) = 20.0; alpha = 2 / (3 + 1) = 0.5
    assert ema_3[2] == pytest.approx(20.0)
    assert ema_3[3] == pytest.approx(0.5 * 40.0 + 0.5 * 20.0)
    assert ema_3[4] == pytest.approx(0.5 * 50.0 + 0.5 * 30.0)


def test_wilder_rsi_bounds_and_extremes() -> None:
    rising = np.linspace(100.0, 150.0, 30)
    rsi_up = rsi(rising, window=14)
    assert np.all(np.isnan(rsi_up[:14]))
    assert np.allclose(rsi_up[14:], 100.0)

    falling = np.linspace(150.0, 100.0, 30)
    rsi_down = rsi(falling, window=14)
    assert np.allclose(rsi_down[14:], 0.0)

    flat = np.full(25, 100.0)
    rsi_flat = rsi(flat, window=14)
    assert np.allclose(rsi_flat[14:], 50.0)


def test_bollinger_bands_macd_and_atr() -> None:
    prices = np.array([10.0, 12.0, 14.0, 12.0, 10.0, 16.0, 18.0, 20.0])
    bb = bollinger_bands(prices, window=4, num_std=2.0)
    assert np.isnan(bb.middle[2])
    assert bb.middle[3] == pytest.approx(12.0)
    expected_std = np.std([10.0, 12.0, 14.0, 12.0], ddof=0)
    assert bb.upper[3] == pytest.approx(12.0 + 2.0 * expected_std)
    assert bb.lower[3] == pytest.approx(12.0 - 2.0 * expected_std)

    series = generate_synthetic_ohlcv(bars=60, seed=11)
    m = macd(series.closes, fast=12, slow=26, signal=9)
    assert m.macd_line.size == 60
    assert np.all(np.isnan(m.macd_line[:25]))
    assert np.all(np.isfinite(m.histogram[33:]))
    np.testing.assert_allclose(m.histogram[33:], m.macd_line[33:] - m.signal_line[33:])

    highs = np.array([12.0, 15.0, 14.0, 16.0, 17.0])
    lows = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    closes = np.array([11.0, 14.0, 13.0, 15.0, 16.0])
    # TR = [2.0, 4.0, 2.0, 3.0, 3.0]; 3-bar ATR[2] = (2+4+2)/3 = 8/3
    atr_vals = atr(highs, lows, closes, window=3)
    assert atr_vals[2] == pytest.approx(8.0 / 3.0)
    expected_3 = ((8.0 / 3.0) * 2.0 + 3.0) / 3.0
    assert atr_vals[3] == pytest.approx(expected_3)


def test_ema_crossover_strategy_signals() -> None:
    prices = np.concatenate([
        np.linspace(120.0, 90.0, 20),
        np.linspace(92.0, 145.0, 25),
        np.linspace(142.0, 95.0, 25),
    ])
    strategy = EMACrossoverStrategy(fast_period=5, slow_period=12)
    signals = strategy.generate_signals(prices)
    assert len(signals) == prices.size
    assert SignalType.BUY in signals
    assert SignalType.SELL in signals
    assert all(isinstance(s, SignalType) for s in signals)


def test_rsi_mean_reversion_strategy_signals() -> None:
    prices = np.concatenate([
        np.linspace(100.0, 60.0, 25),
        np.linspace(62.0, 125.0, 25),
    ])
    strategy = RSIMeanReversionStrategy(period=10, oversold=30.0, overbought=70.0)
    signals = strategy.generate_signals(prices)
    assert SignalType.BUY in signals
    assert SignalType.SELL in signals


def test_bollinger_breakout_strategy_signals() -> None:
    quiet = np.array([100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(25)])
    up_break = np.append(quiet, [115.0, 120.0])
    strategy = BollingerBreakoutStrategy(window=10, num_std=2.0, mode="breakout")
    signals_up = strategy.generate_signals(up_break)
    assert signals_up[-2] is SignalType.BUY

    down_break = np.append(quiet, [82.0, 78.0])
    signals_down = strategy.generate_signals(down_break)
    assert signals_down[-2] is SignalType.SELL


def test_macd_momentum_strategy_signals() -> None:
    wave = 100.0 + 18.0 * np.sin(np.linspace(0.0, 4.0 * np.pi, 80))
    strategy = MACDMomentumStrategy(fast_period=6, slow_period=14, signal_period=5)
    signals = strategy.generate_signals(wave)
    assert SignalType.BUY in signals
    assert SignalType.SELL in signals


def test_geometric_grid_strategy_levels_and_signals() -> None:
    strategy = GeometricGridStrategy(lower_price=80.0, upper_price=160.0, num_grids=4)
    levels = strategy.grid_levels(100.0)
    ratios = levels[1:] / levels[:-1]
    np.testing.assert_allclose(ratios, ratios[0])

    # Cross downward through grid levels then upward through grid levels
    prices = np.array([120.0, 110.0, 92.0, 82.0, 98.0, 118.0, 140.0])
    signals = strategy.generate_signals(prices)
    assert SignalType.BUY in signals
    assert SignalType.SELL in signals


def test_bellman_ford_detects_profitable_triangular_cycle() -> None:
    graph = ArbitrageGraph(default_taker_fee_bps=10.0)  # 0.1% per leg
    # USD -> BTC -> ETH -> USD yields gross 1.02x, net 1.02 * (0.999)^3 = 1.016943...
    graph.add_edge("USD", "BTC", rate=1.0 / 60_000.0, exchange="ex1")
    graph.add_edge("BTC", "ETH", rate=20.0, exchange="ex2")
    graph.add_edge("ETH", "USD", rate=3_060.0, exchange="ex3")

    opps = graph.detect_opportunities()
    assert len(opps) == 1
    opp = opps[0]
    assert opp.cycle[0] == opp.cycle[-1]
    assert set(opp.cycle[:-1]) == {"USD", "BTC", "ETH"}
    expected_net = 1.02 * (0.999**3)
    assert opp.gross_multiplier == pytest.approx(1.02)
    assert opp.net_multiplier == pytest.approx(expected_net)
    assert opp.net_roi == pytest.approx(expected_net - 1.0)
    assert opp.total_weight == pytest.approx(-math.log(expected_net))

    sim = opp.simulate_trade(10_000.0)
    assert sim["net_profit"] == pytest.approx(10_000.0 * (expected_net - 1.0))


def test_bellman_ford_rejects_cycle_when_fees_wipe_out_spread() -> None:
    graph = ArbitrageGraph(default_taker_fee_bps=10.0)  # 3 legs * ~10 bps = ~30 bps cost
    # Gross edge is only +15 bps (1.0015x), so net after 30 bps fees is negative!
    graph.add_edge("USD", "BTC", rate=1.0 / 60_000.0)
    graph.add_edge("BTC", "ETH", rate=20.0)
    graph.add_edge("ETH", "USD", rate=3_004.5)

    opps = graph.detect_opportunities()
    assert opps == []

    # Lowering fee to 0 bps recovers the +15 bps gross arbitrage
    zero_fee_graph = ArbitrageGraph(default_taker_fee_bps=0.0)
    zero_fee_graph.add_edge("USD", "BTC", rate=1.0 / 60_000.0)
    zero_fee_graph.add_edge("BTC", "ETH", rate=20.0)
    zero_fee_graph.add_edge("ETH", "USD", rate=3_004.5)
    zero_opps = zero_fee_graph.detect_opportunities()
    assert len(zero_opps) == 1
    assert zero_opps[0].net_roi == pytest.approx(0.0015)


def test_bellman_ford_handles_bid_ask_spread_and_disconnected_components() -> None:
    graph = ArbitrageGraph(default_taker_fee_bps=5.0)
    # Normal spread pair cannot self-arb because bid < ask
    graph.add_pair("BTC", "USD", bid=59_900.0, ask=60_100.0)
    # Disconnected second component with profitable cross-pair cycle: EUR -> SOL -> AVAX -> EUR
    graph.add_edge("EUR", "SOL", rate=0.01)
    graph.add_edge("SOL", "AVAX", rate=4.0)
    graph.add_edge("AVAX", "EUR", rate=26.0)  # 0.01 * 4 * 26 = 1.04 gross

    opps = graph.detect_opportunities()
    assert len(opps) == 1
    assert set(opps[0].cycle[:-1]) == {"EUR", "SOL", "AVAX"}
    assert opps[0].net_roi > 0.035


def test_backtester_stop_loss_and_take_profit_execution() -> None:
    bars_sl = [
        OHLCVBar(1, 100.0, 101.0, 99.0, 100.0),
        OHLCVBar(2, 100.0, 100.0, 91.0, 92.0),  # breaches 5% stop at 95.0
        OHLCVBar(3, 92.0, 93.0, 90.0, 91.0),
    ]
    strat = _ScriptedStrategy([SignalType.BUY, SignalType.HOLD, SignalType.HOLD])
    sl_cfg = BacktestConfig(
        initial_capital=1_000.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
        stop_loss_pct=0.05,
        fixed_fraction=1.0,
    )
    res_sl = Backtester(sl_cfg).run(bars_sl, strat)
    assert len(res_sl.trades) == 1
    assert res_sl.trades[0].exit_reason == "stop_loss"
    assert res_sl.trades[0].exit_price == pytest.approx(95.0)
    assert res_sl.final_equity == pytest.approx(950.0)

    bars_tp = [
        OHLCVBar(1, 100.0, 101.0, 99.0, 100.0),
        OHLCVBar(2, 100.0, 112.0, 99.5, 108.0),  # hits 10% take profit at 110.0
        OHLCVBar(3, 108.0, 109.0, 105.0, 106.0),
    ]
    tp_cfg = BacktestConfig(
        initial_capital=1_000.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
        take_profit_pct=0.10,
        fixed_fraction=1.0,
    )
    res_tp = Backtester(tp_cfg).run(bars_tp, strat)
    assert len(res_tp.trades) == 1
    assert res_tp.trades[0].exit_reason == "take_profit"
    assert res_tp.trades[0].exit_price == pytest.approx(110.0)
    assert res_tp.final_equity == pytest.approx(1_100.0)


def test_backtester_trailing_stop_and_fee_slippage_impact() -> None:
    bars = [
        OHLCVBar(1, 100.0, 100.0, 100.0, 100.0),
        OHLCVBar(2, 100.0, 120.0, 100.0, 120.0),  # peak rises to 120
        OHLCVBar(3, 120.0, 120.0, 105.0, 106.0),  # 10% trailing stop triggers at 108
    ]
    strat = _ScriptedStrategy([SignalType.BUY, SignalType.HOLD, SignalType.HOLD])
    zero_cost = Backtester(
        BacktestConfig(
            initial_capital=1_000.0,
            taker_fee_bps=0.0,
            slippage_bps=0.0,
            trailing_stop_pct=0.10,
            fixed_fraction=1.0,
        )
    ).run(bars, strat)
    assert zero_cost.trades[0].exit_reason == "trailing_stop"
    assert zero_cost.trades[0].exit_price == pytest.approx(108.0)

    with_costs = Backtester(
        BacktestConfig(
            initial_capital=1_000.0,
            taker_fee_bps=25.0,
            slippage_bps=10.0,
            trailing_stop_pct=0.10,
            fixed_fraction=1.0,
        )
    ).run(bars, strat)
    assert with_costs.final_equity < zero_cost.final_equity
    assert with_costs.metrics.total_fees > 0.0


def test_kelly_sizing_bounds_and_backtest_allocation() -> None:
    # Negative expectancy edge -> clamped to min_fraction (0.0)
    assert compute_kelly_fraction(0.30, 1.0) == 0.0
    # Extreme edge -> capped at max_fraction
    assert compute_kelly_fraction(0.95, 5.0, scale=1.0, max_fraction=0.40) == pytest.approx(0.40)
    # Exact half-Kelly check: f* = 0.6 - 0.4/2.0 = 0.4 -> half-Kelly = 0.2
    assert compute_kelly_fraction(0.60, 2.0, scale=0.5) == pytest.approx(0.20)

    with pytest.raises(ValueError):
        compute_kelly_fraction(1.2, 1.5)

    bars = MarketSeries.from_closes([100.0, 110.0, 110.0])
    strat = _ScriptedStrategy([SignalType.BUY, SignalType.SELL, SignalType.HOLD])
    cfg = BacktestConfig(
        initial_capital=10_000.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
        sizing_method="kelly_fraction",
        kelly_win_rate=0.60,
        kelly_payoff_ratio=2.0,
        kelly_scale=0.5,
    )
    res = Backtester(cfg).run(bars, strat)
    # 20% of 10,000 = 2,000 allocated -> +10% trade gain = +200 profit
    assert res.final_equity == pytest.approx(10_200.0)


def test_metrics_drawdown_ratios_and_tearsheets(tmp_path: Path) -> None:
    equity = np.array([100.0, 120.0, 90.0, 108.0, 125.0])
    metrics = compute_metrics(equity, periods_per_year=365.0)
    assert metrics.total_return == pytest.approx(0.25)
    # Peak 120 -> trough 90 is a 25% drawdown lasting 2 bars (90, 108)
    assert metrics.max_drawdown == pytest.approx(0.25)
    assert metrics.max_drawdown_duration == 2
    assert metrics.calmar_ratio == pytest.approx(metrics.cagr / 0.25)

    md = to_markdown_tearsheet(metrics, strategy_name="UnitTest", symbol="ETH/USD")
    assert "ETH/USD" in md
    assert "Max Drawdown" in md

    raw_json = to_json_tearsheet(metrics, metadata={"strategy": "UnitTest"})
    parsed = json.loads(raw_json)
    assert parsed["metadata"]["strategy"] == "UnitTest"
    assert parsed["metrics"]["max_drawdown"] == pytest.approx(0.25)

    md_path = export_tearsheet(metrics, tmp_path / "report.md", fmt="markdown")
    json_path = export_tearsheet(metrics, tmp_path / "report.json", fmt="json")
    assert md_path.exists() and json_path.exists()


def test_metrics_handles_zero_loss_profit_factor_json_safely() -> None:
    equity = np.array([100.0, 105.0, 112.0, 120.0])
    res = Backtester(
        BacktestConfig(initial_capital=1_000.0, taker_fee_bps=0.0, slippage_bps=0.0)
    ).run(
        [100.0, 110.0, 120.0],
        _ScriptedStrategy([SignalType.BUY, SignalType.SELL, SignalType.HOLD]),
    )
    assert math.isinf(res.metrics.profit_factor)
    parsed = json.loads(to_json_tearsheet(res.metrics))
    assert parsed["metrics"]["profit_factor"] is None

    up_metrics = compute_metrics(equity)
    assert up_metrics.max_drawdown == 0.0
    assert math.isinf(up_metrics.sortino_ratio)


def test_cli_backtest_arb_scan_and_demo_offline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    csv_path = tmp_path / "btcusd.csv"
    series = generate_synthetic_ohlcv(bars=80, seed=123)
    lines = ["timestamp,open,high,low,close,volume"]
    for bar in series.bars:
        lines.append(f"{bar.timestamp},{bar.open},{bar.high},{bar.low},{bar.close},{bar.volume}")
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    out_json = tmp_path / "tearsheet.json"
    code_bt = cli_main(
        [
            "backtest",
            "--strategy",
            "ema",
            "--csv",
            str(csv_path),
            "--sizing",
            "kelly",
            "--format",
            "json",
            "--out",
            str(out_json),
        ]
    )
    assert code_bt == 0
    assert out_json.exists()
    capsys.readouterr()
    bt_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert bt_payload["metadata"]["paper_mode"] is True

    code_arb = cli_main(["arb-scan", "--fee-bps", "10", "--format", "json"])
    assert code_arb == 0
    arb_payload = json.loads(capsys.readouterr().out)
    assert len(arb_payload["opportunities"]) >= 1

    code_demo = cli_main(["demo", "--seed", "9"])
    assert code_demo == 0
    demo_out = capsys.readouterr().out
    assert "Bellman-Ford Triangular Arbitrage Scan" in demo_out


def test_bollinger_reversion_mode_and_indicator_validation() -> None:
    quiet = np.array([100.0 + (0.2 if i % 2 == 0 else -0.2) for i in range(20)])
    dip = np.append(quiet, [85.0, 115.0])
    reversion = BollingerBreakoutStrategy(window=10, num_std=2.0, mode="reversion")
    signals = reversion.generate_signals(dip)
    assert signals[-2] is SignalType.BUY
    assert signals[-1] is SignalType.SELL

    with pytest.raises(ValueError):
        sma([], 3)
    with pytest.raises(ValueError):
        ema([1.0, 2.0, 3.0], 0)
    with pytest.raises(ValueError):
        macd([1.0, 2.0, 3.0], fast=10, slow=5)


def test_csv_loader_close_only_and_validation(tmp_path: Path) -> None:
    csv_file = tmp_path / "eth_usd.csv"
    csv_file.write_text("close\n2000.0\n2050.5\n2025.0\n", encoding="utf-8")
    series = MarketSeries.from_csv(csv_file)
    assert series.symbol == "ETH_USD"
    assert len(series) == 3
    np.testing.assert_allclose(series.closes, [2000.0, 2050.5, 2025.0])

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("price\n100.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        MarketSeries.from_csv(bad_csv)


def test_backtester_maker_role_and_zero_kelly_skips_trade() -> None:
    bars = MarketSeries.from_closes([100.0, 110.0, 105.0])
    strat = _ScriptedStrategy([SignalType.BUY, SignalType.SELL, SignalType.HOLD])

    maker_res = Backtester(
        BacktestConfig(
            initial_capital=1_000.0,
            maker_fee_bps=0.0,
            taker_fee_bps=50.0,
            slippage_bps=50.0,
            execution_role="maker",
            fixed_fraction=1.0,
        )
    ).run(bars, strat)
    assert maker_res.final_equity == pytest.approx(1_100.0)
    assert maker_res.metrics.total_fees == 0.0

    neg_edge_res = Backtester(
        BacktestConfig(
            initial_capital=1_000.0,
            sizing_method="kelly_fraction",
            kelly_win_rate=0.25,
            kelly_payoff_ratio=1.0,
        )
    ).run(bars, strat)
    assert neg_edge_res.trades == ()
    assert neg_edge_res.final_equity == pytest.approx(1_000.0)


def test_arbitrage_four_hop_cycle_and_invalid_edge_checks() -> None:
    graph = ArbitrageGraph(default_taker_fee_bps=5.0)
    graph.add_edge("USD", "BTC", rate=1.0 / 60_000.0, exchange="ex1")
    graph.add_edge("BTC", "ETH", rate=20.0, exchange="ex2")
    graph.add_edge("ETH", "SOL", rate=22.0, exchange="ex3")
    graph.add_edge("SOL", "USD", rate=140.0, exchange="ex4")  # gross 1.026666...

    opps = graph.detect_opportunities()
    assert len(opps) == 1
    assert len(opps[0].edges) == 4
    assert opps[0].net_roi > 0.02

    with pytest.raises(ValueError):
        graph.add_pair("BTC", "USD", bid=61_000.0, ask=60_000.0)
    with pytest.raises(ValueError):
        graph.add_edge("BTC", "BTC", rate=1.0)


def test_arb_scan_reads_custom_rates_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rates_file = tmp_path / "rates.json"
    rates_file.write_text(
        json.dumps(
            {
                "default_taker_fee_bps": 5.0,
                "edges": [
                    {"source": "USD", "target": "BTC", "rate": 1.0 / 50_000.0},
                    {"source": "BTC", "target": "SOL", "rate": 400.0},
                    {"source": "SOL", "target": "USD", "rate": 130.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    code = cli_main(["arb-scan", "--rates-json", str(rates_file), "--capital", "5000"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Net ROI" in out
    assert "$5,000.00" in out


def test_build_sample_market_profitability_toggle() -> None:
    profitable_opps = build_sample_market(
        profitable=True,
        taker_fee_bps=10.0,
    ).detect_opportunities()
    unprofitable_opps = build_sample_market(
        profitable=False,
        taker_fee_bps=10.0,
    ).detect_opportunities()
    assert len(profitable_opps) >= 1
    assert unprofitable_opps == []
