# Crypto Quant Engine

A modern, security-first **Python 3.11+** crypto quantitative backtesting, paper-trading simulation, and **Bellman-Ford triangular arbitrage detection** engine.

[![CI](https://github.com/xedotech/crypto-quant-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/xedotech/crypto-quant-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## Core Capabilities

- **Security-First Paper Execution**: Zero hardcoded secrets (`secrets_default.py` removed; `.env.example` included). All execution defaults strictly to `mode="paper"` and `dry_run=True` with explicit `LiveTradingGuardrailError` protection against accidental live order routing.
- **Pure-NumPy Technical Indicators (`cryptoquant.indicators`)**: Fast, vectorized implementations of `sma`, `ema`, Wilder `rsi`, `bollinger_bands`, `macd`, and Wilder `atr`.
- **5 Typed Quantitative Strategies (`cryptoquant.strategies`)**:
  - `EMACrossoverStrategy`
  - `RSIMeanReversionStrategy`
  - `BollingerBreakoutStrategy` (supports `"breakout"` and `"reversion"` modes)
  - `MACDMomentumStrategy`
  - `GeometricGridStrategy`
- **Bellman-Ford Arbitrage Detector (`cryptoquant.arbitrage`)**: Finds profitable triangular and cross-pair arbitrage loops over directed exchange rate graphs using additive log weights:

  $$w(u \to v) = -\ln\bigl(R_{u \to v} \cdot (1 - \text{taker\_fee})\bigr)$$

  Negative-weight cycles correspond strictly to fee-adjusted profitable arbitrage loops (`net_multiplier > 1.0`), automatically rejecting cycles whose spread is wiped out by taker fees.
- **Event-Driven Backtester & Paper Simulator (`cryptoquant.backtester`)**: Supports configurable maker/taker fees (bps), slippage (bps), stop-loss, take-profit, trailing-stop, and bounded `fixed_fraction` / `kelly_fraction` position sizing.
- **Institutional Risk Tearsheets (`cryptoquant.metrics`)**: Computes Total Return, CAGR, Sharpe Ratio, Sortino Ratio, Calmar Ratio, Max Drawdown, Drawdown Duration, Win Rate, Profit Factor, Expectancy, and exports GitHub-flavored Markdown and RFC-compliant JSON tearsheets.
- **Offline CLI (`cryptoquant`)**: Run `demo`, `backtest`, and `arb-scan` completely offline using deterministic synthetic OHLCV series, local CSV candles, or custom rate-graph JSON files.

---

## Quickstart

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/) (or `pip`).

### Run the Offline Demo

```bash
uv run --with numpy cryptoquant demo
```

### Backtest a Strategy & Export Tearsheet

```bash
uv run --with numpy cryptoquant backtest \
  --strategy ema \
  --regime mixed \
  --bars 240 \
  --sizing kelly \
  --stop-loss 0.05 \
  --take-profit 0.12 \
  --format markdown
```

You can also supply your own OHLCV CSV file (`timestamp,open,high,low,close,volume` or `close` only):

```bash
uv run --with numpy cryptoquant backtest --csv path/to/ohlcv.csv --strategy rsi --format json --out tearsheet.json
```

### Scan Exchange Rates for Triangular Arbitrage

```bash
uv run --with numpy cryptoquant arb-scan --fee-bps 10 --capital 10000
```

Or scan a custom JSON rate graph:

```bash
uv run --with numpy cryptoquant arb-scan --rates-json rates.json --fee-bps 10 --format json
```

---

## Python API Example

```python
from cryptoquant import (
    ArbitrageGraph,
    BacktestConfig,
    Backtester,
    EMACrossoverStrategy,
    generate_synthetic_ohlcv,
    to_markdown_tearsheet,
)

# 1. Paper-mode quantitative backtest
series = generate_synthetic_ohlcv(bars=240, regime="mixed", seed=42, symbol="BTC/USD")
config = BacktestConfig(
    initial_capital=10_000.0,
    taker_fee_bps=10.0,
    slippage_bps=5.0,
    stop_loss_pct=0.05,
    take_profit_pct=0.12,
    sizing_method="kelly_fraction",
)
result = Backtester(config).run(series, EMACrossoverStrategy(), symbol="BTC/USD")
print(to_markdown_tearsheet(result.metrics, strategy_name=result.strategy_name))

# 2. Bellman-Ford triangular arbitrage scan
graph = ArbitrageGraph(default_taker_fee_bps=10.0)
graph.add_edge("USD", "BTC", rate=1 / 60_000.0, exchange="exchange-a")
graph.add_edge("BTC", "ETH", rate=20.0, exchange="exchange-b")
graph.add_edge("ETH", "USD", rate=3_060.0, exchange="exchange-c")
for opp in graph.detect_opportunities():
    print(opp.cycle, f"{opp.net_roi * 100:.3f}% net ROI")
```

---

## Development & Verification

```bash
# Run full pytest suite
uv run --with numpy --with pytest pytest -v

# Run ruff static analysis
uv run --with ruff ruff check src tests
```

---

## Upstream Attribution & Enhancements

This project is modernized and expanded from the MIT-licensed upstream repository **[pirate/crypto-trader](https://github.com/pirate/crypto-trader)** (`Copyright (c) 2015 Nick Sweeting`, MIT License).

### What Was Modernized & Upgraded

| Area | Upstream `pirate/crypto-trader` | Upgraded `xedotech/crypto-quant-engine` |
| --- | --- | --- |
| **Runtime & Packaging** | Flat Python 3.6 scripts (`example.py`, `gemini_api.py`, `requirements.txt`) | Clean `src/cryptoquant/` layout, `pyproject.toml`, Python 3.11+ typing, `cryptoquant` CLI |
| **Security & Guardrails** | `secrets_default.py` template & direct live Gemini REST/WS order calls | Removed `secrets_default.py`; added `.env.example`, secret redaction, and strict paper/dry-run guardrails (`LiveTradingGuardrailError`) |
| **Quantitative Signal Stack** | Random buy thresholds with simple gain/loss exit loop | Pure-NumPy `sma`, `ema`, Wilder `rsi`, `bollinger_bands`, `macd`, `atr` + 5 typed strategies (`EMA`, `RSI`, `Bollinger`, `MACD`, `GeometricGrid`) |
| **Arbitrage Detection** | Not present | Bellman-Ford triangular & cross-pair cycle detector with `-log(rate * (1 - taker_fee))` fee-aware weights |
| **Execution & Sizing** | Hardcoded min/max USD order amounts, no slippage/fee modeling | Event-driven bar-by-bar paper simulator with maker/taker bps fees, slippage bps, SL/TP/trailing stops, fixed & bounded Kelly sizing |
| **Analytics & CI** | Plain stdout prints and file-based JSON order logs | Sharpe, Sortino, Calmar, CAGR, Max Drawdown, Profit Factor, Expectancy + Markdown/JSON tearsheets, 24+ `pytest` tests, `ruff`, GitHub Actions CI |

---

## Disclaimer

This software is provided for **research, educational backtesting, and paper-trading simulation purposes only**. Nothing in this repository constitutes financial advice. See [LICENSE](LICENSE) and [SECURITY.md](SECURITY.md) for details.
