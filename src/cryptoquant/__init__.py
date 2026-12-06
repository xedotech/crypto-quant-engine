"""Crypto Quant Engine: paper-first backtesting, strategy signals, and arbitrage."""

from cryptoquant.arbitrage import ArbitrageGraph, ArbitrageOpportunity, ExchangeEdge
from cryptoquant.backtester import (
    BacktestConfig,
    Backtester,
    BacktestResult,
    PaperOrderEvent,
    TradeRecord,
    compute_kelly_fraction,
)
from cryptoquant.config import ExecutionMode, LiveTradingGuardrailError, TradingConfig
from cryptoquant.indicators import (
    BollingerBands,
    MACDResult,
    atr,
    bollinger_bands,
    ema,
    macd,
    rsi,
    sma,
)
from cryptoquant.market import AssetAmount, MarketSeries, OHLCVBar, generate_synthetic_ohlcv
from cryptoquant.metrics import (
    PerformanceMetrics,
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

__version__ = "0.2.0"

__all__ = [
    "ArbitrageGraph",
    "ArbitrageOpportunity",
    "AssetAmount",
    "BacktestConfig",
    "BacktestResult",
    "Backtester",
    "BollingerBands",
    "BollingerBreakoutStrategy",
    "EMACrossoverStrategy",
    "ExchangeEdge",
    "ExecutionMode",
    "GeometricGridStrategy",
    "LiveTradingGuardrailError",
    "MACDMomentumStrategy",
    "MACDResult",
    "MarketSeries",
    "OHLCVBar",
    "PaperOrderEvent",
    "PerformanceMetrics",
    "RSIMeanReversionStrategy",
    "SignalType",
    "Strategy",
    "TradeRecord",
    "TradeSignal",
    "TradingConfig",
    "__version__",
    "atr",
    "bollinger_bands",
    "compute_kelly_fraction",
    "compute_metrics",
    "ema",
    "export_tearsheet",
    "generate_synthetic_ohlcv",
    "macd",
    "rsi",
    "sma",
    "to_json_tearsheet",
    "to_markdown_tearsheet",
]
