"""Pure-NumPy technical indicators for quantitative crypto strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True, slots=True)
class BollingerBands:
    """Bollinger Bands indicator outputs aligned to input length."""

    upper: np.ndarray
    middle: np.ndarray
    lower: np.ndarray
    bandwidth: np.ndarray
    percent_b: np.ndarray


@dataclass(frozen=True, slots=True)
class MACDResult:
    """MACD indicator outputs aligned to input length."""

    macd_line: np.ndarray
    signal_line: np.ndarray
    histogram: np.ndarray


def _to_1d_float_array(values: Sequence[float] | np.ndarray, name: str = "prices") -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values.")
    return arr


def _validate_window(window: int, name: str = "window") -> None:
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"{name} must be a positive integer.")


def sma(prices: Sequence[float] | np.ndarray, window: int) -> np.ndarray:
    """Compute Simple Moving Average (SMA) with NaN warmup padding."""
    arr = _to_1d_float_array(prices, "prices")
    _validate_window(window)
    out = np.full(arr.size, np.nan, dtype=np.float64)
    if arr.size < window:
        return out
    out[window - 1 :] = sliding_window_view(arr, window).mean(axis=1)
    return out


def ema(prices: Sequence[float] | np.ndarray, window: int) -> np.ndarray:
    """Compute Exponential Moving Average (EMA) seeded with initial SMA."""
    arr = _to_1d_float_array(prices, "prices")
    _validate_window(window)
    out = np.full(arr.size, np.nan, dtype=np.float64)
    if arr.size < window:
        return out

    alpha = 2.0 / (window + 1.0)
    out[window - 1] = float(np.mean(arr[:window]))
    for idx in range(window, arr.size):
        out[idx] = alpha * float(arr[idx]) + (1.0 - alpha) * float(out[idx - 1])
    return out


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0 and avg_gain == 0.0:
        return 50.0
    if avg_loss == 0.0:
        return 100.0
    if avg_gain == 0.0:
        return 0.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def rsi(prices: Sequence[float] | np.ndarray, window: int = 14) -> np.ndarray:
    """Compute Wilder's Relative Strength Index (RSI) in [0, 100]."""
    arr = _to_1d_float_array(prices, "prices")
    _validate_window(window)
    out = np.full(arr.size, np.nan, dtype=np.float64)
    if arr.size <= window:
        return out

    deltas = np.diff(arr)
    gains = np.where(deltas > 0.0, deltas, 0.0)
    losses = np.where(deltas < 0.0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:window]))
    avg_loss = float(np.mean(losses[:window]))
    out[window] = _rsi_value(avg_gain, avg_loss)

    for idx in range(window + 1, arr.size):
        delta_idx = idx - 1
        avg_gain = ((avg_gain * (window - 1)) + float(gains[delta_idx])) / window
        avg_loss = ((avg_loss * (window - 1)) + float(losses[delta_idx])) / window
        out[idx] = _rsi_value(avg_gain, avg_loss)

    return out


def bollinger_bands(
    prices: Sequence[float] | np.ndarray,
    window: int = 20,
    num_std: float = 2.0,
    ddof: int = 0,
) -> BollingerBands:
    """Compute Bollinger Bands, bandwidth, and %B."""
    arr = _to_1d_float_array(prices, "prices")
    _validate_window(window)
    if num_std <= 0:
        raise ValueError("num_std must be positive.")

    middle = sma(arr, window)
    upper = np.full(arr.size, np.nan, dtype=np.float64)
    lower = np.full(arr.size, np.nan, dtype=np.float64)
    bandwidth = np.full(arr.size, np.nan, dtype=np.float64)
    percent_b = np.full(arr.size, np.nan, dtype=np.float64)

    if arr.size < window:
        return BollingerBands(
            upper=upper,
            middle=middle,
            lower=lower,
            bandwidth=bandwidth,
            percent_b=percent_b,
        )

    stds = sliding_window_view(arr, window).std(axis=1, ddof=ddof)
    valid_mid = middle[window - 1 :]
    valid_upper = valid_mid + num_std * stds
    valid_lower = valid_mid - num_std * stds

    upper[window - 1 :] = valid_upper
    lower[window - 1 :] = valid_lower

    with np.errstate(divide="ignore", invalid="ignore"):
        bandwidth[window - 1 :] = np.where(
            valid_mid != 0.0,
            (valid_upper - valid_lower) / valid_mid,
            np.nan,
        )
        band_span = valid_upper - valid_lower
        percent_b[window - 1 :] = np.where(
            band_span > 0.0,
            (arr[window - 1 :] - valid_lower) / band_span,
            np.nan,
        )

    return BollingerBands(
        upper=upper,
        middle=middle,
        lower=lower,
        bandwidth=bandwidth,
        percent_b=percent_b,
    )


def macd(
    prices: Sequence[float] | np.ndarray,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> MACDResult:
    """Compute Moving Average Convergence Divergence (MACD)."""
    arr = _to_1d_float_array(prices, "prices")
    _validate_window(fast, "fast")
    _validate_window(slow, "slow")
    _validate_window(signal, "signal")
    if fast >= slow:
        raise ValueError("fast window must be strictly smaller than slow window.")

    fast_ema = ema(arr, fast)
    slow_ema = ema(arr, slow)
    macd_line = fast_ema - slow_ema
    signal_line = np.full(arr.size, np.nan, dtype=np.float64)

    valid_start = slow - 1
    if arr.size - valid_start >= signal:
        signal_line[valid_start:] = ema(macd_line[valid_start:], signal)

    histogram = macd_line - signal_line
    return MACDResult(macd_line=macd_line, signal_line=signal_line, histogram=histogram)


def atr(
    highs: Sequence[float] | np.ndarray,
    lows: Sequence[float] | np.ndarray,
    closes: Sequence[float] | np.ndarray,
    window: int = 14,
) -> np.ndarray:
    """Compute Wilder's Average True Range (ATR)."""
    high_arr = _to_1d_float_array(highs, "highs")
    low_arr = _to_1d_float_array(lows, "lows")
    close_arr = _to_1d_float_array(closes, "closes")
    if not (high_arr.size == low_arr.size == close_arr.size):
        raise ValueError("highs, lows, and closes must have equal length.")
    _validate_window(window)

    n = close_arr.size
    true_range = np.empty(n, dtype=np.float64)
    true_range[0] = float(high_arr[0] - low_arr[0])
    if n > 1:
        hl = high_arr[1:] - low_arr[1:]
        hc = np.abs(high_arr[1:] - close_arr[:-1])
        lc = np.abs(low_arr[1:] - close_arr[:-1])
        true_range[1:] = np.maximum(hl, np.maximum(hc, lc))

    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out

    out[window - 1] = float(np.mean(true_range[:window]))
    for idx in range(window, n):
        out[idx] = ((float(out[idx - 1]) * (window - 1)) + float(true_range[idx])) / window
    return out
