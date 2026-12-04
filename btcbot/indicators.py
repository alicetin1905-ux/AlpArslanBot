"""Technical indicators on pandas Series / DataFrames."""
from __future__ import annotations

import numpy as np
import pandas as pd


def clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, float("nan"))
    return (100 - 100 / (1 + rs)).fillna(100.0)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(series, fast) - ema(series, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    prev_close = df["close"].shift(1).to_numpy(float)
    with np.errstate(invalid="ignore"):
        tr = np.fmax.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])
    tr = pd.Series(tr, index=df.index)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index (trend strength, 0..100)."""
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = atr(df, 1)  # true range (alpha=1 -> no smoothing)
    tr_s = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / tr_s
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / tr_s
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di)).fillna(0.0)
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def zscore(history, value: float, min_len: int = 10) -> float | None:
    """How many standard deviations `value` is from the mean of `history`."""
    s = pd.Series(history, dtype=float).dropna()
    if len(s) < min_len:
        return None
    std = s.std()
    if not std or std != std:  # 0 or NaN
        return 0.0
    return float((value - s.mean()) / std)


def percentile_rank(history, value: float) -> float:
    s = pd.Series(history, dtype=float).dropna()
    return float((s < value).mean()) if len(s) else 0.5


def vol_norm(history, value: float, min_len: int = 10) -> float | None:
    """`value` in units of the typical size of `history` (RMS around zero).

    Unlike a z-score this keeps the direction of a persistent trend: a steady
    +1% per window stays positive instead of becoming "average" (0).
    """
    s = pd.Series(history, dtype=float).dropna()
    if len(s) < min_len:
        return None
    rms = float((s ** 2).mean() ** 0.5)
    return 0.0 if rms == 0 else float(value / rms)
