"""
core/indicators.py — Technical indicator computation.

Ported from notebook Cell 6. Computes 9 indicators with
adaptive periods per timeframe. Operates on a single OHLCV DataFrame.
"""

import numpy as np
import pandas as pd
import ta

from config import FEATURE_COLS

# Adaptive period multipliers per timeframe
_TF_MULTIPLIERS = {
    "1d": 1.0,
    "4h": 0.8,
    "1h": 0.6,
    "15m": 0.5,
}


def compute_indicators(df: pd.DataFrame, timeframe: str = "1d") -> pd.DataFrame:
    """
    Compute all 9 indicators on an OHLCV DataFrame.

    Indicator periods scale down for shorter timeframes so signals
    remain responsive without excessive lag.

    Returns a copy of the DataFrame with indicator columns appended.
    NaN rows (from lookback warm-up) are dropped before returning.
    """
    d = df.copy()
    m = _TF_MULTIPLIERS.get(timeframe, 1.0)

    rsi_period         = max(int(14 * m), 5)
    macd_fast          = max(int(12 * m), 5)
    macd_slow          = max(int(26 * m), 10)
    macd_signal        = max(int(9 * m), 3)
    bb_period          = max(int(20 * m), 8)
    atr_period         = max(int(14 * m), 5)
    stoch_period       = max(int(14 * m), 5)
    adx_period         = max(int(14 * m), 5)
    ema_fast           = max(int(9 * m), 3)
    ema_slow           = max(int(21 * m), 8)
    obv_roc_period     = max(int(10 * m), 3)
    vwap_period        = max(int(20 * m), 8)
    vol_window         = max(int(20 * m), 5)

    # 1. RSI
    d["rsi"] = ta.momentum.RSIIndicator(d["close"], window=rsi_period).rsi()

    # 2. MACD Histogram
    macd = ta.trend.MACD(
        d["close"],
        window_slow=macd_slow,
        window_fast=macd_fast,
        window_sign=macd_signal,
    )
    d["macd_hist"] = macd.macd_diff()

    # 3. Bollinger %B
    bb = ta.volatility.BollingerBands(d["close"], window=bb_period, window_dev=2)
    d["bb_pctb"] = bb.bollinger_pband()

    # 4. ATR (normalized by close price)
    d["atr"] = ta.volatility.AverageTrueRange(
        d["high"], d["low"], d["close"], window=atr_period
    ).average_true_range()
    d["atr_norm"] = d["atr"] / d["close"]

    # 5. OBV Rate-of-Change
    d["obv"] = ta.volume.OnBalanceVolumeIndicator(
        d["close"], d["volume"]
    ).on_balance_volume()
    d["obv_roc"] = d["obv"].pct_change(periods=obv_roc_period) * 100

    # 6. Stochastic %K
    stoch = ta.momentum.StochasticOscillator(
        d["high"], d["low"], d["close"],
        window=stoch_period, smooth_window=3,
    )
    d["stoch_k"] = stoch.stoch()

    # 7. ADX
    d["adx"] = ta.trend.ADXIndicator(
        d["high"], d["low"], d["close"], window=adx_period
    ).adx()

    # 8. Rolling VWAP Deviation
    typical_price = (d["high"] + d["low"] + d["close"]) / 3
    d["vwap"] = (
        (typical_price * d["volume"]).rolling(vwap_period).sum()
        / d["volume"].rolling(vwap_period).sum()
    )
    d["vwap_dev"] = (d["close"] - d["vwap"]) / d["vwap"] * 100

    # 9. EMA Crossover signal
    d["ema_fast_val"] = d["close"].ewm(span=ema_fast, adjust=False).mean()
    d["ema_slow_val"] = d["close"].ewm(span=ema_slow, adjust=False).mean()
    d["ema_cross"] = (d["ema_fast_val"] - d["ema_slow_val"]) / d["close"] * 100

    # Log return + realized volatility (used by HMM + signal scoring)
    d["log_return"] = np.log(d["close"] / d["close"].shift(1))
    annualization = 252 * (1.0 / m)
    d["realized_vol"] = d["log_return"].rolling(vol_window).std() * np.sqrt(annualization)

    # Clean up infinities then drop NaN rows from warm-up period
    d.replace([np.inf, -np.inf], np.nan, inplace=True)
    d.dropna(subset=FEATURE_COLS, inplace=True)

    return d


def compute_indicator_score(row: pd.Series) -> float:
    """
    Compute a normalized indicator score in [-1, +1].

    Each of the 9 indicators casts a vote:
      +1.0  strongly bullish
      +0.5  mildly bullish
       0.0  neutral
      -0.5  mildly bearish
      -1.0  strongly bearish

    Returns the sum divided by 9 (max possible score).
    """
    score = 0.0

    # 1. RSI
    rsi = row["rsi"]
    if rsi < 30:
        score += 1.0
    elif rsi < 40:
        score += 0.5
    elif rsi > 75:
        score -= 1.0
    elif rsi > 65:
        score -= 0.5

    # 2. MACD Histogram (direction + magnitude capped at 1)
    mh = row["macd_hist"]
    if mh > 0:
        score += min(1.0, abs(mh) * 50)
    else:
        score -= min(1.0, abs(mh) * 50)

    # 3. Bollinger %B
    bb = row["bb_pctb"]
    if bb < 0.15:
        score += 1.0
    elif bb < 0.30:
        score += 0.5
    elif bb > 0.85:
        score -= 1.0
    elif bb > 0.70:
        score -= 0.5

    # 4. ATR (low vol = safer entry, high vol = caution)
    atr = row["atr_norm"]
    if atr < 0.015:
        score += 0.5
    elif atr > 0.04:
        score -= 0.5

    # 5. OBV ROC
    obv = row["obv_roc"]
    if obv > 2:
        score += 1.0
    elif obv > 0:
        score += 0.3
    elif obv < -2:
        score -= 1.0
    elif obv < 0:
        score -= 0.3

    # 6. Stochastic %K
    sk = row["stoch_k"]
    if sk < 20:
        score += 1.0
    elif sk < 30:
        score += 0.5
    elif sk > 80:
        score -= 1.0
    elif sk > 70:
        score -= 0.5

    # 7. ADX (trend strength, direction-adjusted)
    adx = row["adx"]
    log_ret_sign = np.sign(row["log_return"]) if row["log_return"] != 0 else 0
    if adx > 30:
        score += 0.3 * log_ret_sign
    elif adx > 20:
        score += 0.15 * log_ret_sign

    # 8. VWAP Deviation
    vd = row["vwap_dev"]
    if vd < -1.5:
        score += 1.0
    elif vd < -0.5:
        score += 0.5
    elif vd > 1.5:
        score -= 1.0
    elif vd > 0.5:
        score -= 0.5

    # 9. EMA Cross
    ec = row["ema_cross"]
    if ec > 0.1:
        score += 1.0
    elif ec > 0:
        score += 0.3
    elif ec < -0.1:
        score -= 1.0
    elif ec < 0:
        score -= 0.3

    return score / 9.0  # Normalize to [-1, +1]
