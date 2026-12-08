# pages/1_Breakout_Scanner.py
import streamlit as st
import pandas as pd
import numpy as np
from utils import (
    load_daily, enrich_daily, detect_swings, calc_cpr,
    cpr_trend, latest_cpr_trend, breakout_tags
)

st.set_page_config(page_title="Complete Breakout Scanner", layout="wide")

# ----------------------------------------------------------------------------
# Tunables
# ----------------------------------------------------------------------------
MACD_SIGNAL_LOOKBACK = 10   # bars after a MACD cross during which the signal candle's high/low is watched
NEXT_DAY_MIN_SCORE = 65     # min score for a POTENTIAL_OPEN_LOW / POTENTIAL_OPEN_HIGH label
NEXT_DAY_MARGIN = 10        # winning side must lead the other side by this many points
SCAN_CACHE_TTL = 900        # seconds a per-symbol scan result is cached


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def _num(x, default=0.0):
    """Float or default (NaN / None / non-numeric -> default)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    return x if np.isfinite(x) else default


def _r(x, nd=2):
    """round() that tolerates NaN / None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return round(x, nd) if np.isfinite(x) else np.nan


# ----------------------------------------------------------------------------
# NEXT-DAY  O=L (low = open, bullish)  /  O=H (high = open, bearish)  POTENTIAL
# ----------------------------------------------------------------------------
def add_next_day_open_potential(df, *, bullish_ema, bearish_ema, vol_strong,
                                breakout, breakdown, hidden_acc, hidden_dist):
    """
    Scores today's candle for how likely the NEXT session is to open at its low
    (O=L -> BUY) or open at its high (O=H -> SELL).
    Also flags whether TODAY itself was an O=L / O=H candle.
    """
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    body = (df["Close"] - df["Open"]).abs()
    top = df[["Open", "Close"]].max(axis=1)
    bottom = df[["Open", "Close"]].min(axis=1)

    df["CLOSE_POSITION"] = (df["Close"] - df["Low"]) / rng
    df["BODY_SIZE"] = body / rng
    df["UPPER_WICK_PCT"] = (df["High"] - top) / rng
    df["LOWER_WICK_PCT"] = (bottom - df["Low"]) / rng

    bullish_candle = df["Close"] > df["Open"]
    bearish_candle = df["Close"] < df["Open"]

    avg_body20 = body.rolling(20, min_periods=1).mean()

    # Simple order-block proxy: opposite candle followed by a strong engulfing close
    bullish_ob = (
        (df["Close"].shift(1) < df["Open"].shift(1)) & bullish_candle &
        (df["Close"] > df["High"].shift(1)) & (body > 1.2 * avg_body20)
    )
    bearish_ob = (
        (df["Close"].shift(1) > df["Open"].shift(1)) & bearish_candle &
        (df["Close"] < df["Low"].shift(1)) & (body > 1.2 * avg_body20)
    )

    # ---- Today's actual O=L / O=H candle (tick-tolerant) ----
    tol = (df["Open"] * 0.0005).clip(lower=0.05)
    df["OL_TODAY"] = ((df["Open"] - df["Low"]).abs() <= tol) & bullish_candle
    df["OH_TODAY"] = ((df["High"] - df["Open"]).abs() <= tol) & bearish_candle

    # ---- Scores ----
    ol = pd.Series(0, index=df.index, dtype=int)
    oh = pd.Series(0, index=df.index, dtype=int)

    up2 = (df["Close"] > df["Close"].shift(1)) & (df["Close"].shift(1) > df["Close"].shift(2))
    dn2 = (df["Close"] < df["Close"].shift(1)) & (df["Close"].shift(1) < df["Close"].shift(2))

    for mask, pts in [
        (df["CLOSE_POSITION"] >= 0.80, 20),
        (bullish_candle & (df["BODY_SIZE"] >= 0.50), 10),
        (df["UPPER_WICK_PCT"] <= 0.15, 10),
        (bullish_ema, 15),
        (vol_strong, 10),
        (breakout, 10),
        (hidden_acc, 10),
        (bullish_ob, 5),
        (up2, 10),
    ]:
        ol += mask.fillna(False).astype(int) * pts

    for mask, pts in [
        (df["CLOSE_POSITION"] <= 0.20, 20),
        (bearish_candle & (df["BODY_SIZE"] >= 0.50), 10),
        (df["LOWER_WICK_PCT"] <= 0.15, 10),
        (bearish_ema, 15),
        (vol_strong, 10),
        (breakdown, 10),
        (hidden_dist, 10),
        (bearish_ob, 5),
        (dn2, 10),
    ]:
        oh += mask.fillna(False).astype(int) * pts

    df["NEXT_DAY_OL_SCORE"] = ol
    df["NEXT_DAY_OH_SCORE"] = oh

    df["NEXT_DAY_PREDICTION"] = np.select(
        [
            (ol >= NEXT_DAY_MIN_SCORE) & (ol >= oh + NEXT_DAY_MARGIN),
            (oh >= NEXT_DAY_MIN_SCORE) & (oh >= ol + NEXT_DAY_MARGIN),
        ],
        ["POTENTIAL_OPEN_LOW", "POTENTIAL_OPEN_HIGH"],
        default="NO_CLEAR_PREDICTION",
    )
    df["NEXT_DAY_PREDICTION_SCORE"] = np.maximum(ol, oh)

    is_low = df["NEXT_DAY_PREDICTION"].eq("POTENTIAL_OPEN_LOW")
    is_high = df["NEXT_DAY_PREDICTION"].eq("POTENTIAL_OPEN_HIGH")

    df["OH_LOW_BUY_SIGNAL"] = np.select(
        [is_low & (ol >= 85), is_low & (ol >= 75), is_low & (ol >= 65), is_low & (ol >= 50)],
        ["STRONG_BUY", "HIGH_POTENTIAL_BUY", "POTENTIAL_BUY", "WATCH_BUY"],
        default="NO_BUY",
    )
    df["OH_HIGH_SELL_SIGNAL"] = np.select(
        [is_high & (oh >= 85), is_high & (oh >= 75), is_high & (oh >= 65), is_high & (oh >= 50)],
        ["STRONG_SELL", "HIGH_POTENTIAL_SELL", "POTENTIAL_SELL", "WATCH_SELL"],
        default="NO_SELL",
    )

    # plain numpy string arrays avoid np.select dtype problems
    buy_txt = (df["OH_LOW_BUY_SIGNAL"] + " (" + ol.astype(str) + "/100)").to_numpy()
    sell_txt = (df["OH_HIGH_SELL_SIGNAL"] + " (" + oh.astype(str) + "/100)").to_numpy()
    neu_txt = ("NEUTRAL (" + df["NEXT_DAY_PREDICTION_SCORE"].astype(str) + "/100)").to_numpy()

    df["NEXT_DAY_SIGNAL_WITH_SCORE"] = np.select(
        [df["OH_LOW_BUY_SIGNAL"].ne("NO_BUY").to_numpy(),
         df["OH_HIGH_SELL_SIGNAL"].ne("NO_SELL").to_numpy()],
        [buy_txt, sell_txt],
        default=neu_txt,
    )
    return df


# ----------------------------------------------------------------------------
# Main indicator / signal builder
# ----------------------------------------------------------------------------
def add_macd_cpr_signal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ================= EMA / MACD =================
    df["EMA_7"] = df["Close"].ewm(span=7, adjust=False).mean()
    df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
    df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA_200"] = df["Close"].ewm(span=200, adjust=False).mean()

    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_SIGNAL_LINE"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL_LINE"]

    df["MACD_BULL_CROSS"] = (
        (df["MACD"] > df["MACD_SIGNAL_LINE"]) &
        (df["MACD"].shift(1) <= df["MACD_SIGNAL_LINE"].shift(1))
    )
    df["MACD_BEAR_CROSS"] = (
        (df["MACD"] < df["MACD_SIGNAL_LINE"]) &
        (df["MACD"].shift(1) >= df["MACD_SIGNAL_LINE"].shift(1))
    )

    df["MACD_SIGNAL"] = np.select(
        [df["MACD_BULL_CROSS"], df["MACD_BEAR_CROSS"]],
        ["MACD_BUY", "MACD_SELL"],
        default="NO_TRADE"
    )

    # ================= BASIC LEVELS =================
    df["PREV_HIGH"] = df["High"].shift(1)
    df["PREV_LOW"] = df["Low"].shift(1)
    df["PREV_CLOSE"] = df["Close"].shift(1)

    df["RANGE"] = (df["High"] - df["Low"]).replace(0, np.nan)

    if "TR" in df.columns:
        df["ATR_14"] = df["TR"].rolling(14, min_periods=1).mean()
    else:
        df["ATR_14"] = df["RANGE"].rolling(14, min_periods=1).mean()

    # ================= CPR =================
    prev_pivot = (df["PREV_HIGH"] + df["PREV_LOW"] + df["PREV_CLOSE"]) / 3
    raw_bc = (df["PREV_HIGH"] + df["PREV_LOW"]) / 2
    raw_tc = prev_pivot + (prev_pivot - raw_bc)

    df["CPR_BC"] = pd.concat([raw_bc, raw_tc], axis=1).min(axis=1)
    df["CPR_TC"] = pd.concat([raw_bc, raw_tc], axis=1).max(axis=1)
    df["CPR_WIDTH"] = (df["CPR_TC"] - df["CPR_BC"]).abs()
    df["CPR_AVG_10"] = df["CPR_WIDTH"].rolling(10, min_periods=1).mean()
    df["NARROW_CPR"] = df["CPR_WIDTH"] < df["CPR_AVG_10"]

    # ================= PRICE + VOLUME BREAKOUT =================
    vol_avg = df["Volume"].rolling(20, min_periods=1).mean().shift(1)
    vol_avg = vol_avg.fillna(df["Volume"])

    body = (df["Close"] - df["Open"]).abs()

    price_breakout = (
        (df["Close"] > df["PREV_HIGH"]) &
        (df["Close"] > df["Open"]) &
        (body > 0.4 * df["RANGE"])
    )
    price_breakdown = (
        (df["Close"] < df["PREV_LOW"]) &
        (df["Close"] < df["Open"]) &
        (body > 0.4 * df["RANGE"])
    )

    pv_breakout = price_breakout & (df["Volume"] >= 1.2 * vol_avg)
    pv_breakdown = price_breakdown & (df["Volume"] >= 1.2 * vol_avg)
    pv_strong_breakout = price_breakout & (df["Volume"] >= 1.5 * vol_avg)
    pv_strong_breakdown = price_breakdown & (df["Volume"] >= 1.5 * vol_avg)

    if "Last_Swing_High" in df.columns:
        swing_high_breakout = df["Last_Swing_High"].notna() & (df["Close"] >= df["Last_Swing_High"])
    else:
        swing_high_breakout = pd.Series(False, index=df.index)

    if "Last_Swing_Low" in df.columns:
        swing_low_breakdown = df["Last_Swing_Low"].notna() & (df["Close"] <= df["Last_Swing_Low"])
    else:
        swing_low_breakdown = pd.Series(False, index=df.index)

    # ================= MACD SIGNAL-CANDLE BREAKOUT / BREAKDOWN =================
    # MACD_SELL candle's HIGH broken upward  -> failed sell / bullish reversal
    # MACD_BUY  candle's LOW  broken downward -> failed buy  / bearish reversal
    pos = pd.Series(np.arange(len(df), dtype=float), index=df.index)
    last_buy_pos = pos.where(df["MACD_BULL_CROSS"]).ffill()
    last_sell_pos = pos.where(df["MACD_BEAR_CROSS"]).ffill()

    # Levels and state as known at the PREVIOUS bar (the signal candle itself is excluded)
    df["MACD_SELL_HIGH_LEVEL"] = df["High"].where(df["MACD_BEAR_CROSS"]).ffill().shift(1)
    df["MACD_BUY_LOW_LEVEL"] = df["Low"].where(df["MACD_BULL_CROSS"]).ffill().shift(1)

    sell_active_prev = (last_sell_pos.fillna(-1) > last_buy_pos.fillna(-1)).shift(1, fill_value=False)
    buy_active_prev = (last_buy_pos.fillna(-1) > last_sell_pos.fillna(-1)).shift(1, fill_value=False)

    bars_since_sell_prev = (pos - last_sell_pos).shift(1)
    bars_since_buy_prev = (pos - last_buy_pos).shift(1)

    macd_sell_high_bo = (
        sell_active_prev &
        (bars_since_sell_prev <= MACD_SIGNAL_LOOKBACK) &
        (df["Close"] > df["MACD_SELL_HIGH_LEVEL"]) &
        (df["Close"].shift(1) <= df["MACD_SELL_HIGH_LEVEL"])      # fresh break only
    ).fillna(False)

    macd_buy_low_bd = (
        buy_active_prev &
        (bars_since_buy_prev <= MACD_SIGNAL_LOOKBACK) &
        (df["Close"] < df["MACD_BUY_LOW_LEVEL"]) &
        (df["Close"].shift(1) >= df["MACD_BUY_LOW_LEVEL"])        # fresh break only
    ).fillna(False)

    df["MACD_SELL_HIGH_BO"] = macd_sell_high_bo
    df["MACD_BUY_LOW_BD"] = macd_buy_low_bd
    df["MACD_REVERSAL_SIGNAL"] = np.select(
        [macd_sell_high_bo, macd_buy_low_bd],
        ["MACD_SELL_HIGH_BREAKOUT", "MACD_BUY_LOW_BREAKDOWN"],
        default="NONE",
    )
    df["MACD_REVERSAL_VOL_OK"] = (
        (macd_sell_high_bo | macd_buy_low_bd) & (df["Volume"] >= 1.2 * vol_avg)
    )

    # ================= MACD DIVERGENCE =================
    df["PRICE_LOWER_LOW"] = df["Low"] < df["Low"].rolling(5).min().shift(1)
    df["MACD_HIGHER_LOW"] = df["MACD"] > df["MACD"].rolling(5).min().shift(1)
    df["BULLISH_DIVERGENCE"] = df["PRICE_LOWER_LOW"] & df["MACD_HIGHER_LOW"]

    df["PRICE_HIGHER_HIGH"] = df["High"] > df["High"].rolling(5).max().shift(1)
    df["MACD_LOWER_HIGH"] = df["MACD"] < df["MACD"].rolling(5).max().shift(1)
    df["BEARISH_DIVERGENCE"] = df["PRICE_HIGHER_HIGH"] & df["MACD_LOWER_HIGH"]

    bullish_context = (
        pv_breakout | pv_strong_breakout | swing_high_breakout |
        ((df["Close"] > df["PREV_HIGH"]) & (df["Close"] > df["Open"]))
    )
    bearish_context = (
        pv_breakdown | pv_strong_breakdown | swing_low_breakdown |
        ((df["Close"] < df["PREV_LOW"]) & (df["Close"] < df["Open"]))
    )

    cpr_buy = df["MACD_BULL_CROSS"] & (df["Close"] > df["CPR_TC"]) & bullish_context
    cpr_sell = df["MACD_BEAR_CROSS"] & (df["Close"] < df["CPR_BC"]) & bearish_context

    bullish_divergence_confirmed = (
        df["BULLISH_DIVERGENCE"] & (df["Close"] > df["Open"]) &
        (df["Close"] > df["CPR_TC"]) & bullish_context
    )
    bearish_divergence_confirmed = (
        df["BEARISH_DIVERGENCE"] & (df["Close"] < df["Open"]) &
        (df["Close"] < df["CPR_BC"]) & bearish_context
    )

    cpr_buy_confirmed = cpr_buy & ~bearish_context
    cpr_sell_confirmed = cpr_sell & ~bullish_context

    buy_case = (cpr_buy_confirmed | bullish_divergence_confirmed) & ~bearish_context
    sell_case = (cpr_sell_confirmed | bearish_divergence_confirmed) & ~bullish_context

    df["CPR_SIGNAL"] = np.select(
        [cpr_buy_confirmed, cpr_sell_confirmed],
        ["CPR_BUY", "CPR_SELL"],
        default="NO_CPR_TRADE"
    )

    # ================= ENTRY / PREDICTED RANGE =================
    df["Open_diff"] = abs(df["Open"] - df["PREV_HIGH"])
    df["MY_Entry_Zone"] = np.nan
    df.loc[df["Open"] > df["PREV_HIGH"], "MY_Entry_Zone"] = df["PREV_HIGH"] - df["Open_diff"]
    df.loc[df["Open"] < df["PREV_LOW"], "MY_Entry_Zone"] = df["PREV_LOW"] - df["Open_diff"]

    atr_fallback = (
        df["ATR_14"]
        .fillna(df["RANGE"].rolling(14, min_periods=1).mean())
        .fillna(df["RANGE"])
    )

    baseline_low_base = pd.concat([df["Open"], df["PREV_LOW"], df["PREV_CLOSE"]], axis=1).min(axis=1)
    baseline_high_base = pd.concat([df["Open"], df["PREV_CLOSE"]], axis=1).max(axis=1)

    df["PREDICTED_LOW"] = (baseline_low_base - atr_fallback * 0.40).round(2)
    df["PREDICTED_HIGH"] = (baseline_high_base + atr_fallback * 1.00).round(2)

    buy_low_raw = df["CPR_TC"].where(df["CPR_TC"].notna(), df["Close"]) - (df["ATR_14"] * 0.40)
    buy_high_raw = df["Close"] + (df["ATR_14"] * 1.20)

    df.loc[buy_case, "PREDICTED_LOW"] = np.minimum(buy_low_raw[buy_case], buy_high_raw[buy_case]).round(2)
    df.loc[buy_case, "PREDICTED_HIGH"] = np.maximum(buy_low_raw[buy_case], buy_high_raw[buy_case]).round(2)

    sell_high_raw = np.maximum(
        df["CPR_BC"].where(df["CPR_BC"].notna(), df["Close"]) + df["ATR_14"] * 0.40,
        df["Close"]
    )
    sell_low_raw = df["Close"] - (df["ATR_14"] * 1.20)

    df.loc[sell_case, "PREDICTED_LOW"] = np.minimum(sell_low_raw[sell_case], sell_high_raw[sell_case]).round(2)
    df.loc[sell_case, "PREDICTED_HIGH"] = np.maximum(sell_low_raw[sell_case], sell_high_raw[sell_case]).round(2)

    df["MACD_CPR_SIGNAL"] = np.select(
        [buy_case, sell_case],
        ["BUY_LOW_TO_HIGH", "SELL_HIGH_TO_LOW"],
        default="NO_TRADE"
    )

    # ================= DONCHIAN CHANNEL =================
    df["DC_Upper"] = df["High"].rolling(10).max().shift(1)
    df["DC_Lower"] = df["Low"].rolling(10).min().shift(1)
    df["DC_Middle"] = (df["DC_Upper"] + df["DC_Lower"]) / 2

    df["LONG_STRONG_BUY"] = (
        (df["Close"] > df["DC_Upper"]) &
        (df["Volume"] > 1.5 * vol_avg) &
        (df["Close"] > df["EMA_20"])
    )

    # ================= EMA SMART MOVE =================
    ema_smart_buy = (
        (df["Close"] > df["EMA_7"]) & (df["EMA_7"] > df["EMA_20"]) &
        (df["EMA_20"] > df["EMA_50"]) & (df["EMA_50"] > df["EMA_200"]) &
        (df["EMA_7"] > df["EMA_7"].shift(1)) &
        (df["EMA_20"] > df["EMA_20"].shift(1)) &
        (df["EMA_50"] > df["EMA_50"].shift(1)) &
        (df["Volume"] > 1.2 * vol_avg) & (df["Close"] > df["Open"])
    )
    ema_smart_sell = (
        (df["Close"] < df["EMA_7"]) & (df["EMA_7"] < df["EMA_20"]) &
        (df["EMA_20"] < df["EMA_50"]) & (df["EMA_50"] < df["EMA_200"]) &
        (df["EMA_7"] < df["EMA_7"].shift(1)) &
        (df["EMA_20"] < df["EMA_20"].shift(1)) &
        (df["EMA_50"] < df["EMA_50"].shift(1)) &
        (df["Volume"] > 1.2 * vol_avg) & (df["Close"] < df["Open"])
    )

    df["EMA_SMARTMOVE_SIGNAL"] = np.select(
        [ema_smart_buy.fillna(False), ema_smart_sell.fillna(False)],
        ["LONG BUY", "LONG SELL"],
        default="WAIT"
    )

    # ================= SMART SIGNAL =================
    df["BODY"] = (df["Close"] - df["Open"]).abs()
    df["avg_body20"] = df["BODY"].rolling(20, min_periods=1).mean()

    df["prev20_high"] = df["High"].rolling(20).max().shift(1)
    df["prev50_high"] = df["High"].rolling(50).max().shift(1)
    df["prev_252_high"] = df["High"].rolling(252).max().shift(1)

    df["prev20_low"] = df["Low"].rolling(20).min().shift(1)
    df["prev50_low"] = df["Low"].rolling(50).min().shift(1)
    df["prev_252_low"] = df["Low"].rolling(252).min().shift(1)

    bullish = df["Close"] > df["Open"]
    bearish = df["Close"] < df["Open"]

    close_near_high = df["Close"] >= df["High"] - (0.25 * df["RANGE"])
    close_near_low = df["Close"] <= df["Low"] + (0.25 * df["RANGE"])

    uptrend = (df["Close"] > df["EMA_20"]) & (df["EMA_20"] > df["EMA_50"])
    downtrend = (df["Close"] < df["EMA_20"]) & (df["EMA_20"] < df["EMA_50"])

    long_term_uptrend = (df["Close"] > df["EMA_200"]) & (df["EMA_20"] > df["EMA_50"])
    long_term_downtrend = (df["Close"] < df["EMA_200"]) & (df["EMA_20"] < df["EMA_50"])

    breakout20 = df["Close"] > df["prev20_high"]
    breakout50 = df["Close"] > df["prev50_high"]
    breakout_52w = df["Close"] > df["prev_252_high"]

    breakdown20 = df["Close"] < df["prev20_low"]
    breakdown50 = df["Close"] < df["prev50_low"]
    breakdown_52w = df["Close"] < df["prev_252_low"]

    vol_above_avg = df["Volume"] > vol_avg
    vol_spike = df["Volume"] > 1.5 * vol_avg
    vol_big_spike = df["Volume"] > 2.0 * vol_avg

    accumulation_day = bullish & close_near_high & (df["Volume"] > 1.3 * vol_avg)
    institutional_accumulation = accumulation_day.rolling(10, min_periods=1).sum() >= 3

    distribution_day = bearish & close_near_low & (df["Volume"] > 1.3 * vol_avg)
    institutional_distribution = distribution_day.rolling(10, min_periods=1).sum() >= 3

    near_52w_high = df["Close"] >= 0.90 * df["prev_252_high"]
    near_52w_low = df["Close"] <= 1.10 * df["prev_252_low"]

    rejected_price_zone = (
        (
            (df["High"] >= df["EMA_20"] * 0.99) &
            (df["Close"] < df["EMA_20"]) &
            bearish
        ).rolling(15, min_periods=1).sum() >= 2
    )

    # ================= BUY SCORE =================
    df["New_Buy_Score"] = 0
    for mask, points in [
        (df["Close"] > df["EMA_20"], 1),
        (df["EMA_20"] > df["EMA_50"], 1),
        (df["Close"] > df["EMA_200"], 1),
        (breakout20, 2),
        (breakout50, 2),
        (vol_above_avg, 1),
        (vol_spike, 2),
        (vol_big_spike, 3),
        (bullish & (df["BODY"] > 1.2 * df["avg_body20"]) & close_near_high, 2),
        (institutional_accumulation, 2),
        (near_52w_high, 1),
        (breakout_52w, 3),
    ]:
        df.loc[mask.fillna(False), "New_Buy_Score"] += points

    # ================= SELL SCORE =================
    df["New_Sell_Score"] = 0
    for mask, points in [
        (df["Close"] < df["EMA_20"], 1),
        (df["EMA_20"] < df["EMA_50"], 1),
        (df["Close"] < df["EMA_200"], 1),
        (breakdown20, 2),
        (breakdown50, 2),
        (vol_above_avg, 1),
        (vol_spike, 2),
        (vol_big_spike, 3),
        (bearish & (df["BODY"] > 1.2 * df["avg_body20"]) & close_near_low, 2),
        (institutional_distribution, 2),
        (rejected_price_zone, 2),
        (near_52w_low, 1),
        (breakdown_52w, 3),
    ]:
        df.loc[mask.fillna(False), "New_Sell_Score"] += points

    # ================= FINAL SIGNALS =================
    multibagger_watch = (
        (df["New_Buy_Score"] >= 12) & long_term_uptrend &
        institutional_accumulation & (breakout50 | breakout_52w) & ~downtrend
    )
    strong_buy = (df["New_Buy_Score"] >= 8) & uptrend & breakout20 & vol_spike & ~downtrend
    buy = (df["New_Buy_Score"] >= 5) & uptrend & vol_above_avg & ~downtrend

    crash_watch = (
        (df["New_Sell_Score"] >= 12) & long_term_downtrend &
        institutional_distribution & (breakdown50 | breakdown_52w) & ~uptrend
    )
    strong_sell = (df["New_Sell_Score"] >= 8) & downtrend & breakdown20 & vol_spike & ~uptrend
    sell = (df["New_Sell_Score"] >= 5) & downtrend & vol_above_avg & ~uptrend

    df["New_Sell_Signal"] = np.select(
        [crash_watch, strong_sell, sell],
        ["CRASH_WATCH", "STRONG_SELL", "SELL"],
        default=""
    )

    df["Smart_Signal"] = np.select(
        [multibagger_watch, strong_buy, buy, crash_watch, strong_sell, sell],
        ["MULTIBAGGER_WATCH", "STRONG_BUY", "BUY", "CRASH_WATCH", "STRONG_SELL", "SELL"],
        default="HOLD"
    )

    # ================= NEXT-DAY O=L / O=H POTENTIAL =================
    df = add_next_day_open_potential(
        df,
        bullish_ema=uptrend, bearish_ema=downtrend,
        vol_strong=vol_spike,
        breakout=breakout20, breakdown=breakdown20,
        hidden_acc=institutional_accumulation, hidden_dist=institutional_distribution,
    )

    return df


# ----------------------------------------------------------------------------
# Per-symbol analysis (cached so changing a filter does not re-scan everything)
# ----------------------------------------------------------------------------
@st.cache_data(ttl=SCAN_CACHE_TTL, show_spinner=False)
def analyze_symbol(sym: str):
    d = load_daily(sym)
    if len(d) < 30:
        return None

    d = enrich_daily(d)
    d, sh_str, sl_str = detect_swings(d, left=2, right=2, top_n=5)
    d = add_macd_cpr_signal(d)

    yday = d.iloc[-2]
    dby = d.iloc[-3]
    today = d.iloc[-1]

    y_piv, y_bc, y_tc, R1, S1, R2, S2 = calc_cpr(yday["High"], yday["Low"], yday["Close"])
    dby_piv, dby_bc, dby_tc, *_ = calc_cpr(dby["High"], dby["Low"], dby["Close"])

    cpr_y_trend = cpr_trend(y_piv, y_bc, y_tc, dby_piv, dby_bc, dby_tc)
    latest_tr = latest_cpr_trend(today["Close"], y_bc, y_tc)

    # ---- close near high / low ----
    today_range = today["High"] - today["Low"]
    close_near_high = bool(
        pd.notna(today_range) and today_range > 0
        and ((today["High"] - today["Close"]) / today_range) < 0.25
    )
    close_near_low = bool(
        pd.notna(today_range) and today_range > 0
        and ((today["Close"] - today["Low"]) / today_range) < 0.25
    )

    # ---- 52W proximity ----
    w_high = today["52W_High"]
    w_low = today["52W_Low"]
    near_flag = "—"
    if pd.notna(w_high) and today["Close"] >= 0.98 * w_high:
        near_flag = "Near 52W High"
    elif pd.notna(w_low) and today["Close"] <= 1.02 * w_low:
        near_flag = "Near 52W Low"

    # ---- volume helpers ----
    avg20 = _num(today["AvgVol20"])
    vol5 = d["Volume"].iloc[-6:-1].mean() if len(d) >= 6 else avg20
    vol_ratio = round(today["Volume"] / avg20, 2) if avg20 > 0 else np.nan
    long_strong_buy = bool(today["LONG_STRONG_BUY"])
    ema_smartmove_signal = today["EMA_SMARTMOVE_SIGNAL"]

    # ---- YDAY breakout / breakdown ----
    yday_bo_volume = today["Volume"] > 1.5 * avg20
    yday_breakout = bool(today["Close"] > yday["High"] and yday_bo_volume)
    yday_breakdown = bool(today["Close"] < yday["Low"] and yday_bo_volume)

    recovery_candle = bool(
        close_near_high and today["Volume"] > avg20 and today["Close"] > yday["High"]
    )

    near_yday_breakout = bool(
        today["Close"] < yday["High"]
        and today["Close"] >= 0.98 * yday["High"]
        and today["Volume"] >= 0.8 * avg20
    )
    near_yday_breakdown = bool(
        today["Close"] > yday["Low"]
        and today["Close"] <= 1.02 * yday["Low"]
        and today["Volume"] >= 0.8 * avg20
    )

    # ---- pre-breakout / pre-breakdown ----
    vwroc = _num(today.get("VWROC", 0))
    vpi = _num(today.get("VPI", 0))
    lsh = today.get("Last_Swing_High", np.nan)
    lsl = today.get("Last_Swing_Low", np.nan)

    preBO = bool(
        pd.notna(lsh)
        and today["Close"] < lsh and today["Close"] >= 0.98 * lsh
        and today["Volume"] >= 0.6 * avg20
        and vwroc >= 0.02 and vpi >= 0
        and cpr_y_trend in ["Ascending", "Sideways"]
    )
    preBD = bool(
        pd.notna(lsl)
        and today["Close"] > lsl and today["Close"] <= 1.02 * lsl
        and today["Volume"] >= 0.6 * avg20
        and vwroc <= -0.02 and vpi <= 0
        and cpr_y_trend in ["Descending", "Sideways"]
    )

    # ---- swing confirmed breakout / breakdown ----
    sh_series = d["Swing_High"].dropna()
    sl_series = d["Swing_Low"].dropna()
    recent_swing_high = sh_series.tail(5).max() if not sh_series.empty else np.nan
    recent_swing_low = sl_series.tail(5).min() if not sl_series.empty else np.nan

    swing_BO = bool(
        pd.notna(recent_swing_high)
        and today["Close"] >= recent_swing_high * 0.999
        and today["Volume"] > 1.5 * avg20
        and vwroc > 0.05 and vpi > 0.2
        and cpr_y_trend in ["Ascending", "Sideways"]
    )
    swing_BD = bool(
        pd.notna(recent_swing_low)
        and today["Close"] <= recent_swing_low * 1.001
        and today["Volume"] > 1.5 * avg20
        and vwroc < -0.05 and vpi < -0.2
        and cpr_y_trend in ["Descending", "Sideways"]
    )

    confirmedBO = bool(
        pd.notna(lsh)
        and today["Close"] > lsh
        and today["Volume"] >= 0.6 * avg20
        and vwroc >= 0.02 and vpi >= 0
        and cpr_y_trend in ["Ascending", "Sideways"]
    )
    confirmedBD = bool(   # failed breakout / rejection at swing high
        pd.notna(lsh)
        and today["Close"] < lsh
        and today["High"] >= lsh
        and today["Volume"] >= 0.6 * avg20
        and vwroc <= -0.02 and vpi <= 0
        and cpr_y_trend in ["Descending", "Sideways"]
    )

    # ---- boolean condition map ----
    cond = {
        "Close>YdayHigh": today["Close"] > yday["High"],
        "Close<YdayLow": today["Close"] < yday["Low"],
        "Close>EMA20": today["Close"] > today["EMA20"],
        "Close>EMA7": today["Close"] > today["EMA7"],
        "Close<EMA20": today["Close"] < today["EMA20"],
        "Close<EMA7": today["Close"] < today["EMA7"],
        "Vol>Yday": today["Volume"] > yday["Volume"],
        "Vol>5dAvg": today["Volume"] > vol5,
        "Vol>2x5dAvg": today["Volume"] > 2 * vol5,
    }

    # ---- tags ----
    raw_tags = breakout_tags(today, yday["High"], yday["Low"], y_bc, y_tc)
    tag_parts = [str(raw_tags)] if raw_tags else []
    if yday_breakout:
        tag_parts.append("YDAY_BO")
    if yday_breakdown:
        tag_parts.append("YDAY_BD")
    if near_yday_breakout:
        tag_parts.append("NEAR_YDAY_BO")
    if near_yday_breakdown:
        tag_parts.append("NEAR_YDAY_BD")
    tags = ",".join(filter(None, tag_parts))

    # ---- new signals ----
    macd_rev = today["MACD_REVERSAL_SIGNAL"]
    nd_pred = today["NEXT_DAY_PREDICTION"]

    # ---- score (higher = stronger bullish) ----
    score = 0
    if yday_breakout:
        score += 5
    elif near_yday_breakout:
        score += 2
    if yday_breakdown:
        score -= 5
    elif near_yday_breakdown:
        score -= 2
    if swing_BO:
        score += 4
    if swing_BD:
        score -= 4
    if preBO:
        score += 2
    if preBD:
        score -= 2

    if cond["Close>YdayHigh"]:
        score += 1
    if "CPR_Top" in tags:
        score += 1
    if "Swing" in tags:
        score += 2
    if "52W" in tags:
        score += 2

    if cond["Vol>2x5dAvg"]:
        score += 3
    elif cond["Vol>5dAvg"]:
        score += 2
    elif cond["Vol>Yday"]:
        score += 1

    if cond["Close>EMA20"]:
        score += 1
    if cond["Close>EMA7"]:
        score += 1
    if today["MACD_SIGNAL"] == "MACD_BUY":
        score += 2
    if today["MACD_SIGNAL"] == "MACD_SELL":
        score -= 2
    if today["MACD_CPR_SIGNAL"] == "BUY_LOW_TO_HIGH":
        score += 4
    elif today["MACD_CPR_SIGNAL"] == "SELL_HIGH_TO_LOW":
        score -= 4
    if ema_smartmove_signal == "LONG BUY":
        score += 3
    elif ema_smartmove_signal == "LONG SELL":
        score -= 3

    # NEW: MACD signal-candle breakout / breakdown (+1 more when volume confirms)
    if macd_rev == "MACD_SELL_HIGH_BREAKOUT":
        score += 3 + int(bool(today["MACD_REVERSAL_VOL_OK"]))
    elif macd_rev == "MACD_BUY_LOW_BREAKDOWN":
        score -= 3 + int(bool(today["MACD_REVERSAL_VOL_OK"]))

    # NEW: next-day open potential
    if nd_pred == "POTENTIAL_OPEN_LOW":
        score += 2
    elif nd_pred == "POTENTIAL_OPEN_HIGH":
        score -= 2

    pct_from_yday_high = round((today["Close"] - yday["High"]) / yday["High"] * 100, 2) if yday["High"] else np.nan
    pct_from_yday_low = round((today["Close"] - yday["Low"]) / yday["Low"] * 100, 2) if yday["Low"] else np.nan

    return {
        "Symbol": sym,
        "Open": _r(today["Open"]),
        "Close": round(today["Close"], 2),
        "Yday_High": round(yday["High"], 2),
        "Yday_Low": round(yday["Low"], 2),
        "%_from_YH": pct_from_yday_high,
        "%_from_YL": pct_from_yday_low,
        "MACD_SIGNAL": today["MACD_SIGNAL"],
        "CPR_SIGNAL": today["CPR_SIGNAL"],
        "MACD_CPR_SIGNAL": today["MACD_CPR_SIGNAL"],
        # --- new: MACD signal-candle breakout / breakdown ---
        "MACD_REVERSAL_SIGNAL": macd_rev,
        "MACD_SELL_HIGH_LEVEL": _r(today["MACD_SELL_HIGH_LEVEL"]),
        "MACD_BUY_LOW_LEVEL": _r(today["MACD_BUY_LOW_LEVEL"]),
        "MACD_REVERSAL_VOL_OK": bool(today["MACD_REVERSAL_VOL_OK"]),
        # --- new: next-day potential low=open / high=open ---
        "NEXT_DAY_PREDICTION": nd_pred,
        "NEXT_DAY_SIGNAL_WITH_SCORE": today["NEXT_DAY_SIGNAL_WITH_SCORE"],
        "NEXT_DAY_OL_SCORE": int(today["NEXT_DAY_OL_SCORE"]),
        "NEXT_DAY_OH_SCORE": int(today["NEXT_DAY_OH_SCORE"]),
        "OL_TODAY": bool(today["OL_TODAY"]),
        "OH_TODAY": bool(today["OH_TODAY"]),
        "PREDICTED_LOW": today["PREDICTED_LOW"],
        "PREDICTED_HIGH": today["PREDICTED_HIGH"],
        "Recovery_Candle": recovery_candle,
        "Close_Near_High": close_near_high,
        "Close_Near_Low": close_near_low,
        "MY_Entry_Zone": today["MY_Entry_Zone"],
        "EMA20": round(today["EMA20"], 2),
        "EMA7": round(today["EMA7"], 2),
        "Volume": int(today["Volume"]),
        "AvgVol20": int(avg20),
        "Vol_Ratio": vol_ratio,
        "CPR_Trend": cpr_y_trend,
        "Intraday_CPR": latest_tr,
        "Momentum_Strength": today["Momentum_Strength"],
        "Momentum_Trend": today["Momentum_Trend"],
        "Strong_Resistance": sh_str,
        "Strong_Support": sl_str,
        "Latest_Swing_High": _r(lsh),
        "Latest_Swing_Low": _r(lsl),
        "Near_52W_HighLow": near_flag,
        "52W_High": _r(w_high),
        "52W_Low": _r(w_low),
        "Breakout_Type": tags,
        # boolean flags
        "Yday_Breakout": yday_breakout,
        "Yday_Breakdown": yday_breakdown,
        "Near_Yday_Breakout": near_yday_breakout,
        "Near_Yday_Breakdown": near_yday_breakdown,
        "Yday_BO_Volume": bool(yday_bo_volume),
        "PreBreakout": preBO,
        "PreBreakdown": preBD,
        "Confirmed_Breakout": confirmedBO,
        "Confirmed_Breakdown": confirmedBD,
        "Vol>Yday": bool(cond["Vol>Yday"]),
        "Vol>5dAvg": bool(cond["Vol>5dAvg"]),
        "Vol>2x5dAvg": bool(cond["Vol>2x5dAvg"]),
        "Close>EMA20": bool(cond["Close>EMA20"]),
        "Close>EMA7": bool(cond["Close>EMA7"]),
        "Close<EMA20": bool(cond["Close<EMA20"]),
        "Close<EMA7": bool(cond["Close<EMA7"]),
        "Score": score,
        "LONG_STRONG_BUY": long_strong_buy,
        "Smart_Signal": today["Smart_Signal"],
        "EMA_SMARTMOVE_SIGNAL": ema_smartmove_signal,
    }


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title("📈 Breakout Scanner")

symbols = st.session_state.get("SYMBOLS", [])
if not symbols:
    st.warning("Upload a symbols CSV on the Home page first.")
    st.stop()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Filters")
    if st.button("🔄 Refresh data (clear cache)", use_container_width=True):
        analyze_symbol.clear()
        st.rerun()

    CPR_OPTS = ["Ascending", "Descending", "Sideways"]
    f_cpr = st.multiselect("CPR Trend (y vs dby)", CPR_OPTS, default=CPR_OPTS)
    f_ema = st.multiselect(
        "EMA Filter", ["Close>EMA20", "Close>EMA7", "Close<EMA20", "Close<EMA7"], default=[])
    f_vol = st.multiselect(
        "Volume Filter", ["Vol>Yday", "Vol>5dAvg", "Vol>2x5dAvg"], default=[])
    f_break = st.multiselect(
        "Breakout Type",
        ["Swing", "CPR_Top", "CPR_Bottom", "52W", "PreBreakout", "Confirmed",
         "YDAY_BO", "YDAY_BD", "NEAR_YDAY_BO", "NEAR_YDAY_BD"],
        default=[],
    )
    MOMO_OPTS = ["🔥 Strong Up", "⚠️ Strong Down", "↔️ Mild", "Neutral"]
    f_momo = st.multiselect("Momentum Strength", MOMO_OPTS, default=MOMO_OPTS)
    near_52w = st.multiselect("Near 52W", ["Near 52W High", "Near 52W Low"], default=[])
    f_smart = st.multiselect(
        "Smart Signal",
        ["MULTIBAGGER_WATCH", "STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL", "CRASH_WATCH"],
        default=[],
    )
    f_ema_smart = st.multiselect("EMA Smart Move", ["LONG BUY", "LONG SELL", "WAIT"], default=[])

    st.subheader("🆕 MACD reversal & next-day open")
    f_macd_rev = st.multiselect(
        "MACD signal-candle break",
        ["MACD_SELL_HIGH_BREAKOUT", "MACD_BUY_LOW_BREAKDOWN"],
        default=[],
        help="SELL-high breakout = price closes above the MACD_SELL candle's high (failed sell). "
             "BUY-low breakdown = price closes below the MACD_BUY candle's low (failed buy).",
    )
    f_rev_vol = st.toggle("Require volume ≥ 1.2× avg on the break", value=False)
    f_nextday = st.multiselect(
        "Next-day open potential",
        ["POTENTIAL_OPEN_LOW", "POTENTIAL_OPEN_HIGH", "NO_CLEAR_PREDICTION"],
        default=[],
        help="POTENTIAL_OPEN_LOW = next session may open at its low (bullish). "
             "POTENTIAL_OPEN_HIGH = next session may open at its high (bearish).",
    )
    f_today_oloh = st.multiselect(
        "Today's candle", ["O=L (Open = Low)", "O=H (Open = High)"], default=[])

# ── Scan loop ─────────────────────────────────────────────────────────────────
rows = []
failed = []

with st.status(f"Scanning {len(symbols)} symbols…", expanded=False) as status_box:
    for i, sym in enumerate(symbols):
        status_box.update(label=f"Scanning {sym} ({i + 1}/{len(symbols)})")
        try:
            row = analyze_symbol(sym)
            if row is not None:
                rows.append(row)
        except Exception as e:
            failed.append((sym, str(e)))
    status_box.update(label="Scan complete ✅", state="complete")

# ── Build dataframe ───────────────────────────────────────────────────────────
df = pd.DataFrame(rows)
if df.empty:
    st.error("No data built. Check symbols or try again.")
    if failed:
        with st.expander("Failed symbols"):
            st.write(failed)
    st.stop()

# ── Summary metrics ───────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Scanned", len(df))
col2.metric("YDAY Breakouts", int(df["Yday_Breakout"].sum()), delta_color="normal")
col3.metric("Near YDAY BO", int(df["Near_Yday_Breakout"].sum()))
col4.metric("YDAY Breakdowns", int(df["Yday_Breakdown"].sum()), delta_color="inverse")
col5.metric("Confirmed Swings", int(df["Confirmed_Breakout"].sum()))

n1, n2, n3, n4 = st.columns(4)
n1.metric("MACD_SELL high breakouts", int(df["MACD_REVERSAL_SIGNAL"].eq("MACD_SELL_HIGH_BREAKOUT").sum()))
n2.metric("MACD_BUY low breakdowns", int(df["MACD_REVERSAL_SIGNAL"].eq("MACD_BUY_LOW_BREAKDOWN").sum()),
          delta_color="inverse")
n3.metric("Potential O=L (low=open)", int(df["NEXT_DAY_PREDICTION"].eq("POTENTIAL_OPEN_LOW").sum()))
n4.metric("Potential O=H (high=open)", int(df["NEXT_DAY_PREDICTION"].eq("POTENTIAL_OPEN_HIGH").sum()),
          delta_color="inverse")

# ── Filtering ─────────────────────────────────────────────────────────────────
mask = pd.Series(True, index=df.index)

if f_cpr:
    mask &= df["CPR_Trend"].isin(f_cpr)

BREAK_MAP = {
    "PreBreakout": "PreBreakout",
    "Confirmed": "Confirmed_Breakout",
    "YDAY_BO": "Yday_Breakout",
    "YDAY_BD": "Yday_Breakdown",
    "NEAR_YDAY_BO": "Near_Yday_Breakout",
    "NEAR_YDAY_BD": "Near_Yday_Breakdown",
}
for tag in f_break:
    if tag in BREAK_MAP:
        mask &= df[BREAK_MAP[tag]]
    else:
        mask &= df["Breakout_Type"].str.contains(tag, na=False)

for k in f_ema:
    mask &= df[k]
for k in f_vol:
    mask &= df[k]

if f_momo:
    mask &= df["Momentum_Strength"].isin(f_momo)
if near_52w:
    mask &= df["Near_52W_HighLow"].isin(near_52w)
if f_smart:
    mask &= df["Smart_Signal"].isin(f_smart)
if f_ema_smart:
    mask &= df["EMA_SMARTMOVE_SIGNAL"].isin(f_ema_smart)
if f_macd_rev:
    mask &= df["MACD_REVERSAL_SIGNAL"].isin(f_macd_rev)
if f_rev_vol:
    mask &= df["MACD_REVERSAL_VOL_OK"]
if f_nextday:
    mask &= df["NEXT_DAY_PREDICTION"].isin(f_nextday)
if f_today_oloh:
    today_mask = pd.Series(False, index=df.index)
    if "O=L (Open = Low)" in f_today_oloh:
        today_mask |= df["OL_TODAY"]
    if "O=H (Open = High)" in f_today_oloh:
        today_mask |= df["OH_TODAY"]
    mask &= today_mask

view = (
    df[mask]
    .sort_values(["Score", "Vol_Ratio"], ascending=[False, False])
    .reset_index(drop=True)
)


# ── Styling ───────────────────────────────────────────────────────────────────
def highlight_breakout(row):
    """
    Priority (most actionable first):
      1. Smart_Signal   2. EMA smart move   3. MACD signal-candle break
      4. Raw breakout / breakdown flags     5. Volume + trend fallback
    """
    n = len(row)
    smart = row.get("Smart_Signal", "")
    ema_smart = row.get("EMA_SMARTMOVE_SIGNAL", "")
    macd_rev = row.get("MACD_REVERSAL_SIGNAL", "NONE")

    if smart == "MULTIBAGGER_WATCH":
        return ["background-color:#6A0DAD;color:white;font-weight:bold"] * n
    if smart == "CRASH_WATCH":
        return ["background-color:#4B0000;color:white;font-weight:bold"] * n
    if smart == "STRONG_BUY":
        return ["background-color:#006400;color:white;font-weight:bold"] * n
    if smart == "STRONG_SELL":
        return ["background-color:#8B0000;color:white;font-weight:bold"] * n
    if smart == "BUY":
        return ["background-color:#90EE90;color:black;font-weight:bold"] * n
    if smart == "SELL":
        return ["background-color:#f4cccc;color:black;font-weight:bold"] * n

    if ema_smart == "LONG BUY":
        return ["background-color:#228B22;color:white;font-weight:bold"] * n
    if ema_smart == "LONG SELL":
        return ["background-color:#B22222;color:white;font-weight:bold"] * n

    if macd_rev == "MACD_SELL_HIGH_BREAKOUT":      # bullish reversal
        return ["background-color:#008080;color:white;font-weight:bold"] * n
    if macd_rev == "MACD_BUY_LOW_BREAKDOWN":       # bearish reversal
        return ["background-color:#D2691E;color:white;font-weight:bold"] * n

    if row.get("Yday_Breakout", False):
        return ["background-color:#2E8B57;color:white;font-weight:bold"] * n
    if row.get("Yday_Breakdown", False):
        return ["background-color:#A52A2A;color:white;font-weight:bold"] * n
    if row.get("Confirmed_Breakout", False):
        return ["background-color:#3CB371;color:white;font-weight:bold"] * n
    if row.get("Near_Yday_Breakout", False) or row.get("PreBreakout", False):
        return ["background-color:#FFD580;color:black;font-weight:bold"] * n
    if row.get("Near_Yday_Breakdown", False) or row.get("PreBreakdown", False):
        return ["background-color:#FFB6B6;color:black"] * n
    if row["Volume"] > row["AvgVol20"] and row["Close"] > row["EMA20"] and row["Close"] > row["Yday_High"]:
        return ["background-color:#C6F0C2;color:black"] * n
    if row["Close"] < row["EMA20"] and row["Volume"] < row["AvgVol20"]:
        return ["background-color:#f4cccc;color:black"] * n
    return [""] * n


def color_cpr(val):
    return {"Ascending": "background-color:#ADD8E6",
            "Descending": "background-color:#FFD580",
            "Sideways": "background-color:#E0E0E0"}.get(val, "")


def color_nextday(val):
    if val == "POTENTIAL_OPEN_LOW":
        return "background-color:#1B8A3B;color:white;font-weight:bold"
    if val == "POTENTIAL_OPEN_HIGH":
        return "background-color:#C0392B;color:white;font-weight:bold"
    return ""


DISPLAY_COLS = [
    "Symbol", "Open", "Close", "Yday_High", "Yday_Low",
    "%_from_YH", "%_from_YL",
    "MACD_SIGNAL", "MACD_REVERSAL_SIGNAL", "MACD_SELL_HIGH_LEVEL", "MACD_BUY_LOW_LEVEL",
    "MACD_REVERSAL_VOL_OK",
    "NEXT_DAY_PREDICTION", "NEXT_DAY_SIGNAL_WITH_SCORE", "NEXT_DAY_OL_SCORE", "NEXT_DAY_OH_SCORE",
    "OL_TODAY", "OH_TODAY",
    "CPR_SIGNAL", "MACD_CPR_SIGNAL",
    "PREDICTED_LOW", "PREDICTED_HIGH", "MY_Entry_Zone",
    "EMA20", "EMA7",
    "Volume", "AvgVol20", "Vol_Ratio",
    "CPR_Trend", "Intraday_CPR",
    "Momentum_Strength", "Momentum_Trend",
    "Strong_Resistance", "Strong_Support",
    "Latest_Swing_High", "Latest_Swing_Low",
    "Near_52W_HighLow", "52W_High", "52W_Low",
    "Breakout_Type", "Score",
    "Smart_Signal", "EMA_SMARTMOVE_SIGNAL", "LONG_STRONG_BUY",
    "Yday_Breakout", "Yday_Breakdown",
    "Near_Yday_Breakout", "Near_Yday_Breakdown",
    "Confirmed_Breakout", "PreBreakout", "PreBreakdown",
    "Close_Near_High", "Close_Near_Low", "Recovery_Candle",
]
seen = set()
DISPLAY_COLS = [c for c in DISPLAY_COLS if c in view.columns and not (c in seen or seen.add(c))]

NUM_FMT = {
    "%_from_YH": "{:+.2f}%", "%_from_YL": "{:+.2f}%",
    "PREDICTED_LOW": "{:.2f}", "PREDICTED_HIGH": "{:.2f}", "MY_Entry_Zone": "{:.2f}",
    "MACD_SELL_HIGH_LEVEL": "{:.2f}", "MACD_BUY_LOW_LEVEL": "{:.2f}",
    "Vol_Ratio": "{:.2f}×",
}

st.subheader(f"Results — {len(view)} symbols")

tab_all, tab_ol, tab_oh, tab_rev = st.tabs([
    "📋 All results",
    "🟢 Potential O=L (low = open)",
    "🔴 Potential O=H (high = open)",
    "🔁 MACD signal-candle breaks",
])

with tab_all:
    styled_view = (
        view[DISPLAY_COLS].style
        .apply(highlight_breakout, axis=1)
        .map(color_cpr, subset=["CPR_Trend"])
        .map(color_nextday, subset=["NEXT_DAY_PREDICTION"])
        .format(NUM_FMT, na_rep="—")
    )
    st.dataframe(styled_view, use_container_width=True, height=540)

compact_nd = ["Symbol", "Open", "Close", "NEXT_DAY_SIGNAL_WITH_SCORE", "NEXT_DAY_OL_SCORE",
              "NEXT_DAY_OH_SCORE", "Vol_Ratio", "Smart_Signal", "Score"]
with tab_ol:
    t = view[view["NEXT_DAY_PREDICTION"].eq("POTENTIAL_OPEN_LOW")].sort_values(
        "NEXT_DAY_OL_SCORE", ascending=False)
    st.caption("Bullish close structure — next session may open at its low and trend up (BUY watch).")
    st.dataframe(t[compact_nd], use_container_width=True, hide_index=True)
with tab_oh:
    t = view[view["NEXT_DAY_PREDICTION"].eq("POTENTIAL_OPEN_HIGH")].sort_values(
        "NEXT_DAY_OH_SCORE", ascending=False)
    st.caption("Bearish close structure — next session may open at its high and trend down (SELL watch).")
    st.dataframe(t[compact_nd], use_container_width=True, hide_index=True)
with tab_rev:
    t = view[view["MACD_REVERSAL_SIGNAL"].ne("NONE")]
    st.caption("MACD_SELL_HIGH_BREAKOUT = closed above the MACD_SELL candle's high (bullish). "
               "MACD_BUY_LOW_BREAKDOWN = closed below the MACD_BUY candle's low (bearish).")
    st.dataframe(
        t[["Symbol", "Close", "MACD_REVERSAL_SIGNAL", "MACD_SELL_HIGH_LEVEL", "MACD_BUY_LOW_LEVEL",
           "MACD_REVERSAL_VOL_OK", "Vol_Ratio", "Smart_Signal", "Score"]]
        .style.format(NUM_FMT, na_rep="—"),
        use_container_width=True, hide_index=True,
    )

# ── Failed symbols expander ───────────────────────────────────────────────────
if failed:
    with st.expander(f"⚠️ {len(failed)} symbol(s) failed to load"):
        st.dataframe(pd.DataFrame(failed, columns=["Symbol", "Error"]))

# ── Download ──────────────────────────────────────────────────────────────────
st.download_button(
    "📥 Download Results CSV",
    data=view.to_csv(index=False).encode("utf-8"),
    file_name="breakout_results.csv",
    mime="text/csv",
)