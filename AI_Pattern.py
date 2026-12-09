# pages/1_CPR_Breakout_Scanner.py

import re
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf

try:
    from sklearn.ensemble import RandomForestClassifier
    SKLEARN_AVAILABLE = True
except Exception:
    RandomForestClassifier = None
    SKLEARN_AVAILABLE = False

from utils import (
    load_daily,
    enrich_daily,
    detect_swings,
    calc_cpr,
    cpr_trend,
    latest_cpr_trend,
    breakout_tags,
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Complete Breakout Scanner",
    layout="wide"
)

st.title("📈 Breakout Scanner")


# ============================================================
# MARKET CAP FORMATTER
# ============================================================

def format_market_cap(value: float) -> str:

    try:

        val = float(value)

        if np.isnan(val):
            return "N/A"

        if abs(val) >= 1e12:
            return f"{val / 1e12:.2f}T"

        if abs(val) >= 1e9:
            return f"{val / 1e9:.2f}B"

        if abs(val) >= 1e6:
            return f"{val / 1e6:.2f}M"

        if abs(val) >= 1e3:
            return f"{val / 1e3:.2f}K"

        return f"{val:.2f}"

    except Exception:
        return "N/A"


# ============================================================
# MARKET CAP FETCH (CACHED)
#
# FIX: previously this hit yf.Ticker(sym).info fresh for
# every symbol on every rerun — the single biggest
# bottleneck in the scanner. Cached for 1 hour per symbol.
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_shares_or_mcap(sym: str):

    try:

        ticker = yf.Ticker(sym)

        info = ticker.info or {}

        return (
            info.get("sharesOutstanding"),
            info.get("marketCap"),
        )

    except Exception:

        return None, None


# ============================================================
# MACD STRATEGY
# ============================================================

def add_macd_strategy(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # --------------------------------------------------------
    # VERY IMPORTANT
    # MACD must be calculated oldest -> newest
    # --------------------------------------------------------

    df = df.sort_index()

    close = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    # ========================================================
    # STANDARD MACD 12 / 26 / 9
    # ========================================================

    ema12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=26
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False,
        min_periods=26
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    df["MACD_HIST"] = (
        df["MACD"] -
        df["MACD_SIGNAL"]
    )

    # ========================================================
    # MACD DIRECTION
    # ========================================================

    df["MACD_BULLISH"] = (
        df["MACD"] >
        df["MACD_SIGNAL"]
    )

    df["MACD_BEARISH"] = (
        df["MACD"] <
        df["MACD_SIGNAL"]
    )

    df["MACD_HIST_RISING"] = (
        df["MACD_HIST"] >
        df["MACD_HIST"].shift(1)
    )

    df["MACD_HIST_FALLING"] = (
        df["MACD_HIST"] <
        df["MACD_HIST"].shift(1)
    )

    # ========================================================
    # TRUE MACD CROSSOVER
    # ========================================================

    previous_macd = df["MACD"].shift(1)

    previous_signal = df["MACD_SIGNAL"].shift(1)

    # --------------------------------------------------------
    # Bullish crossover
    # --------------------------------------------------------

    df["MACD_BULL_CROSS"] = (
        (df["MACD"] > df["MACD_SIGNAL"])
        &
        (previous_macd <= previous_signal)
        &
        df["MACD"].notna()
        &
        df["MACD_SIGNAL"].notna()
        &
        previous_macd.notna()
        &
        previous_signal.notna()
    )

    # --------------------------------------------------------
    # Bearish crossover
    # --------------------------------------------------------

    df["MACD_BEAR_CROSS"] = (
        (df["MACD"] < df["MACD_SIGNAL"])
        &
        (previous_macd >= previous_signal)
        &
        df["MACD"].notna()
        &
        df["MACD_SIGNAL"].notna()
        &
        previous_macd.notna()
        &
        previous_signal.notna()
    )

    # ========================================================
    # VOLUME CONFIRMATION
    # ========================================================

    if "AvgVol20" in df.columns:

        avg_volume = df["AvgVol20"]

    else:

        avg_volume = (
            df["Volume"]
            .rolling(
                20,
                min_periods=10
            )
            .mean()
        )

    df["MACD_VOLUME_CONFIRM"] = (
        df["Volume"] >=
        avg_volume * 0.80
    )

    df["MACD_STRONG_VOLUME"] = (
        df["Volume"] >=
        avg_volume * 1.20
    )

    # ========================================================
    # EMA20 CONFIRMATION
    # ========================================================

    if "EMA20" in df.columns:

        ema20 = df["EMA20"]

    else:

        ema20 = (
            close
            .ewm(
                span=20,
                adjust=False
            )
            .mean()
        )

    ema20_bull = (
        close > ema20
    )

    ema20_bear = (
        close < ema20
    )

    # ========================================================
    # PRICE CONFIRMATION
    # ========================================================

    bullish_candle = (
        df["Close"] >
        df["Open"]
    )

    bearish_candle = (
        df["Close"] <
        df["Open"]
    )

    close_higher = (
        df["Close"] >
        df["Close"].shift(1)
    )

    close_lower = (
        df["Close"] <
        df["Close"].shift(1)
    )

    # ========================================================
    # BUY SCORE
    # ========================================================

    buy_score = (

        df["MACD_BULLISH"].astype(int) * 25

        +

        df["MACD_HIST_RISING"].astype(int) * 15

        +

        df["MACD_BULL_CROSS"].astype(int) * 20

        +

        df["MACD_VOLUME_CONFIRM"].astype(int) * 10

        +

        df["MACD_STRONG_VOLUME"].astype(int) * 5

        +

        ema20_bull.astype(int) * 10

        +

        bullish_candle.astype(int) * 5

        +

        close_higher.astype(int) * 5
    )

    df["MACD_BUY_SCORE"] = (
        buy_score.clip(0, 100)
    )

    # ========================================================
    # SELL SCORE
    # ========================================================

    sell_score = (

        df["MACD_BEARISH"].astype(int) * 25

        +

        df["MACD_HIST_FALLING"].astype(int) * 15

        +

        df["MACD_BEAR_CROSS"].astype(int) * 20

        +

        df["MACD_VOLUME_CONFIRM"].astype(int) * 10

        +

        df["MACD_STRONG_VOLUME"].astype(int) * 5

        +

        ema20_bear.astype(int) * 10

        +

        bearish_candle.astype(int) * 5

        +

        close_lower.astype(int) * 5
    )

    df["MACD_SELL_SCORE"] = (
        sell_score.clip(0, 100)
    )

    # ========================================================
    # IMPORTANT:
    #
    # MACD BUY / SELL = ONLY TRUE CROSSOVER
    #
    # No repeated BUY for every bullish MACD day.
    # No repeated SELL for every bearish MACD day.
    # ========================================================

    df["MACD_BUY"] = (
        df["MACD_BULL_CROSS"]
    )

    df["MACD_SELL"] = (
        df["MACD_BEAR_CROSS"]
    )

    # ========================================================
    # MACD SELL CANDLE HIGH
    #
    # The high of the candle where MACD SELL happened.
    # ========================================================

    df["MACD_SELL_CANDLE_HIGH"] = np.where(
        df["MACD_SELL"],
        df["High"],
        np.nan
    )

    # ========================================================
    # MACD BUY CANDLE LOW
    #
    # The low of the candle where MACD BUY happened.
    # ========================================================

    df["MACD_BUY_CANDLE_LOW"] = np.where(
        df["MACD_BUY"],
        df["Low"],
        np.nan
    )

    # ========================================================
    # LAST MACD SELL HIGH
    #
    # IMPORTANT:
    # shift(1) ensures current candle does not use itself.
    # ========================================================

    df["LAST_MACD_SELL_HIGH"] = (
        pd.Series(
            df["MACD_SELL_CANDLE_HIGH"],
            index=df.index
        )
        .ffill()
        .shift(1)
    )

    # ========================================================
    # LAST MACD BUY LOW
    # ========================================================

    df["LAST_MACD_BUY_LOW"] = (
        pd.Series(
            df["MACD_BUY_CANDLE_LOW"],
            index=df.index
        )
        .ffill()
        .shift(1)
    )

    # ========================================================
    # MACD SELL HIGH BREAKOUT
    #
    # Pure price breakout:
    #
    # Current Close > previous MACD SELL high
    #
    # AND
    #
    # Previous Close <= that level
    #
    # No histogram requirement.
    # ========================================================

    df["MACD_SELL_HIGH_BREAKOUT"] = (

        pd.notna(
            df["LAST_MACD_SELL_HIGH"]
        )

        &

        (
            df["Close"] >
            df["LAST_MACD_SELL_HIGH"]
        )

        &

        (
            df["Close"].shift(1) <=
            df["LAST_MACD_SELL_HIGH"]
        )
    )

    # ========================================================
    # MACD LOW BREAKDOWN
    #
    # Current Close < previous MACD BUY low
    # ========================================================

    df["MACD_LOW_BREAKDOWN"] = (

        pd.notna(
            df["LAST_MACD_BUY_LOW"]
        )

        &

        (
            df["Close"] <
            df["LAST_MACD_BUY_LOW"]
        )

        &

        (
            df["Close"].shift(1) >=
            df["LAST_MACD_BUY_LOW"]
        )
    )

    # ========================================================
    # MACD BREAKOUT TYPE
    #
    # FIX: previously a single np.select silently dropped the
    # MACD_BUY / MACD_SELL tag whenever a breakout event also
    # fired on the same candle (breakout always took
    # priority). We now keep the breakout-priority label for
    # sorting/coloring in MACD_BREAKOUT_TYPE, but also expose
    # a separate combined label (MACD_BREAKOUT_LABEL) that
    # keeps both tags when they co-occur, so nothing gets
    # lost in the display.
    # ========================================================

    df["MACD_BREAKOUT_TYPE"] = np.select(

        [
            df["MACD_SELL_HIGH_BREAKOUT"],

            df["MACD_LOW_BREAKDOWN"],

            df["MACD_BUY"],

            df["MACD_SELL"],
        ],

        [
            "MACD-SELL HIGH BREAKOUT",

            "MACD-LOW BREAKDOWN",

            "MACD BUY",

            "MACD SELL",
        ],

        default=""
    )

    def _combine_label(row):

        labels = []

        if row["MACD_SELL_HIGH_BREAKOUT"]:
            labels.append("MACD-SELL HIGH BREAKOUT")

        if row["MACD_LOW_BREAKDOWN"]:
            labels.append("MACD-LOW BREAKDOWN")

        if row["MACD_BUY"]:
            labels.append("MACD BUY")

        if row["MACD_SELL"]:
            labels.append("MACD SELL")

        return " + ".join(dict.fromkeys(labels))

    df["MACD_BREAKOUT_LABEL"] = df.apply(
        _combine_label,
        axis=1
    )

    # ========================================================
    # DIRECTIONAL MACD SCORE
    #
    # Positive = bullish
    # Negative = bearish
    #
    # Keeps the original BUY/SELL scores too.
    # ========================================================

    df["MACD_SCORE"] = (
        df["MACD_BUY_SCORE"] -
        df["MACD_SELL_SCORE"]
    )

    return df


# ============================================================
# AI PATTERN STAGE ENGINE (computed from OHLC)
#
# Implements the 4-stage "capitulation -> early divergence ->
# volume-confirmed breakout -> trend ride" pattern identified
# from studying JNKINDIA / AEGISVOPAK's multibagger-style runs:
#
#   Stage 1 - Capitulation:
#       A high-volume breakdown below the recent swing low
#       (or a fresh MACD_LOW_BREAKDOWN / MACD_SELL on strong
#       volume) - the sentiment-washout low.
#
#   Stage 2 - Early Reversal (quiet signal, easy to miss):
#       MACD_BUY fires and/or ADX_TREND flips BEAR -> BULL
#       WHILE the Heikin-Ashi trend still looks bearish/
#       neutral. This is a WATCHLIST trigger, not an entry,
#       and only counts if it follows a recent capitulation.
#
#   Stage 3 - Confirmed Volume Breakout (the real entry):
#       Price breaks above the recent swing-high AND volume
#       expands to >= ~3x the trailing 20-day average, AND
#       EMA7 > EMA20. This is what separated the real
#       breakouts from fakeouts in both case studies - though
#       note even this is NOT foolproof (AEGISVOPAK had one
#       volume-confirmed breakout that still failed), so treat
#       it as a high-quality watchlist trigger with a stop,
#       not an automatic buy.
#
#   Stage 4 - Trend Ride:
#       ADX_TREND stays BULL, EMA7>EMA20>EMA50 stays stacked.
#       Fresh MACD_BUY signals during this stage are
#       continuation "buy the dip" signals, not new entries.
#       Extended ADX_TREND=BEAR (N+ candles) is the caution
#       flag that the trend may actually be breaking.
#
# This scanner's Yahoo Finance data doesn't ship pre-built
# ADX_TREND / HA_TREND columns the way the raw indicator-
# export CSVs do (see the CSV-EXPORT engine further down), so
# they're computed here from OHLC.
# ============================================================

AI_STAGE_CHOICES = [
    "🚀 Confirmed Volume Breakout",
    "👀 Early Reversal Watch",
    "⚠️ Trend Caution (extended bear)",
    "➕ Continuation Buy (trend pullback)",
    "📈 Riding Trend",
]


def compute_adx_trend(
    df: pd.DataFrame,
    period: int = 14,
    adx_threshold: float = 20.0,
) -> pd.DataFrame:
    """
    Standard Wilder's ADX / +DI / -DI, plus an ADX_TREND label:
    BULL when ADX >= threshold and +DI > -DI,
    BEAR when ADX >= threshold and -DI > +DI,
    NEUTRAL otherwise (weak/no trend).
    """

    df = df.copy()

    high = pd.to_numeric(df["High"], errors="coerce")
    low = pd.to_numeric(df["Low"], errors="coerce")
    close = pd.to_numeric(df["Close"], errors="coerce")

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    prev_close = close.shift(1)

    up_move = high - prev_high
    down_move = prev_low - low

    plus_dm = np.where(
        (up_move > down_move) & (up_move > 0),
        up_move,
        0.0,
    )

    minus_dm = np.where(
        (down_move > up_move) & (down_move > 0),
        down_move,
        0.0,
    )

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_wilder = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    plus_dm_smooth = (
        pd.Series(plus_dm, index=df.index)
        .ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
    )

    minus_dm_smooth = (
        pd.Series(minus_dm, index=df.index)
        .ewm(alpha=1 / period, adjust=False, min_periods=period)
        .mean()
    )

    plus_di = 100 * (plus_dm_smooth / atr_wilder.replace(0, np.nan))
    minus_di = 100 * (minus_dm_smooth / atr_wilder.replace(0, np.nan))

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    df["PLUS_DI"] = plus_di
    df["MINUS_DI"] = minus_di
    df["ADX"] = adx

    conditions = [
        (adx >= adx_threshold) & (plus_di > minus_di),
        (adx >= adx_threshold) & (minus_di > plus_di),
    ]

    df["ADX_TREND"] = np.select(
        conditions,
        ["BULL", "BEAR"],
        default="NEUTRAL",
    )

    return df


def compute_heikin_ashi_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Heikin-Ashi candles + a HA_TREND label:
    STRONG_BULL = bullish HA candle with no lower wick,
    STRONG_BEAR = bearish HA candle with no upper wick,
    NEUTRAL otherwise.
    """

    df = df.copy()

    o = pd.to_numeric(df["Open"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(df["High"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(df["Low"], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=float)

    n = len(df)

    ha_close_vals = (o + h + l + c) / 4.0

    # IMPORTANT: build a fresh, writable array with np.empty rather
    # than deriving it from a pandas Series -> to_numpy(), which can
    # hand back a read-only view in newer pandas/numpy and raise
    # "ValueError: assignment destination is read-only" in the loop.
    ha_open_vals = np.empty(n, dtype=float)

    if n > 0:

        ha_open_vals[0] = (o[0] + c[0]) / 2.0

        for i in range(1, n):
            ha_open_vals[i] = (ha_open_vals[i - 1] + ha_close_vals[i - 1]) / 2.0

    ha_open = pd.Series(ha_open_vals, index=df.index)
    ha_close = pd.Series(ha_close_vals, index=df.index)
    ha_high_src = pd.Series(h, index=df.index)
    ha_low_src = pd.Series(l, index=df.index)

    ha_high = pd.concat([ha_high_src, ha_open, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([ha_low_src, ha_open, ha_close], axis=1).min(axis=1)

    df["HA_Open"] = ha_open
    df["HA_Close"] = ha_close
    df["HA_High"] = ha_high
    df["HA_Low"] = ha_low

    bullish = ha_close > ha_open
    bearish = ha_close < ha_open

    # A tiny wick tolerance avoids float-noise false negatives.
    wick_tol = (ha_high - ha_low).abs() * 0.02

    no_lower_wick = (ha_open - ha_low).abs() <= wick_tol
    no_upper_wick = (ha_high - ha_open).abs() <= wick_tol

    conditions = [
        bullish & no_lower_wick,
        bearish & no_upper_wick,
    ]

    df["HA_TREND"] = np.select(
        conditions,
        ["STRONG_BULL", "STRONG_BEAR"],
        default="NEUTRAL",
    )

    return df


def add_ai_stage_pattern(
    df: pd.DataFrame,
    vol_multiple_threshold: float = 3.0,
    watch_lookback: int = 10,
    trend_bear_persist: int = 3,
) -> pd.DataFrame:
    """
    Adds Stage 1-4 flags plus an overall AI_PATTERN_STAGE label.
    Expects add_macd_strategy() to have already run (uses
    MACD_BUY / MACD_LOW_BREAKDOWN / MACD_SELL columns), and
    expects EMA7 / EMA20 / AvgVol20 / Swing_High / Swing_Low
    columns from enrich_daily() / detect_swings().
    """

    df = df.copy()

    df = compute_adx_trend(df)

    df = compute_heikin_ashi_trend(df)

    close = pd.to_numeric(df["Close"], errors="coerce")

    volume = pd.to_numeric(df["Volume"], errors="coerce")

    if "AvgVol20" in df.columns:
        avg_vol20 = pd.to_numeric(df["AvgVol20"], errors="coerce")
    else:
        avg_vol20 = volume.rolling(20, min_periods=10).mean()

    df["VOL_MULTIPLE"] = volume / avg_vol20.replace(0, np.nan)

    if "EMA7" in df.columns:
        ema7 = pd.to_numeric(df["EMA7"], errors="coerce")
    else:
        ema7 = close.ewm(span=7, adjust=False).mean()

    if "EMA20" in df.columns:
        ema20 = pd.to_numeric(df["EMA20"], errors="coerce")
    else:
        ema20 = close.ewm(span=20, adjust=False).mean()

    if "EMA50" in df.columns:
        ema50 = pd.to_numeric(df["EMA50"], errors="coerce")
    else:
        ema50 = close.ewm(span=50, adjust=False).mean()

    df["EMA50_CALC"] = ema50

    # --------------------------------------------------------
    # SWING HIGH / LOW REFERENCE LEVELS
    #
    # Uses this scanner's own Swing_High / Swing_Low columns
    # (from detect_swings), forward-filled and shifted by 1 so
    # today's breakout can't reference a level derived from
    # today's own bar.
    # --------------------------------------------------------

    if "Swing_High" in df.columns:
        swing_high_ref = df["Swing_High"].ffill().shift(1)
    else:
        swing_high_ref = df["High"].rolling(20, min_periods=5).max().shift(1)

    if "Swing_Low" in df.columns:
        swing_low_ref = df["Swing_Low"].ffill().shift(1)
    else:
        swing_low_ref = df["Low"].rolling(20, min_periods=5).min().shift(1)

    df["AI_SWING_HIGH_REF"] = swing_high_ref
    df["AI_SWING_LOW_REF"] = swing_low_ref

    # --------------------------------------------------------
    # STAGE 1 - CAPITULATION FLAG
    # --------------------------------------------------------

    macd_low_breakdown = df.get(
        "MACD_LOW_BREAKDOWN", pd.Series(False, index=df.index)
    ).fillna(False).astype(bool)

    macd_sell = df.get(
        "MACD_SELL", pd.Series(False, index=df.index)
    ).fillna(False).astype(bool)

    strong_volume = volume >= 1.5 * avg_vol20

    breakdown_below_swing_low = (
        pd.notna(swing_low_ref)
        & (close < swing_low_ref)
    )

    df["STAGE1_CAPITULATION"] = (
        (breakdown_below_swing_low & strong_volume)
        | (macd_low_breakdown & strong_volume)
        | (macd_sell & strong_volume)
    )

    df["RECENT_CAPITULATION"] = (
        df["STAGE1_CAPITULATION"]
        .rolling(watch_lookback, min_periods=1)
        .max()
        .astype(bool)
    )

    # --------------------------------------------------------
    # STAGE 2 - EARLY REVERSAL / DIVERGENCE (watchlist trigger)
    # --------------------------------------------------------

    macd_buy = df.get(
        "MACD_BUY", pd.Series(False, index=df.index)
    ).fillna(False).astype(bool)

    adx_prev = df["ADX_TREND"].shift(1)

    adx_flip_to_bull = (adx_prev == "BEAR") & (df["ADX_TREND"] == "BULL")

    ha_not_yet_bullish = df["HA_TREND"].isin(["NEUTRAL", "STRONG_BEAR"])

    df["STAGE2_EARLY_REVERSAL"] = (
        (macd_buy | adx_flip_to_bull)
        & ha_not_yet_bullish
        & df["RECENT_CAPITULATION"]
    )

    # --------------------------------------------------------
    # STAGE 3 - CONFIRMED VOLUME BREAKOUT (the real entry)
    # --------------------------------------------------------

    price_above_swing_high = (
        pd.notna(swing_high_ref)
        & (close > swing_high_ref)
    )

    vol_expansion = df["VOL_MULTIPLE"] >= vol_multiple_threshold

    ema_bullish_order = ema7 > ema20

    df["STAGE3_CONFIRMED_BREAKOUT"] = (
        price_above_swing_high
        & vol_expansion
        & ema_bullish_order
    )

    # --------------------------------------------------------
    # STAGE 4 - TREND RIDE HEALTH + CONTINUATION BUYS
    # --------------------------------------------------------

    df["TREND_RIDE_OK"] = (
        (df["ADX_TREND"] == "BULL")
        & (ema7 > ema20)
        & (ema20 > ema50)
    )

    df["CONTINUATION_BUY"] = (
        df["TREND_RIDE_OK"] & macd_buy
    )

    is_bear = (df["ADX_TREND"] == "BEAR").astype(int)

    df["BEAR_STREAK"] = (
        is_bear.groupby((is_bear != is_bear.shift()).cumsum()).cumsum()
    )

    df["TREND_CAUTION"] = df["BEAR_STREAK"] >= trend_bear_persist

    # --------------------------------------------------------
    # OVERALL STAGE LABEL
    # --------------------------------------------------------

    conditions = [
        df["STAGE3_CONFIRMED_BREAKOUT"],
        df["STAGE2_EARLY_REVERSAL"],
        df["TREND_CAUTION"],
        df["CONTINUATION_BUY"],
        df["TREND_RIDE_OK"],
    ]

    df["AI_PATTERN_STAGE"] = np.select(conditions, AI_STAGE_CHOICES, default="—")

    return df


# ============================================================
# AI HISTORICAL PATTERN ENGINE
# ============================================================
# This module does NOT replace the scanner's breakout/breakdown rules.
# It studies historical occurrences of the same rule-defined setup and
# reports what happened afterwards.  A RandomForest is used when enough
# historical examples exist; otherwise a nearest-pattern fallback is used.
# Future candles are used only to create historical outcome labels, never
# as features for the current signal.
# ============================================================

AI_FEATURES = [
    "close_ema20_pct",
    "close_ema7_pct",
    "volume_ratio",
    "vwroc",
    "vpi",
    "macd",
    "macd_hist",
    "macd_score",
    "dist_swing_high_pct",
    "dist_swing_low_pct",
]


def _safe_float(value, default=0.0):
    try:
        value = float(value)
        return value if np.isfinite(value) else default
    except Exception:
        return default


def _historical_cpr_trends(d):
    """CPR trend available at each candle, using only earlier candles."""
    out = ["Sideways"] * len(d)
    pivots = []
    for _, r in d.iterrows():
        try:
            pivots.append(calc_cpr(r["High"], r["Low"], r["Close"])[:3])
        except Exception:
            pivots.append((np.nan, np.nan, np.nan))

    for i in range(2, len(d)):
        try:
            y_piv, y_bc, y_tc = pivots[i - 1]
            dby_piv, dby_bc, dby_tc = pivots[i - 2]
            out[i] = cpr_trend(
                y_piv, y_bc, y_tc,
                dby_piv, dby_bc, dby_tc,
            )
        except Exception:
            out[i] = "Sideways"
    return pd.Series(out, index=d.index)


def _ai_feature_frame(d):
    """Build leakage-safe features for every historical candle."""
    x = pd.DataFrame(index=d.index)
    close = pd.to_numeric(d["Close"], errors="coerce")
    ema20 = pd.to_numeric(d.get("EMA20", close.ewm(span=20, adjust=False).mean()), errors="coerce")
    ema7 = pd.to_numeric(d.get("EMA7", close.ewm(span=7, adjust=False).mean()), errors="coerce")
    avgvol = pd.to_numeric(d.get("AvgVol20", d["Volume"].rolling(20, min_periods=10).mean()), errors="coerce")
    volume = pd.to_numeric(d["Volume"], errors="coerce")

    recent_hi = d["Swing_High"].shift(1).rolling(5, min_periods=1).max()
    recent_lo = d["Swing_Low"].shift(1).rolling(5, min_periods=1).min()

    x["close_ema20_pct"] = (close / ema20.replace(0, np.nan) - 1.0) * 100
    x["close_ema7_pct"] = (close / ema7.replace(0, np.nan) - 1.0) * 100
    x["volume_ratio"] = volume / avgvol.replace(0, np.nan)
    x["vwroc"] = pd.to_numeric(d.get("VWROC", 0), errors="coerce")
    x["vpi"] = pd.to_numeric(d.get("VPI", 0), errors="coerce")
    x["macd"] = pd.to_numeric(d.get("MACD", 0), errors="coerce")
    x["macd_hist"] = pd.to_numeric(d.get("MACD_HIST", 0), errors="coerce")
    x["macd_score"] = pd.to_numeric(d.get("MACD_SCORE", 0), errors="coerce")
    x["dist_swing_high_pct"] = (close / recent_hi.replace(0, np.nan) - 1.0) * 100
    x["dist_swing_low_pct"] = (close / recent_lo.replace(0, np.nan) - 1.0) * 100
    return x.replace([np.inf, -np.inf], np.nan)


def _ai_historical_pattern(d, current_signal, current_features, current_cpr_trend):
    """Return historical evidence for the current rule-defined signal."""
    empty = {
        "AI_Pattern": "NO_HISTORICAL_PATTERN",
        "AI_Confidence": np.nan,
        "Historical_Setups": 0,
        "Historical_Wins": 0,
        "Historical_Losses": 0,
        "Historical_WinRate": np.nan,
        "Avg_Favorable_Move_%": np.nan,
        "Avg_Adverse_Move_%": np.nan,
        "Median_Favorable_Move_%": np.nan,
        "Typical_Holding_Days": np.nan,
        "Historical_Result": "INSUFFICIENT_DATA",
        "Similar_Patterns": 0,
    }

    if current_signal not in {"BUY", "Longbuy", "SELL", "Longsell"}:
        return empty

    n = len(d)
    if n < 80:
        return empty

    close = pd.to_numeric(d["Close"], errors="coerce")
    high = pd.to_numeric(d["High"], errors="coerce")
    low = pd.to_numeric(d["Low"], errors="coerce")
    volume = pd.to_numeric(d["Volume"], errors="coerce")
    avgvol = pd.to_numeric(d.get("AvgVol20", volume.rolling(20, min_periods=10).mean()), errors="coerce")
    vwroc = pd.to_numeric(d.get("VWROC", 0), errors="coerce").fillna(0)
    vpi = pd.to_numeric(d.get("VPI", 0), errors="coerce").fillna(0)

    cpr_series = _historical_cpr_trends(d)
    recent_hi = d["Swing_High"].shift(1).rolling(5, min_periods=1).max()
    recent_lo = d["Swing_Low"].shift(1).rolling(5, min_periods=1).min()

    pre_bo = (
        recent_hi.notna() &
        (close < recent_hi) &
        (close >= 0.98 * recent_hi) &
        (volume >= 0.6 * avgvol) &
        (vwroc >= 0) &
        (vpi >= 0) &
        cpr_series.isin(["Ascending", "Sideways"])
    )
    pre_bd = (
        recent_lo.notna() &
        (close > recent_lo) &
        (close <= 1.02 * recent_lo) &
        (volume >= 0.6 * avgvol) &
        (vwroc <= 0) &
        (vpi <= 0) &
        cpr_series.isin(["Descending", "Sideways"])
    )
    swing_bo = (
        recent_hi.notna() &
        (close >= recent_hi * 0.999) &
        (volume > 1.5 * avgvol) &
        (vwroc > 0.05) &
        (vpi > 0.2) &
        cpr_series.isin(["Ascending", "Sideways"])
    )
    swing_bd = (
        recent_lo.notna() &
        (close <= recent_lo * 1.001) &
        (volume > 1.5 * avgvol) &
        (vwroc < -0.05) &
        (vpi < -0.2) &
        cpr_series.isin(["Descending", "Sideways"])
    )

    macd_buy = d.get("MACD_BUY", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    macd_sell = d.get("MACD_SELL", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    macd_hi_bo = d.get("MACD_SELL_HIGH_BREAKOUT", pd.Series(False, index=d.index)).fillna(False).astype(bool)
    macd_lo_bd = d.get("MACD_LOW_BREAKDOWN", pd.Series(False, index=d.index)).fillna(False).astype(bool)

    signal = pd.Series("", index=d.index, dtype="object")
    # Same priority as the live scanner: confirmed structure first.
    signal[swing_bo | macd_hi_bo] = "BUY"
    signal[(signal == "") & (swing_bd | macd_lo_bd)] = "SELL"
    signal[(signal == "") & (pre_bo | macd_buy)] = "Longbuy"
    signal[(signal == "") & (pre_bd | macd_sell)] = "Longsell"

    feature_df = _ai_feature_frame(d)
    candidate = signal.eq(current_signal)

    # Exclude the current/latest candle and candles without enough future data.
    max_horizon = 10
    candidate.iloc[-max_horizon:] = False
    candidate_idx = np.flatnonzero(candidate.to_numpy())
    if len(candidate_idx) < 12:
        return empty

    # Build historical outcomes.  Target = 3%, stop = 1.5%, horizon = 10 days.
    # The first threshold touched determines the historical result.
    records = []
    for i in candidate_idx:
        entry = _safe_float(close.iloc[i], np.nan)
        if not np.isfinite(entry) or entry <= 0:
            continue
        end = min(n, i + 1 + max_horizon)
        future_hi = high.iloc[i + 1:end].to_numpy(dtype=float)
        future_lo = low.iloc[i + 1:end].to_numpy(dtype=float)
        if len(future_hi) == 0:
            continue

        fav = ((np.nanmax(future_hi) / entry) - 1.0) * 100
        adverse = ((np.nanmin(future_lo) / entry) - 1.0) * 100

        outcome = "NEUTRAL"
        hold = max_horizon
        if current_signal in {"BUY", "Longbuy"}:
            for j, (fh, fl) in enumerate(zip(future_hi, future_lo), start=1):
                if fh >= entry * 1.03 and fl <= entry * 0.985:
                    outcome = "MIXED"
                    hold = j
                    break
                if fh >= entry * 1.03:
                    outcome = "WIN"
                    hold = j
                    break
                if fl <= entry * 0.985:
                    outcome = "LOSS"
                    hold = j
                    break
        else:
            for j, (fh, fl) in enumerate(zip(future_hi, future_lo), start=1):
                if fl <= entry * 0.97 and fh >= entry * 1.015:
                    outcome = "MIXED"
                    hold = j
                    break
                if fl <= entry * 0.97:
                    outcome = "WIN"
                    hold = j
                    break
                if fh >= entry * 1.015:
                    outcome = "LOSS"
                    hold = j
                    break

        records.append((i, outcome, fav, adverse, hold))

    if len(records) < 12:
        return empty

    hist_idx = [r[0] for r in records]
    hist_features = feature_df.iloc[hist_idx][AI_FEATURES].copy()
    current_vec = pd.Series(current_features, index=AI_FEATURES, dtype=float)

    # Keep only complete feature rows.
    valid = hist_features.notna().all(axis=1)
    hist_features = hist_features.loc[valid]
    records = [r for r, ok in zip(records, valid.to_numpy()) if ok]
    if len(records) < 12:
        return empty

    # Standardized nearest historical patterns: robust even when sklearn is absent.
    means = hist_features.mean()
    stds = hist_features.std().replace(0, 1).fillna(1)
    cur = current_vec.fillna(means).replace([np.inf, -np.inf], np.nan).fillna(0)
    z = (hist_features - means) / stds
    cz = (cur - means) / stds
    distances = np.sqrt(((z - cz) ** 2).mean(axis=1))
    order = np.argsort(distances.to_numpy())
    k = min(30, len(order))
    selected = [records[int(x)] for x in order[:k]]

    # Optional supervised model on the same historical candidate events.
    # It is deliberately trained only on observations preceding the current row.
    model_result = None
    if SKLEARN_AVAILABLE and len(records) >= 40:
        try:
            X = hist_features.to_numpy(dtype=float)
            y = np.array([1 if r[1] == "WIN" else 0 for r in records], dtype=int)
            if len(np.unique(y)) == 2:
                model = RandomForestClassifier(
                    n_estimators=160,
                    max_depth=5,
                    min_samples_leaf=3,
                    random_state=42,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                )
                model.fit(X, y)
                model_result = float(model.predict_proba([cur.fillna(0).to_numpy()])[0, 1] * 100)
        except Exception:
            model_result = None

    outcomes = [r[1] for r in selected]
    wins = outcomes.count("WIN")
    losses = outcomes.count("LOSS")
    winrate = (wins / len(selected) * 100) if selected else np.nan
    favs = [r[2] for r in selected]
    advs = [r[3] for r in selected]
    holds = [r[4] for r in selected]

    bullish = current_signal in {"BUY", "Longbuy"}
    if bullish:
        if winrate >= 65 and np.nanmean(favs) >= 2.0:
            pattern = "BULLISH_BREAKOUT_CONTINUATION"
            result = "HISTORICALLY_SUPPORTIVE"
        elif winrate <= 40:
            pattern = "BULLISH_BREAKOUT_WEAK"
            result = "HISTORICALLY_WEAK"
        else:
            pattern = "BULLISH_BREAKOUT_MIXED"
            result = "MIXED_HISTORY"
    else:
        if winrate >= 65 and abs(np.nanmean(advs)) >= 2.0:
            pattern = "BEARISH_BREAKDOWN_CONTINUATION"
            result = "HISTORICALLY_SUPPORTIVE"
        elif winrate <= 40:
            pattern = "BEARISH_BREAKDOWN_WEAK"
            result = "HISTORICALLY_WEAK"
        else:
            pattern = "BEARISH_BREAKDOWN_MIXED"
            result = "MIXED_HISTORY"

    confidence = model_result if model_result is not None else winrate

    return {
        "AI_Pattern": pattern,
        "AI_Confidence": round(confidence, 1) if pd.notna(confidence) else np.nan,
        "Historical_Setups": len(selected),
        "Historical_Wins": wins,
        "Historical_Losses": losses,
        "Historical_WinRate": round(winrate, 1) if pd.notna(winrate) else np.nan,
        "Avg_Favorable_Move_%": round(float(np.nanmean(favs)), 2),
        "Avg_Adverse_Move_%": round(float(np.nanmean(advs)), 2),
        "Median_Favorable_Move_%": round(float(np.nanmedian(favs)), 2),
        "Typical_Holding_Days": round(float(np.nanmedian(holds)), 1),
        "Historical_Result": result,
        "Similar_Patterns": len(selected),
    }


# ============================================================
# CSV-EXPORT AI PATTERN ENGINE (uploaded rich indicator CSVs)
#
# For files like the JNKINDIA / AEGISVOPAK exports that already
# ship ADX_TREND, HA_TREND, BREAKOUT_TYPE, MACD_SIGNAL,
# OPTIONS_SIGNAL, VOL_STRONG, EMA_7/20/50, HA_SW_HIGH/LOW etc.
# Uses those pre-computed columns directly instead of deriving
# ADX/Heikin-Ashi from OHLC, so it's more faithful to whatever
# engine originally produced the export.
# ============================================================

EXPORT_REQUIRED_COLS = [
    "DateTime", "Open", "Close", "High", "Low",
    "BREAKOUT_TYPE", "MACD_SIGNAL", "HA_TREND", "ADX_TREND",
    "Volume", "VOL_STRONG", "EMA_7", "EMA_20", "EMA_50",
    "POTENTIAL_SWING_SIGNAL", "OPTIONS_SIGNAL",
]


def symbol_from_filename(name: str) -> str:

    base = name.rsplit(".", 1)[0]

    # Strip a leading timestamp like "2026-09-26T13-35_"
    base = re.sub(r"^\d{4}-\d{2}-\d{2}T[\d-]+_", "", base)

    return base.upper()


def compute_ai_pattern_from_export(
    df: pd.DataFrame,
    vol_multiple_threshold: float = 3.0,
    watch_lookback: int = 10,
    trend_bear_persist: int = 3,
) -> pd.DataFrame:
    """
    Same 4-stage pattern as add_ai_stage_pattern(), but reads
    ADX_TREND / HA_TREND / BREAKOUT_TYPE / MACD_SIGNAL /
    OPTIONS_SIGNAL / VOL_STRONG directly from the uploaded CSV
    instead of deriving them from OHLC.
    """

    df = df.copy()

    df["DateTime"] = pd.to_datetime(df["DateTime"])

    df = df.sort_values("DateTime").reset_index(drop=True)

    # --------------------------------------------------------
    # VOLUME BASELINE — rolling 20-day average, shifted by 1 so
    # a breakout day's own huge volume doesn't inflate the
    # baseline it's being compared against.
    # --------------------------------------------------------

    df["AvgVol20"] = (
        df["Volume"]
        .rolling(20, min_periods=10)
        .mean()
        .shift(1)
    )

    df["VOL_MULTIPLE"] = (
        df["Volume"] / df["AvgVol20"]
    )

    # --------------------------------------------------------
    # SWING HIGH / LOW REFERENCE LEVELS — prefer HA_SW_HIGH /
    # HA_SW_LOW if present, shifted by 1 to avoid lookahead.
    # --------------------------------------------------------

    if "HA_SW_HIGH" in df.columns:
        swing_high_ref = df["HA_SW_HIGH"].shift(1)
    else:
        swing_high_ref = df["High"].rolling(20, min_periods=5).max().shift(1)

    if "HA_SW_LOW" in df.columns:
        swing_low_ref = df["HA_SW_LOW"].shift(1)
    else:
        swing_low_ref = df["Low"].rolling(20, min_periods=5).min().shift(1)

    df["SWING_HIGH_REF"] = swing_high_ref
    df["SWING_LOW_REF"] = swing_low_ref

    # --------------------------------------------------------
    # STAGE 1 - CAPITULATION FLAG
    # --------------------------------------------------------

    breakout_type = df["BREAKOUT_TYPE"].fillna("")

    is_breakdown_candle = breakout_type.str.contains("BREAKDOWN", na=False)

    swing_sig = df.get("POTENTIAL_SWING_SIGNAL", pd.Series([""] * len(df))).fillna("")

    options_sig = df.get("OPTIONS_SIGNAL", pd.Series([""] * len(df))).fillna("")

    df["STAGE1_CAPITULATION"] = (
        (is_breakdown_candle & df["VOL_STRONG"].fillna(False))
        | (options_sig == "BUY_PUT")
        | swing_sig.isin(["POTENTIAL_LOW", "STRONG_POTENTIAL_LOW"])
    )

    df["RECENT_CAPITULATION"] = (
        df["STAGE1_CAPITULATION"]
        .rolling(watch_lookback, min_periods=1)
        .max()
        .astype(bool)
    )

    # --------------------------------------------------------
    # STAGE 2 - EARLY REVERSAL / DIVERGENCE (watchlist trigger)
    # --------------------------------------------------------

    macd_buy = df["MACD_SIGNAL"] == "MACD_BUY"

    adx_prev = df["ADX_TREND"].shift(1)

    adx_flip_to_bull = (adx_prev == "BEAR") & (df["ADX_TREND"] == "BULL")

    ha_not_yet_bullish = df["HA_TREND"].isin(["NEUTRAL", "STRONG_BEAR"])

    df["STAGE2_EARLY_REVERSAL"] = (
        (macd_buy | adx_flip_to_bull)
        & ha_not_yet_bullish
        & df["RECENT_CAPITULATION"]
    )

    # --------------------------------------------------------
    # STAGE 3 - CONFIRMED VOLUME BREAKOUT (the real entry)
    # --------------------------------------------------------

    is_breakout_candle = (
        breakout_type.str.contains("BREAKOUT", na=False)
        & ~breakout_type.str.contains("BREAKDOWN", na=False)
    )

    price_above_swing_high = (
        pd.notna(df["SWING_HIGH_REF"])
        & (df["Close"] > df["SWING_HIGH_REF"])
    )

    vol_expansion = df["VOL_MULTIPLE"] >= vol_multiple_threshold

    ema_bullish_order = df["EMA_7"] > df["EMA_20"]

    df["STAGE3_CONFIRMED_BREAKOUT"] = (
        is_breakout_candle
        & price_above_swing_high
        & vol_expansion
        & ema_bullish_order
    )

    # --------------------------------------------------------
    # STAGE 4 - TREND RIDE HEALTH + CONTINUATION BUYS
    # --------------------------------------------------------

    df["TREND_RIDE_OK"] = (
        (df["ADX_TREND"] == "BULL")
        & (df["EMA_7"] > df["EMA_20"])
        & (df["EMA_20"] > df["EMA_50"])
    )

    df["CONTINUATION_BUY"] = (
        df["TREND_RIDE_OK"] & macd_buy
    )

    is_bear = (df["ADX_TREND"] == "BEAR").astype(int)

    df["BEAR_STREAK"] = (
        is_bear.groupby((is_bear != is_bear.shift()).cumsum()).cumsum()
    )

    df["TREND_CAUTION"] = df["BEAR_STREAK"] >= trend_bear_persist

    # --------------------------------------------------------
    # OVERALL CURRENT STAGE LABEL
    # --------------------------------------------------------

    conditions = [
        df["STAGE3_CONFIRMED_BREAKOUT"],
        df["STAGE2_EARLY_REVERSAL"],
        df["TREND_CAUTION"],
        df["CONTINUATION_BUY"],
        df["TREND_RIDE_OK"],
    ]

    df["AI_PATTERN_STAGE"] = np.select(conditions, AI_STAGE_CHOICES, default="—")

    return df


def color_ai_stage(val):

    mapping = {
        "🚀 Confirmed Volume Breakout":
            "background-color:#0066CC;color:white;font-weight:bold;",
        "👀 Early Reversal Watch":
            "background-color:#FFD580;color:black;font-weight:bold;",
        "➕ Continuation Buy (trend pullback)":
            "background-color:#90EE90;color:black;font-weight:bold;",
        "📈 Riding Trend":
            "background-color:#ADD8E6;color:black;",
        "⚠️ Trend Caution (extended bear)":
            "background-color:#8B0000;color:white;font-weight:bold;",
    }

    return mapping.get(val, "")


# ============================================================
# DATA SOURCE MODE SWITCH
# ============================================================

st.caption(
    "Capitulation → Early Divergence → Volume-Confirmed Breakout → Trend-Ride, "
    "layered on top of the existing CPR / MACD breakout scanner."
)

data_source = st.radio(
    "Data Source",
    [
        "📡 Yahoo Finance (Symbol List)",
        "📁 Upload CSV Export(s)",
    ],
    horizontal=True,
)


# ============================================================
# ============================================================
# MODE 1 — YAHOO FINANCE (SYMBOL LIST)
# ============================================================
# ============================================================

if data_source == "📡 Yahoo Finance (Symbol List)":

    symbols = st.session_state.get(
        "SYMBOLS",
        []
    )

    if not symbols:

        st.warning(
            "Upload a symbols CSV on the Home page first."
        )

        st.stop()

    # ========================================================
    # CENTRAL FILTER PANEL (was st.sidebar)
    # ========================================================

    with st.expander("📊 Filters", expanded=True):

        row1_c1, row1_c2, row1_c3 = st.columns(3)

        with row1_c1:

            f_cpr = st.multiselect(
                "CPR Trend (y vs dby)",
                [
                    "Ascending",
                    "Descending",
                    "Sideways"
                ],
                default=[
                    "Ascending",
                    "Sideways"
                ]
            )

        with row1_c2:

            f_ema = st.multiselect(
                "EMA Filter",
                [
                    "Close>EMA20",
                    "Close>EMA7",
                    "Close<EMA20",
                    "Close<EMA7"
                ],
                default=[]
            )

        with row1_c3:

            f_vol = st.multiselect(
                "Volume Filter",
                [
                    "Vol>Yday",
                    "Vol>5dAvg",
                    "Vol>2x5dAvg"
                ],
                default=[]
            )

        row2_c1, row2_c2, row2_c3 = st.columns(3)

        with row2_c1:

            f_break = st.multiselect(
                "Breakout Type",
                [
                    "Swing",
                    "CPR_Top",
                    "CPR_Bottom",
                    "52W",
                    "PreBreakout",
                    "Confirmed",
                    "MACD-SELL HIGH",
                    "MACD-LOW",
                    "MACD BUY",
                    "MACD SELL",
                ],
                default=[]
            )

        with row2_c2:

            f_macd = st.multiselect(
                "MACD Strategy",
                [
                    "MACD BUY",
                    "MACD SELL",
                    "MACD-SELL HIGH BREAKOUT",
                    "MACD-LOW BREAKDOWN",
                ],
                default=[]
            )

        with row2_c3:

            f_momo = st.multiselect(
                "Momentum Strength",
                [
                    "🔥 Strong Up",
                    "⚠️ Strong Down",
                    "↔️ Mild",
                    "Neutral"
                ],
                default=[
                    "🔥 Strong Up",
                    "↔️ Mild",
                    "Neutral"
                ]
            )

        row3_c1, row3_c2, row3_c3 = st.columns(3)

        with row3_c1:

            near_52w = st.multiselect(
                "Near 52W",
                [
                    "Near 52W High",
                    "Near 52W Low"
                ],
                default=[]
            )

        with row3_c2:

            f_ai_stage = st.multiselect(
                "🧠 AI Pattern Stage",
                AI_STAGE_CHOICES + ["—"],
                default=[]
            )

        with row3_c3:

            st.caption("AI Pattern Stage settings ⬇️")

        row4_c1, row4_c2, row4_c3 = st.columns(3)

        with row4_c1:

            ai_vol_multiple_threshold = st.slider(
                "Stage 3 min volume multiple (x AvgVol20)",
                min_value=1.5,
                max_value=6.0,
                value=3.0,
                step=0.25,
            )

        with row4_c2:

            ai_watch_lookback = st.slider(
                "Stage 2 lookback (candles since capitulation)",
                min_value=3,
                max_value=30,
                value=10,
                step=1,
            )

        with row4_c3:

            ai_trend_bear_persist = st.slider(
                "Candles of ADX=BEAR before Trend Caution",
                min_value=2,
                max_value=10,
                value=3,
                step=1,
            )

    # ========================================================
    # PROCESS SYMBOLS
    # ========================================================

    progress = st.progress(0.0)

    rows = []

    errors = []

    for i, sym in enumerate(symbols):

        try:

            # ================================================
            # LOAD DAILY DATA
            # ================================================

            d = load_daily(sym)

            # Need sufficient history for:
            # EMA26 + MACD signal + warm-up
            if len(d) < 100:

                progress.progress(
                    (i + 1) / len(symbols)
                )

                continue

            # ================================================
            # ENRICH
            # ================================================

            d = enrich_daily(d)

            # ================================================
            # SWINGS
            # ================================================

            d, sh_str, sl_str = detect_swings(
                d,
                left=2,
                right=2,
                top_n=5
            )

            # ================================================
            # MACD
            # ================================================

            d = add_macd_strategy(d)

            # ================================================
            # AI PATTERN STAGE (Capitulation -> Early Reversal
            # -> Confirmed Volume Breakout -> Trend Ride)
            # ================================================

            d = add_ai_stage_pattern(
                d,
                vol_multiple_threshold=ai_vol_multiple_threshold,
                watch_lookback=ai_watch_lookback,
                trend_bear_persist=ai_trend_bear_persist,
            )

            # ================================================
            # IMPORTANT:
            #
            # Last row may be today's still-forming candle.
            #
            # For a DAILY confirmed signal:
            #
            # signal_row = yesterday
            #
            # Previous row = day before yesterday
            # ================================================

            today = d.iloc[-1]

            yday = d.iloc[-2]

            dby = d.iloc[-3]

            # ================================================
            # SIGNAL DATE
            # ================================================

            signal_row = yday

            # ================================================
            # CPR
            # ================================================

            (
                y_piv,
                y_bc,
                y_tc,
                R1,
                S1,
                R2,
                S2
            ) = calc_cpr(
                yday["High"],
                yday["Low"],
                yday["Close"]
            )

            (
                dby_piv,
                dby_bc,
                dby_tc,
                *_
            ) = calc_cpr(
                dby["High"],
                dby["Low"],
                dby["Close"]
            )

            # ================================================
            # CPR TREND
            # ================================================

            cpr_y_trend = cpr_trend(
                y_piv,
                y_bc,
                y_tc,
                dby_piv,
                dby_bc,
                dby_tc
            )

            latest_tr = latest_cpr_trend(
                today["Close"],
                y_bc,
                y_tc
            )

            # ================================================
            # 52 WEEK
            # ================================================

            w_high = today["52W_High"]

            w_low = today["52W_Low"]

            near_flag = "—"

            if (
                pd.notna(w_high)
                and today["Close"] >= 0.98 * w_high
            ):
                near_flag = "Near 52W High"

            if (
                pd.notna(w_low)
                and today["Close"] <= 1.02 * w_low
            ):
                near_flag = "Near 52W Low"

            # ================================================
            # PRE-BREAKOUT
            # ================================================

            preBO = (

                pd.notna(
                    today["Last_Swing_High"]
                )

                and
                today["Close"] <
                today["Last_Swing_High"]

                and
                today["Close"] >=
                0.98 *
                today["Last_Swing_High"]

                and
                today["Volume"] >=
                0.6 *
                today["AvgVol20"]

                and
                today.get("VWROC", 0) >= 0

                and
                today.get("VPI", 0) >= 0

                and
                cpr_y_trend in [
                    "Ascending",
                    "Sideways"
                ]
            )

            # ================================================
            # PRE-BREAKDOWN
            # ================================================

            preBD = (

                pd.notna(
                    today["Last_Swing_Low"]
                )

                and
                today["Close"] >
                today["Last_Swing_Low"]

                and
                today["Close"] <=
                1.02 *
                today["Last_Swing_Low"]

                and
                today["Volume"] >=
                0.6 *
                today["AvgVol20"]

                and
                today.get("VWROC", 0) <= 0

                and
                today.get("VPI", 0) <= 0

                and
                cpr_y_trend in [
                    "Descending",
                    "Sideways"
                ]
            )

            # ================================================
            # RECENT SWING HIGH / LOW
            # ================================================

            swing_high_series = (
                d["Swing_High"]
                .dropna()
            )

            swing_low_series = (
                d["Swing_Low"]
                .dropna()
            )

            recent_swing_high = (
                swing_high_series.tail(5).max()
                if not swing_high_series.empty
                else np.nan
            )

            recent_swing_low = (
                swing_low_series.tail(5).min()
                if not swing_low_series.empty
                else np.nan
            )

            # ================================================
            # SWING BREAKOUT
            # ================================================

            swing_BO = (

                pd.notna(
                    recent_swing_high
                )

                and
                today["Close"] >=
                recent_swing_high * 0.999

                and
                today["Volume"] >
                1.5 *
                today["AvgVol20"]

                and
                today.get("VWROC", 0) >
                0.05

                and
                today.get("VPI", 0) >
                0.2

                and
                cpr_y_trend in [
                    "Ascending",
                    "Sideways"
                ]
            )

            # ================================================
            # SWING BREAKDOWN
            # ================================================

            swing_BD = (

                pd.notna(
                    recent_swing_low
                )

                and
                today["Close"] <=
                recent_swing_low * 1.001

                and
                today["Volume"] >
                1.5 *
                today["AvgVol20"]

                and
                today.get("VWROC", 0) <
                -0.05

                and
                today.get("VPI", 0) <
                -0.2

                and
                cpr_y_trend in [
                    "Descending",
                    "Sideways"
                ]
            )

            # ================================================
            # BASIC FILTER CONDITIONS
            # ================================================

            cond = {

                "Close>YdayHigh":
                    today["Close"] >
                    yday["High"],

                "Close<YdayLow":
                    today["Close"] <
                    yday["Low"],

                "Close>EMA20":
                    today["Close"] >
                    today["EMA20"],

                "Close>EMA7":
                    today["Close"] >
                    today["EMA7"],

                "Close<EMA20":
                    today["Close"] <
                    today["EMA20"],

                "Close<EMA7":
                    today["Close"] <
                    today["EMA7"],
            }

            # ================================================
            # VOLUME
            # ================================================

            vol5 = (
                d["Volume"].iloc[-6:-1].mean()
                if len(d) >= 6
                else d["Volume"].mean()
            )

            cond.update({

                "Vol>Yday":
                    today["Volume"] >
                    yday["Volume"],

                "Vol>5dAvg":
                    today["Volume"] >
                    vol5,

                "Vol>2x5dAvg":
                    today["Volume"] >
                    2 * vol5
            })

            # ================================================
            # NORMAL BREAKOUT TAGS
            # ================================================

            tags = breakout_tags(
                today,
                yday["High"],
                yday["Low"],
                y_bc,
                y_tc
            )

            # ================================================
            # MACD SIGNALS
            #
            # Use signal_row = completed yesterday candle.
            # ================================================

            macd_buy = bool(
                signal_row.get(
                    "MACD_BUY",
                    False
                )
            )

            macd_sell = bool(
                signal_row.get(
                    "MACD_SELL",
                    False
                )
            )

            macd_sell_high_breakout = bool(
                signal_row.get(
                    "MACD_SELL_HIGH_BREAKOUT",
                    False
                )
            )

            macd_low_breakdown = bool(
                signal_row.get(
                    "MACD_LOW_BREAKDOWN",
                    False
                )
            )

            # ================================================
            # AI PATTERN STAGE (from the completed yday candle)
            # ================================================

            ai_stage = signal_row.get(
                "AI_PATTERN_STAGE",
                "—"
            )

            ai_stage_early_reversal = bool(
                signal_row.get("STAGE2_EARLY_REVERSAL", False)
            )

            ai_stage_confirmed_breakout = bool(
                signal_row.get("STAGE3_CONFIRMED_BREAKOUT", False)
            )

            ai_stage_continuation_buy = bool(
                signal_row.get("CONTINUATION_BUY", False)
            )

            ai_stage_trend_ride_ok = bool(
                signal_row.get("TREND_RIDE_OK", False)
            )

            ai_stage_trend_caution = bool(
                signal_row.get("TREND_CAUTION", False)
            )

            ai_stage_vol_multiple = signal_row.get(
                "VOL_MULTIPLE",
                np.nan
            )

            ai_stage_adx_trend = signal_row.get(
                "ADX_TREND",
                ""
            )

            ai_stage_ha_trend = signal_row.get(
                "HA_TREND",
                ""
            )

            # ================================================
            # RULE-DEFINED SIGNAL FOR AI HISTORICAL PATTERN
            # ================================================
            # BUY / SELL = confirmed breakout/breakdown
            # Longbuy / Longsell = pre-breakout/pre-breakdown setup
            # MACD events are included without replacing the existing tags.
            signal_type = ""
            if swing_BO or macd_sell_high_breakout:
                signal_type = "BUY"
            elif swing_BD or macd_low_breakdown:
                signal_type = "SELL"
            elif preBO or macd_buy:
                signal_type = "Longbuy"
            elif preBD or macd_sell:
                signal_type = "Longsell"

            # Current feature vector uses ONLY the current candle and previously
            # confirmed structure.  It is then compared with historical setups.
            current_recent_hi = recent_swing_high
            current_recent_lo = recent_swing_low
            current_features = {
                "close_ema20_pct": (_safe_float(today["Close"]) / _safe_float(today["EMA20"], 1.0) - 1.0) * 100,
                "close_ema7_pct": (_safe_float(today["Close"]) / _safe_float(today["EMA7"], 1.0) - 1.0) * 100,
                "volume_ratio": _safe_float(today["Volume"]) / max(_safe_float(today["AvgVol20"], 1.0), 1e-9),
                "vwroc": _safe_float(today.get("VWROC", 0)),
                "vpi": _safe_float(today.get("VPI", 0)),
                "macd": _safe_float(signal_row.get("MACD", 0)),
                "macd_hist": _safe_float(signal_row.get("MACD_HIST", 0)),
                "macd_score": _safe_float(signal_row.get("MACD_SCORE", 0)),
                "dist_swing_high_pct": (_safe_float(today["Close"]) / _safe_float(current_recent_hi, np.nan) - 1.0) * 100
                    if pd.notna(current_recent_hi) else 0.0,
                "dist_swing_low_pct": (_safe_float(today["Close"]) / _safe_float(current_recent_lo, np.nan) - 1.0) * 100
                    if pd.notna(current_recent_lo) else 0.0,
            }

            ai_result = _ai_historical_pattern(
                d,
                signal_type,
                current_features,
                cpr_y_trend,
            )

            macd_breakout_type = (
                signal_row.get(
                    "MACD_BREAKOUT_TYPE",
                    ""
                )
            )

            # FIX: use the combined label (keeps MACD BUY/SELL
            # tag even when a breakout event fires the same day)
            # instead of the single-priority MACD_BREAKOUT_TYPE.
            macd_breakout_label = (
                signal_row.get(
                    "MACD_BREAKOUT_LABEL",
                    ""
                )
            )

            # ================================================
            # COMBINE BREAKOUT TYPES
            # ================================================

            tag_list = []

            if isinstance(tags, str):

                if tags.strip():

                    tag_list.extend(
                        [
                            x.strip()
                            for x in tags.split("+")
                            if x.strip()
                        ]
                    )

            elif isinstance(
                tags,
                (list, tuple, set)
            ):

                tag_list.extend(
                    [
                        str(x)
                        for x in tags
                        if str(x).strip()
                    ]
                )

            if macd_breakout_label:

                tag_list.extend(
                    [
                        x.strip()
                        for x in macd_breakout_label.split("+")
                        if x.strip()
                    ]
                )

            combined_tags = ", ".join(
                dict.fromkeys(tag_list)
            )

            # ================================================
            # SCORE
            # ================================================

            score = 0

            if cond["Close>YdayHigh"]:
                score += 1

            if cond["Vol>Yday"]:
                score += 1

            if cond["Close>EMA20"]:
                score += 1

            if cond["Close>EMA7"]:
                score += 1

            if cond["Vol>5dAvg"]:
                score += 2

            if cond["Vol>2x5dAvg"]:
                score += 2

            if "CPR_Top" in combined_tags:
                score += 1

            if "Swing" in combined_tags:
                score += 2

            if "52W" in combined_tags:
                score += 2

            if swing_BO:
                score += 3

            if macd_buy:
                score += 3

            if macd_sell:
                score += 3

            if macd_sell_high_breakout:
                score += 4

            if macd_low_breakdown:
                score += 4

            # ================================================
            # MARKET CAP (cached lookup)
            # ================================================

            market_cap = np.nan

            shares_outstanding, mcap_direct = get_shares_or_mcap(sym)

            if shares_outstanding:

                market_cap = (
                    today["Close"] *
                    shares_outstanding
                )

            elif mcap_direct:

                market_cap = mcap_direct

            # ================================================
            # MACD PRICE LEVELS
            #
            # Use signal_row because that is the last
            # completed daily candle.
            # ================================================

            macd_high_price = signal_row.get(
                "LAST_MACD_SELL_HIGH",
                np.nan
            )

            macd_low_price = signal_row.get(
                "LAST_MACD_BUY_LOW",
                np.nan
            )

            # ================================================
            # APPEND ROW
            # ================================================

            rows.append({

                "Symbol": sym,

                # =============================================
                # SIGNAL + AI HISTORICAL PATTERN
                # =============================================
                "Signal": signal_type,
                "AI_Pattern": ai_result["AI_Pattern"],
                "AI_Confidence": ai_result["AI_Confidence"],
                "Historical_Setups": ai_result["Historical_Setups"],
                "Historical_Wins": ai_result["Historical_Wins"],
                "Historical_Losses": ai_result["Historical_Losses"],
                "Historical_WinRate": ai_result["Historical_WinRate"],
                "Avg_Favorable_Move_%": ai_result["Avg_Favorable_Move_%"],
                "Avg_Adverse_Move_%": ai_result["Avg_Adverse_Move_%"],
                "Median_Favorable_Move_%": ai_result["Median_Favorable_Move_%"],
                "Typical_Holding_Days": ai_result["Typical_Holding_Days"],
                "Historical_Result": ai_result["Historical_Result"],
                "Similar_Patterns": ai_result["Similar_Patterns"],

                # =============================================
                # AI PATTERN STAGE (Capitulation -> Early
                # Reversal -> Confirmed Volume Breakout ->
                # Trend Ride)
                # =============================================

                "AI_Stage": ai_stage,

                "AI_Stage_Early_Reversal": ai_stage_early_reversal,

                "AI_Stage_Confirmed_Breakout": ai_stage_confirmed_breakout,

                "AI_Stage_Continuation_Buy": ai_stage_continuation_buy,

                "AI_Stage_Trend_Ride_OK": ai_stage_trend_ride_ok,

                "AI_Stage_Trend_Caution": ai_stage_trend_caution,

                "AI_Stage_Vol_Multiple":
                    round(ai_stage_vol_multiple, 2)
                    if pd.notna(ai_stage_vol_multiple)
                    else np.nan,

                "AI_Stage_ADX_Trend": ai_stage_adx_trend,

                "AI_Stage_HA_Trend": ai_stage_ha_trend,

                "Signal_Date":
                    signal_row.name.strftime(
                        "%Y-%m-%d"
                    )
                    if hasattr(
                        signal_row.name,
                        "strftime"
                    )
                    else str(
                        signal_row.name
                    ),

                "Close":
                    round(
                        today["Close"],
                        2
                    ),

                "Yday_High":
                    round(
                        yday["High"],
                        2
                    ),

                "Yday_Low":
                    round(
                        yday["Low"],
                        2
                    ),

                "EMA20":
                    round(
                        today["EMA20"],
                        2
                    ),

                "EMA7":
                    round(
                        today["EMA7"],
                        2
                    ),

                # =============================================
                # MACD
                # =============================================

                "MACD":
                    round(
                        signal_row["MACD"],
                        4
                    )
                    if pd.notna(
                        signal_row["MACD"]
                    )
                    else np.nan,

                "MACD_Signal":
                    round(
                        signal_row["MACD_SIGNAL"],
                        4
                    )
                    if pd.notna(
                        signal_row["MACD_SIGNAL"]
                    )
                    else np.nan,

                "MACD_Hist":
                    round(
                        signal_row["MACD_HIST"],
                        4
                    )
                    if pd.notna(
                        signal_row["MACD_HIST"]
                    )
                    else np.nan,

                "MACD_BUY":
                    macd_buy,

                "MACD_SELL":
                    macd_sell,

                "MACD_BUY_SCORE":
                    int(
                        signal_row[
                            "MACD_BUY_SCORE"
                        ]
                    ),

                "MACD_SELL_SCORE":
                    int(
                        signal_row[
                            "MACD_SELL_SCORE"
                        ]
                    ),

                "MACD_SCORE":
                    int(
                        signal_row[
                            "MACD_SCORE"
                        ]
                    ),

                "MACD_HIGH_PRICE":
                    round(
                        macd_high_price,
                        2
                    )
                    if pd.notna(
                        macd_high_price
                    )
                    else np.nan,

                "MACD_LOW_PRICE":
                    round(
                        macd_low_price,
                        2
                    )
                    if pd.notna(
                        macd_low_price
                    )
                    else np.nan,

                "MACD_SELL_HIGH_BREAKOUT":
                    macd_sell_high_breakout,

                "MACD_LOW_BREAKDOWN":
                    macd_low_breakdown,

                "MACD_BREAKOUT_TYPE":
                    macd_breakout_type,

                "MACD_BREAKOUT_LABEL":
                    macd_breakout_label,

                # =============================================
                # VOLUME
                # =============================================

                "Volume":
                    int(
                        today["Volume"]
                    ),

                "AvgVol20":
                    int(
                        today["AvgVol20"]
                    ),

                # =============================================
                # CPR
                # =============================================

                "CPR_Trend":
                    cpr_y_trend,

                "Intraday_CPR":
                    latest_tr,

                # =============================================
                # MOMENTUM
                # =============================================

                "Momentum_Strength":
                    today.get(
                        "Momentum_Strength",
                        "Neutral"
                    ),

                "Momentum_Trend":
                    today.get(
                        "Momentum_Trend",
                        ""
                    ),

                # =============================================
                # SWING
                # =============================================

                "Strong_Resistance":
                    sh_str,

                "Strong_Support":
                    sl_str,

                "Latest_Swing_High":
                    round(
                        today.get(
                            "Last_Swing_High",
                            np.nan
                        ),
                        2
                    )
                    if pd.notna(
                        today.get(
                            "Last_Swing_High",
                            np.nan
                        )
                    )
                    else np.nan,

                "Latest_Swing_Low":
                    round(
                        today.get(
                            "Last_Swing_Low",
                            np.nan
                        ),
                        2
                    )
                    if pd.notna(
                        today.get(
                            "Last_Swing_Low",
                            np.nan
                        )
                    )
                    else np.nan,

                # =============================================
                # 52 WEEK
                # =============================================

                "Near_52W_HighLow":
                    near_flag,

                "52W_High":
                    round(
                        w_high,
                        2
                    )
                    if pd.notna(w_high)
                    else np.nan,

                "52W_Low":
                    round(
                        w_low,
                        2
                    )
                    if pd.notna(w_low)
                    else np.nan,

                # =============================================
                # BREAKOUT
                # =============================================

                "Breakout_Type":
                    combined_tags,

                "PreBreakout":
                    preBO,

                "PreBreakdown":
                    preBD,

                "Confirmed_Breakout":
                    swing_BO,

                "Confirmed_Breakdown":
                    swing_BD,

                # =============================================
                # FILTERS
                # =============================================

                "Vol>Yday":
                    cond["Vol>Yday"],

                "Vol>5dAvg":
                    cond["Vol>5dAvg"],

                "Vol>2x5dAvg":
                    cond["Vol>2x5dAvg"],

                "Close>EMA20":
                    cond["Close>EMA20"],

                "Close>EMA7":
                    cond["Close>EMA7"],

                "Close<EMA20":
                    cond["Close<EMA20"],

                "Close<EMA7":
                    cond["Close<EMA7"],

                # =============================================
                # SCORE
                # =============================================

                "Score":
                    score,

                # =============================================
                # MARKET CAP
                # =============================================

                "Market_Cap":
                    round(
                        market_cap
                    )
                    if pd.notna(
                        market_cap
                    )
                    else np.nan
            })

        except Exception as e:

            # Do not silently hide errors anymore
            errors.append(
                f"{sym}: {str(e)}"
            )

        progress.progress(
            (i + 1) / len(symbols)
        )

    # ========================================================
    # BUILD DATAFRAME
    # ========================================================

    df = pd.DataFrame(rows)

    if df.empty:

        st.error(
            "No data built. Check symbols or try again."
        )

        if errors:

            with st.expander(
                "Scanner errors"
            ):

                for err in errors:
                    st.write(err)

        st.stop()

    # ========================================================
    # MARKET CAP DISPLAY
    # ========================================================

    df["Market_Cap_Display"] = (
        df["Market_Cap"]
        .apply(format_market_cap)
    )

    # ========================================================
    # APPLY FILTERS
    # ========================================================

    mask = pd.Series(
        True,
        index=df.index
    )

    # ========================================================
    # CPR
    # ========================================================

    if f_cpr:

        mask &= (
            df["CPR_Trend"]
            .isin(f_cpr)
        )

    # ========================================================
    # BREAKOUT FILTER
    # ========================================================

    for tag in f_break:

        if tag == "PreBreakout":

            mask &= (
                df["PreBreakout"] == True
            )

        elif tag == "Confirmed":

            mask &= (
                df["Confirmed_Breakout"] == True
            )

        elif tag == "MACD-SELL HIGH":

            mask &= (
                df[
                    "MACD_SELL_HIGH_BREAKOUT"
                ] == True
            )

        elif tag == "MACD-LOW":

            mask &= (
                df[
                    "MACD_LOW_BREAKDOWN"
                ] == True
            )

        elif tag == "MACD BUY":

            mask &= (
                df["MACD_BUY"] == True
            )

        elif tag == "MACD SELL":

            mask &= (
                df["MACD_SELL"] == True
            )

        else:

            mask &= (
                df[
                    "Breakout_Type"
                ]
                .str.contains(
                    tag,
                    na=False
                )
            )

    # ========================================================
    # EMA FILTER
    # ========================================================

    if f_ema:

        for k in f_ema:

            mask &= (
                df[k] == True
            )

    # ========================================================
    # VOLUME FILTER
    # ========================================================

    if f_vol:

        for k in f_vol:

            mask &= (
                df[k] == True
            )

    # ========================================================
    # MOMENTUM
    # ========================================================

    if f_momo:

        mask &= (
            df[
                "Momentum_Strength"
            ]
            .isin(f_momo)
        )

    # ========================================================
    # 52W
    # ========================================================

    if near_52w:

        mask &= (
            df[
                "Near_52W_HighLow"
            ]
            .isin(near_52w)
        )

    # ========================================================
    # MACD FILTER
    # ========================================================

    for macd_filter in f_macd:

        mask &= (
            df[
                "MACD_BREAKOUT_TYPE"
            ]
            == macd_filter
        )

    # ========================================================
    # AI PATTERN STAGE FILTER
    # ========================================================

    if f_ai_stage:

        mask &= (
            df["AI_Stage"]
            .isin(f_ai_stage)
        )

    # ========================================================
    # FINAL VIEW
    # ========================================================

    view = (
        df[mask]
        .sort_values(
            [
                "Score",
                "MACD_SCORE",
                "Close"
            ],
            ascending=[
                False,
                False,
                False
            ]
        )
        .reset_index(drop=True)
    )

    # ========================================================
    # DISPLAY DATAFRAME
    # ========================================================

    view_display = view.drop(
        columns=[
            "Market_Cap"
        ],
        errors="ignore"
    )

    st.subheader(
        f"Results — {len(view_display)} stocks"
    )

    # ========================================================
    # STYLING
    # ========================================================

    def highlight_breakout(row):

        styles = [""] * len(row)

        if row.get(
            "MACD_SELL_HIGH_BREAKOUT",
            False
        ):

            styles = [
                "background-color: #0066CC; "
                "color: white; "
                "font-weight: bold;"
            ] * len(row)

        elif row.get(
            "MACD_LOW_BREAKDOWN",
            False
        ):

            styles = [
                "background-color: #8B0000; "
                "color: white; "
                "font-weight: bold;"
            ] * len(row)

        elif row.get(
            "MACD_BUY",
            False
        ):

            styles = [
                "background-color: #B6D7A8; "
                "color: black; "
                "font-weight: bold;"
            ] * len(row)

        elif row.get(
            "MACD_SELL",
            False
        ):

            styles = [
                "background-color: #F4CCCC; "
                "color: black; "
                "font-weight: bold;"
            ] * len(row)

        elif row.get(
            "Confirmed_Breakout",
            False
        ):

            styles = [
                "background-color: #228B22; "
                "color: white; "
                "font-weight: bold;"
            ] * len(row)

        elif row.get(
            "PreBreakout",
            False
        ):

            styles = [
                "background-color: #FFD580; "
                "color: black; "
                "font-weight: bold;"
            ] * len(row)

        elif row.get(
            "PreBreakdown",
            False
        ):

            styles = [
                "background-color: #FFB6B6; "
                "color: black;"
            ] * len(row)

        elif (
            row["Volume"] >
            row["AvgVol20"]

            and

            row["Close"] >
            row["EMA20"]

            and

            row["Close"] >
            row["Yday_High"]
        ):

            styles = [
                "background-color: #90EE90; "
                "color: black; "
                "font-weight: bold;"
            ] * len(row)

        elif (
            row["Close"] <
            row["EMA20"]

            and

            row["Volume"] <
            row["AvgVol20"]
        ):

            styles = [
                "background-color: #f4cccc; "
                "color: black;"
            ] * len(row)

        return styles

    # ========================================================
    # CPR COLOR
    # ========================================================

    def color_cpr(val):

        if val == "Ascending":

            return (
                "background-color: #ADD8E6;"
            )

        elif val == "Descending":

            return (
                "background-color: #FFD580;"
            )

        return ""

    # ========================================================
    # MACD COLOR
    # ========================================================

    def color_macd_signal(val):

        if val == "MACD BUY":

            return (
                "background-color: #90EE90;"
                "color: black;"
                "font-weight: bold;"
            )

        if val == "MACD SELL":

            return (
                "background-color: #FFB6B6;"
                "color: black;"
                "font-weight: bold;"
            )

        if val == "MACD-SELL HIGH BREAKOUT":

            return (
                "background-color: #0066CC;"
                "color: white;"
                "font-weight: bold;"
            )

        if val == "MACD-LOW BREAKDOWN":

            return (
                "background-color: #8B0000;"
                "color: white;"
                "font-weight: bold;"
            )

        return ""

    # ========================================================
    # VOLUME COLOR
    # ========================================================

    def color_volume(
        val,
        avg_vol
    ):

        try:

            if val > 2 * avg_vol:

                return (
                    "background-color: #006600;"
                    "color: white;"
                    "font-weight: bold;"
                )

            elif val > avg_vol:

                return (
                    "background-color: #90EE90;"
                    "color: black;"
                    "font-weight: bold;"
                )

            return ""

        except Exception:

            return ""

    # ========================================================
    # APPLY STYLING
    # ========================================================

    def apply_volume_style(df):

        styled = df.style

        styled = styled.apply(
            highlight_breakout,
            axis=1
        )

        if "CPR_Trend" in df.columns:

            styled = styled.map(
                color_cpr,
                subset=[
                    "CPR_Trend"
                ]
            )

        if "MACD_BREAKOUT_TYPE" in df.columns:

            styled = styled.map(
                color_macd_signal,
                subset=[
                    "MACD_BREAKOUT_TYPE"
                ]
            )

        if "AI_Stage" in df.columns:

            styled = styled.map(
                color_ai_stage,
                subset=[
                    "AI_Stage"
                ]
            )

        def highlight_volume(row):

            style_row = [
                ""
            ] * len(row)

            if (
                "Volume" in df.columns
                and
                "AvgVol20" in df.columns
            ):

                vol = row.get(
                    "Volume"
                )

                avg_vol = row.get(
                    "AvgVol20"
                )

                if (
                    vol is not None
                    and
                    avg_vol is not None
                    and
                    pd.notna(vol)
                    and
                    pd.notna(avg_vol)
                ):

                    style = color_volume(
                        vol,
                        avg_vol
                    )

                    if style:

                        idx = list(
                            df.columns
                        ).index(
                            "Volume"
                        )

                        style_row[idx] = style

            return style_row

        styled = styled.apply(
            highlight_volume,
            axis=1
        )

        return styled

    # ========================================================
    # DISPLAY
    # ========================================================

    styled_view = apply_volume_style(
        view_display
    )

    st.dataframe(
        styled_view,
        width="stretch",
        height=650
    )

    # ========================================================
    # MACD SIGNAL SUMMARY
    # ========================================================

    st.subheader(
        "📊 MACD Strategy Summary"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "MACD BUY",
            int(
                view[
                    "MACD_BUY"
                ].sum()
            )
        )

    with col2:

        st.metric(
            "MACD SELL",
            int(
                view[
                    "MACD_SELL"
                ].sum()
            )
        )

    with col3:

        st.metric(
            "MACD-SELL HIGH BREAKOUT",
            int(
                view[
                    "MACD_SELL_HIGH_BREAKOUT"
                ].sum()
            )
        )

    with col4:

        st.metric(
            "MACD-LOW BREAKDOWN",
            int(
                view[
                    "MACD_LOW_BREAKDOWN"
                ].sum()
            )
        )

    # ========================================================
    # AI PATTERN STAGE SUMMARY
    # ========================================================

    st.subheader(
        "🧠 AI Pattern Stage Summary"
    )

    ai_col1, ai_col2, ai_col3, ai_col4 = st.columns(4)

    with ai_col1:

        st.metric(
            "🚀 Confirmed Volume Breakout",
            int(view["AI_Stage_Confirmed_Breakout"].sum())
        )

    with ai_col2:

        st.metric(
            "👀 Early Reversal Watch",
            int(view["AI_Stage_Early_Reversal"].sum())
        )

    with ai_col3:

        st.metric(
            "➕ Continuation Buy",
            int(view["AI_Stage_Continuation_Buy"].sum())
        )

    with ai_col4:

        st.metric(
            "⚠️ Trend Caution",
            int(view["AI_Stage_Trend_Caution"].sum())
        )

    ai_active = view[
        (
            view["AI_Stage_Early_Reversal"]
            |
            view["AI_Stage_Confirmed_Breakout"]
            |
            view["AI_Stage_Continuation_Buy"]
            |
            view["AI_Stage_Trend_Caution"]
        )
    ].copy()

    if not ai_active.empty:

        st.subheader(
            "🧠 Active AI Pattern Stage Signals"
        )

        ai_display_cols = [
            "Symbol",
            "Signal_Date",
            "Close",
            "AI_Stage",
            "AI_Stage_ADX_Trend",
            "AI_Stage_HA_Trend",
            "AI_Stage_Vol_Multiple",
            "Latest_Swing_High",
            "Latest_Swing_Low",
            "EMA7",
            "EMA20",
        ]

        ai_display_cols = [
            c
            for c in ai_display_cols
            if c in ai_active.columns
        ]

        st.dataframe(
            ai_active[ai_display_cols],
            width="stretch",
            height=400
        )

        st.caption(
            "⚠️ A Confirmed Volume Breakout is a high-quality watchlist trigger, "
            "not a guaranteed win — pair it with a stop below the breakout "
            "candle's low and confirm the level holds for a few more candles "
            "before adding size."
        )

    # ========================================================
    # MACD ACTIVE SIGNALS
    # ========================================================

    macd_active = view[
        (
            view["MACD_BUY"]
            |
            view["MACD_SELL"]
            |
            view["MACD_SELL_HIGH_BREAKOUT"]
            |
            view["MACD_LOW_BREAKDOWN"]
        )
    ].copy()

    if not macd_active.empty:

        st.subheader(
            "🔥 Active MACD Signals"
        )

        macd_display_cols = [

            "Symbol",

            "Signal_Date",

            "Close",

            "MACD",

            "MACD_Signal",

            "MACD_Hist",

            "MACD_BUY",

            "MACD_SELL",

            "MACD_BUY_SCORE",

            "MACD_SELL_SCORE",

            "MACD_SCORE",

            "MACD_HIGH_PRICE",

            "MACD_LOW_PRICE",

            "MACD_SELL_HIGH_BREAKOUT",

            "MACD_LOW_BREAKDOWN",

            "MACD_BREAKOUT_LABEL",
        ]

        macd_display_cols = [
            c
            for c in macd_display_cols
            if c in macd_active.columns
        ]

        st.dataframe(
            macd_active[
                macd_display_cols
            ],
            width="stretch",
            height=400
        )

    # ========================================================
    # DEBUG / ERRORS
    # ========================================================

    if errors:

        with st.expander(
            f"⚠️ {len(errors)} symbols had errors"
        ):

            for err in errors:

                st.write(err)

    # ========================================================
    # DOWNLOAD
    # ========================================================

    st.download_button(

        "📥 Download Results CSV",

        data=view.to_csv(
            index=False
        ).encode("utf-8"),

        file_name="breakout_results.csv",

        mime="text/csv"
    )


# ============================================================
# ============================================================
# MODE 2 — UPLOAD CSV EXPORT(S)
# ============================================================
# ============================================================

else:

    st.info(
        "Upload the per-symbol indicator export CSVs (same format as the "
        "JNKINDIA / AEGISVOPAK exports — DateTime, OHLC, BREAKOUT_TYPE, "
        "MACD_SIGNAL, HA_TREND, ADX_TREND, EMA_7/20/50, VOL_STRONG, "
        "OPTIONS_SIGNAL, POTENTIAL_SWING_SIGNAL, etc.) to run the 4-stage "
        "AI pattern directly off their own pre-computed columns."
    )

    uploaded_files = st.file_uploader(
        "Upload symbol CSVs",
        type=["csv"],
        accept_multiple_files=True,
    )

    if not uploaded_files:

        st.stop()

    # ========================================================
    # CENTRAL FILTER / SETTINGS PANEL
    # ========================================================

    with st.expander("⚙️ Pattern Settings & Filters", expanded=True):

        s_c1, s_c2, s_c3 = st.columns(3)

        with s_c1:

            csv_vol_multiple_threshold = st.slider(
                "Min volume multiple for Stage 3 (x AvgVol20)",
                min_value=1.5,
                max_value=6.0,
                value=3.0,
                step=0.25,
                key="csv_vol_mult",
            )

        with s_c2:

            csv_watch_lookback = st.slider(
                "Stage 2 lookback window (candles since capitulation)",
                min_value=3,
                max_value=30,
                value=10,
                step=1,
                key="csv_lookback",
            )

        with s_c3:

            csv_trend_bear_persist = st.slider(
                "Candles of ADX=BEAR before Trend Caution fires",
                min_value=2,
                max_value=10,
                value=3,
                step=1,
                key="csv_bear_persist",
            )

        f_csv_stage = st.multiselect(
            "Show only these current stages",
            AI_STAGE_CHOICES + ["—"],
            default=[
                "🚀 Confirmed Volume Breakout",
                "👀 Early Reversal Watch",
                "➕ Continuation Buy (trend pullback)",
            ],
        )

    # ========================================================
    # PROCESS EACH SYMBOL
    # ========================================================

    csv_latest_rows = []

    csv_history_by_symbol = {}

    csv_errors = []

    for f in uploaded_files:

        sym = symbol_from_filename(f.name)

        try:

            raw = pd.read_csv(f, encoding="utf-8-sig")

            missing = [c for c in EXPORT_REQUIRED_COLS if c not in raw.columns]

            if missing:

                csv_errors.append(
                    f"{sym}: missing required columns {missing}"
                )

                continue

            enriched = compute_ai_pattern_from_export(
                raw,
                vol_multiple_threshold=csv_vol_multiple_threshold,
                watch_lookback=csv_watch_lookback,
                trend_bear_persist=csv_trend_bear_persist,
            )

            csv_history_by_symbol[sym] = enriched

            latest = enriched.iloc[-1]

            csv_latest_rows.append({

                "Symbol": sym,

                "Date": latest["DateTime"].strftime("%Y-%m-%d"),

                "Close": round(latest["Close"], 2),

                "AI_Stage": latest["AI_PATTERN_STAGE"],

                "ADX_TREND": latest["ADX_TREND"],

                "HA_TREND": latest["HA_TREND"],

                "MACD_SIGNAL": latest["MACD_SIGNAL"],

                "BREAKOUT_TYPE": latest["BREAKOUT_TYPE"],

                "Vol_Multiple": round(latest["VOL_MULTIPLE"], 2)
                    if pd.notna(latest["VOL_MULTIPLE"]) else np.nan,

                "Swing_High_Ref": round(latest["SWING_HIGH_REF"], 2)
                    if pd.notna(latest["SWING_HIGH_REF"]) else np.nan,

                "EMA_7": round(latest["EMA_7"], 2),

                "EMA_20": round(latest["EMA_20"], 2),

                "EMA_50": round(latest["EMA_50"], 2),

                "Trend_Ride_OK": bool(latest["TREND_RIDE_OK"]),

                "Bear_Streak": int(latest["BEAR_STREAK"]),
            })

        except Exception as e:

            csv_errors.append(f"{sym}: {e}")

    if not csv_latest_rows:

        st.error("No symbols could be processed.")

        if csv_errors:

            with st.expander("Errors"):

                for e in csv_errors:
                    st.write(e)

        st.stop()

    csv_summary = pd.DataFrame(csv_latest_rows)

    # ========================================================
    # APPLY STAGE FILTER
    # ========================================================

    if f_csv_stage:

        csv_view = csv_summary[
            csv_summary["AI_Stage"].isin(f_csv_stage)
        ].reset_index(drop=True)

    else:

        csv_view = csv_summary.copy()

    st.subheader(
        f"Current Snapshot — {len(csv_view)} of {len(csv_summary)} symbols"
    )

    styled_csv = csv_view.style.map(color_ai_stage, subset=["AI_Stage"])

    st.dataframe(styled_csv, width="stretch", height=500)

    # ========================================================
    # PER-SYMBOL HISTORY (backtest view)
    # ========================================================

    st.subheader("🔎 Per-Symbol Signal History")

    csv_sel_symbol = st.selectbox(
        "Inspect a symbol's full flagged history",
        sorted(csv_history_by_symbol.keys()),
    )

    if csv_sel_symbol:

        hist = csv_history_by_symbol[csv_sel_symbol]

        hist_flagged = hist[
            hist["STAGE2_EARLY_REVERSAL"]
            | hist["STAGE3_CONFIRMED_BREAKOUT"]
            | hist["CONTINUATION_BUY"]
            | hist["TREND_CAUTION"]
        ]

        hist_cols = [
            "DateTime", "Close", "AI_PATTERN_STAGE", "BREAKOUT_TYPE",
            "MACD_SIGNAL", "ADX_TREND", "HA_TREND", "VOL_MULTIPLE",
            "SWING_HIGH_REF", "EMA_7", "EMA_20", "EMA_50",
        ]

        st.dataframe(
            hist_flagged[hist_cols].sort_values("DateTime", ascending=False),
            width="stretch",
            height=400,
        )

        st.caption(
            f"{len(hist_flagged)} flagged candles out of {len(hist)} total "
            f"for {csv_sel_symbol}."
        )

        st.caption(
            "⚠️ A Confirmed Volume Breakout is a high-quality watchlist trigger, "
            "not a guaranteed win — one of the two case studies this pattern was "
            "built from had a volume-confirmed breakout that still failed. Pair "
            "it with a stop below the breakout candle's low."
        )

    # ========================================================
    # ERRORS
    # ========================================================

    if csv_errors:

        with st.expander(f"⚠️ {len(csv_errors)} symbols had errors"):

            for e in csv_errors:
                st.write(e)

    # ========================================================
    # DOWNLOAD
    # ========================================================

    st.download_button(
        "📥 Download Snapshot CSV",
        data=csv_summary.to_csv(index=False).encode("utf-8"),
        file_name="ai_pattern_snapshot.csv",
        mime="text/csv",
    )