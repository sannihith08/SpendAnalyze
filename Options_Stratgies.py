import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HA Swing Intraday Strategy",
    layout="wide"
)


st.markdown(
    """
    <style>
    div[data-testid="stFormSubmitButton"] button {
        background-color: #2E7D32;
        color: white;
        border-radius: 12px;
        border: none;
        font-weight: bold;
        height: 3em;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #388E3C;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# CONSTANTS
# ============================================================

INTRADAY_INTERVALS = {
    "1m",
    "2m",
    "5m",
    "15m",
    "1h"
}

DAILY_INTERVALS = {
    "1d",
    "1wk",
    "1mo"
}


# ============================================================
# YAHOO FINANCE PERIOD
# ============================================================

def get_yahoo_period(interval: str) -> str:

    return {
        "1m": "7d",
        "2m": "7d",
        "5m": "7d",
        "15m": "60d",
        "1h": "1y",
        "1d": "5y",
        "1wk": "5y",
        "1mo": "10y",
    }.get(interval, "60d")


# ============================================================
# FETCH YAHOO DATA
# ============================================================

@st.cache_data(ttl=60, show_spinner=False)
def fetch_yahoo_data(
    symbol: str,
    interval: str,
    period: str
) -> pd.DataFrame:

    try:

        df = yf.download(
            symbol,
            interval=interval,
            period=period,
            auto_adjust=False,
            progress=False,
            threads=False,
        )

    except Exception as e:

        st.error(
            f"Yahoo Finance error: {e}"
        )

        return pd.DataFrame()

    if df.empty:
        return df

    # --------------------------------------------------------
    # Handle MultiIndex columns
    # --------------------------------------------------------

    if isinstance(
        df.columns,
        pd.MultiIndex
    ):

        df.columns = (
            df.columns
            .get_level_values(0)
        )

    df = df.reset_index()

    date_col = (
        "Datetime"
        if "Datetime" in df.columns
        else "Date"
    )

    df = df.rename(
        columns={
            date_col: "DateTime"
        }
    )

    df["DateTime"] = pd.to_datetime(
        df["DateTime"]
    )

    # --------------------------------------------------------
    # Convert intraday timestamps to IST
    # --------------------------------------------------------

    if interval in INTRADAY_INTERVALS:

        if (
            df["DateTime"]
            .dt
            .tz is None
        ):

            df["DateTime"] = (
                df["DateTime"]
                .dt
                .tz_localize("UTC")
            )

        df["DateTime"] = (
            df["DateTime"]
            .dt
            .tz_convert("Asia/Kolkata")
        )

    else:

        df["DateTime"] = (
            df["DateTime"]
            .dt
            .tz_localize(None)
        )

    df = df.set_index(
        "DateTime",
        drop=False
    )

    df["TradeDate"] = (
        df["DateTime"]
        .dt
        .date
    )

    return df


# ============================================================
# HEIKIN ASHI
# ============================================================

def add_heikin_ashi(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    if df.empty:
        return df

    df["HA_Close"] = (
        df["Open"]
        + df["High"]
        + df["Low"]
        + df["Close"]
    ) / 4

    ha_open = np.zeros(
        len(df)
    )

    ha_open[0] = (
        df["Open"].iloc[0]
        + df["Close"].iloc[0]
    ) / 2

    for i in range(
        1,
        len(df)
    ):

        ha_open[i] = (
            ha_open[i - 1]
            + df["HA_Close"].iloc[i - 1]
        ) / 2

    df["HA_Open"] = ha_open

    df["HA_High"] = df[
        [
            "High",
            "HA_Open",
            "HA_Close"
        ]
    ].max(axis=1)

    df["HA_Low"] = df[
        [
            "Low",
            "HA_Open",
            "HA_Close"
        ]
    ].min(axis=1)

    df["HA_Bull"] = (
        df["HA_Close"]
        >
        df["HA_Open"]
    )

    df["HA_Color"] = np.where(
        df["HA_Bull"],
        "GREEN",
        "RED"
    )

    df["HA_TREND"] = np.select(
        [
            (
                (df["HA_Close"] > df["HA_Open"])
                &
                (df["HA_Low"] == df["HA_Open"])
            ),

            (
                (df["HA_Close"] < df["HA_Open"])
                &
                (df["HA_High"] == df["HA_Open"])
            ),
        ],
        [
            "STRONG_BULL",
            "STRONG_BEAR"
        ],
        default="NEUTRAL",
    )

    return df


# ============================================================
# CONFIRMED SWING HIGH / LOW
# ============================================================

def add_swings(
    df: pd.DataFrame,
    lookback: int = 2
) -> pd.DataFrame:
    """
    Confirmed swing high/low detector.

    Performance:
    - Vectorized rolling windows instead of a Python row-by-row loop.
    - The final `lookback` candles are not confirmed because future
      candles are required for confirmation.
    - Last swing levels are shifted by one candle to avoid using a
      swing that is only confirmed on the current row.
    """
    df = df.copy()
    window = (lookback * 2) + 1

    if len(df) < window:
        for col in [
            "SWING_HIGH", "SWING_LOW",
            "HA_SWING_HIGH", "HA_SWING_LOW"
        ]:
            df[col] = False

        for col in [
            "HA_SW_LOW", "HA_SW_HIGH",
            "LAST_SWING_LOW", "LAST_SWING_HIGH"
        ]:
            df[col] = np.nan

        return df

    # Normal price swings
    high_roll = df["High"].rolling(
        window=window,
        center=True,
        min_periods=window
    ).max()

    low_roll = df["Low"].rolling(
        window=window,
        center=True,
        min_periods=window
    ).min()

    df["SWING_HIGH"] = df["High"].eq(high_roll).fillna(False)
    df["SWING_LOW"] = df["Low"].eq(low_roll).fillna(False)

    # Heikin Ashi swings
    ha_high_roll = df["HA_High"].rolling(
        window=window,
        center=True,
        min_periods=window
    ).max()

    ha_low_roll = df["HA_Low"].rolling(
        window=window,
        center=True,
        min_periods=window
    ).min()

    df["HA_SWING_HIGH"] = df["HA_High"].eq(
        ha_high_roll
    ).fillna(False)

    df["HA_SWING_LOW"] = df["HA_Low"].eq(
        ha_low_roll
    ).fillna(False)

    # Last confirmed HA levels
    df["HA_SW_LOW"] = (
        df["Low"].where(df["HA_SWING_LOW"])
        .ffill()
        .round(2)
    )

    df["HA_SW_HIGH"] = (
        df["High"].where(df["HA_SWING_HIGH"])
        .ffill()
        .round(2)
    )

    # Last confirmed normal swing levels
    df["LAST_SWING_LOW"] = (
        df["Low"].where(df["SWING_LOW"])
        .ffill()
        .shift(1)
    )

    df["LAST_SWING_HIGH"] = (
        df["High"].where(df["SWING_HIGH"])
        .ffill()
        .shift(1)
    )

    return df


# ============================================================
# FIBONACCI SWING ENGINE
# ============================================================

def add_fibonacci_swings(
    df: pd.DataFrame,
    buffer_pct: float = 0.001,
    volume_mult: float = 1.20,
    strong_volume_mult: float = 1.50
) -> pd.DataFrame:
    """
    Fibonacci engine based on the latest confirmed Swing Low/High.

    Adds:
      - Fibonacci retracement: 23.6 / 38.2 / 50 / 61.8 / 78.6
      - Fibonacci extension: 127.2 / 161.8
      - Swing-high breakout / swing-low breakdown
      - Extension breakout / breakdown
      - 50%-61.8% pullback zones
      - Entry / SL / target / RR levels

    Signals use confirmed historical swing levels and do not use
    future candles for the current row.
    """
    df = df.copy()

    numeric_cols = [
        "FIB_SWING_LOW",
        "FIB_SWING_HIGH",
        "FIB_RANGE",
        "FIB_236",
        "FIB_382",
        "FIB_500",
        "FIB_618",
        "FIB_786",
        "FIB_1272",
        "FIB_1618",
        "FIB_ENTRY",
        "FIB_SL",
        "FIB_TARGET",
        "FIB_RR"
    ]

    for col in numeric_cols:
        df[col] = np.nan

    df["FIB_DIRECTION"] = ""
    df["FIB_ZONE"] = ""
    df["FIB_SIGNAL"] = ""
    df["FIB_SWING_BREAKOUT"] = False
    df["FIB_SWING_BREAKDOWN"] = False
    df["FIB_EXT_BREAKOUT"] = False
    df["FIB_EXT_BREAKDOWN"] = False
    df["FIB_VOLUME_CONFIRM"] = False
    df["FIB_STRONG_BREAKOUT"] = False
    df["FIB_STRONG_BREAKDOWN"] = False

    if df.empty:
        return df

    low = df["LAST_SWING_LOW"]
    high = df["LAST_SWING_HIGH"]

    valid_range = (
        low.notna()
        & high.notna()
        & high.gt(low)
    )

    df["FIB_SWING_LOW"] = low.where(valid_range)
    df["FIB_SWING_HIGH"] = high.where(valid_range)
    df["FIB_RANGE"] = (
        df["FIB_SWING_HIGH"] -
        df["FIB_SWING_LOW"]
    ).where(valid_range)

    # Determine which confirmed swing happened most recently.
    positions = np.arange(len(df))

    high_pos = pd.Series(
        np.where(df["SWING_HIGH"], positions, np.nan),
        index=df.index
    ).ffill()

    low_pos = pd.Series(
        np.where(df["SWING_LOW"], positions, np.nan),
        index=df.index
    ).ffill()

    # Latest swing HIGH after LOW => LOW -> HIGH bullish leg.
    # Latest swing LOW after HIGH => HIGH -> LOW bearish leg.
    bullish_leg = valid_range & high_pos.gt(low_pos)
    bearish_leg = valid_range & low_pos.gt(high_pos)

    swing_low = df["FIB_SWING_LOW"]
    swing_high = df["FIB_SWING_HIGH"]
    fib_range = df["FIB_RANGE"]

    # Retracement levels
    for ratio, col in [
        (0.236, "FIB_236"),
        (0.382, "FIB_382"),
        (0.500, "FIB_500"),
        (0.618, "FIB_618"),
        (0.786, "FIB_786"),
    ]:
        bull_level = swing_high - fib_range * ratio
        bear_level = swing_low + fib_range * ratio

        df[col] = np.where(
            bullish_leg,
            bull_level,
            np.where(
                bearish_leg,
                bear_level,
                np.nan
            )
        )

    # Extension levels
    df["FIB_1272"] = np.where(
        bullish_leg,
        swing_low + fib_range * 1.272,
        np.where(
            bearish_leg,
            swing_high - fib_range * 1.272,
            np.nan
        )
    )

    df["FIB_1618"] = np.where(
        bullish_leg,
        swing_low + fib_range * 1.618,
        np.where(
            bearish_leg,
            swing_high - fib_range * 1.618,
            np.nan
        )
    )

    df["FIB_DIRECTION"] = np.select(
        [bullish_leg, bearish_leg],
        ["BULLISH_LEG", "BEARISH_LEG"],
        default=""
    )

    # --------------------------------------------------------
    # Breakout / breakdown confirmation
    # --------------------------------------------------------
    price_buffer = df["Close"].abs() * buffer_pct

    volume_avg = (
        df["VOL_AVG_20"]
        if "VOL_AVG_20" in df.columns
        else df["Volume"].rolling(20).mean()
    )

    if {"EMA_7", "EMA_20"}.issubset(df.columns):
        ema_bull = df["EMA_7"] > df["EMA_20"]
        ema_bear = df["EMA_7"] < df["EMA_20"]
    else:
        ema_bull = pd.Series(True, index=df.index)
        ema_bear = pd.Series(True, index=df.index)

    bullish_candle = df["Close"] > df["Open"]
    bearish_candle = df["Close"] < df["Open"]

    volume_confirm = (
        df["Volume"] >= volume_mult * volume_avg
    ).fillna(False)

    strong_volume = (
        df["Volume"] >= strong_volume_mult * volume_avg
    ).fillna(False)

    df["FIB_VOLUME_CONFIRM"] = volume_confirm

    swing_high_level = (
        df["FIB_SWING_HIGH"] + price_buffer
    )

    swing_low_level = (
        df["FIB_SWING_LOW"] - price_buffer
    )

    # Crossing the swing level is required so the signal does not
    # repeat on every candle that remains above/below the level.
    df["FIB_SWING_BREAKOUT"] = (
        valid_range
        & bullish_candle
        & df["Close"].gt(swing_high_level)
        & df["Close"].shift(1).le(
            swing_high_level.shift(1)
        )
    ).fillna(False)

    df["FIB_SWING_BREAKDOWN"] = (
        valid_range
        & bearish_candle
        & df["Close"].lt(swing_low_level)
        & df["Close"].shift(1).ge(
            swing_low_level.shift(1)
        )
    ).fillna(False)

    # 127.2 extension breakout / breakdown
    df["FIB_EXT_BREAKOUT"] = (
        bullish_leg
        & bullish_candle
        & df["Close"].gt(df["FIB_1272"])
        & df["Close"].shift(1).le(
            df["FIB_1272"].shift(1)
        )
    ).fillna(False)

    df["FIB_EXT_BREAKDOWN"] = (
        bearish_leg
        & bearish_candle
        & df["Close"].lt(df["FIB_1272"])
        & df["Close"].shift(1).ge(
            df["FIB_1272"].shift(1)
        )
    ).fillna(False)

    df["FIB_STRONG_BREAKOUT"] = (
        (
            df["FIB_SWING_BREAKOUT"] |
            df["FIB_EXT_BREAKOUT"]
        )
        & volume_confirm
        & ema_bull
    )

    df["FIB_STRONG_BREAKDOWN"] = (
        (
            df["FIB_SWING_BREAKDOWN"] |
            df["FIB_EXT_BREAKDOWN"]
        )
        & volume_confirm
        & ema_bear
    )

    # --------------------------------------------------------
    # Pullback zones
    # --------------------------------------------------------
    bull_core_zone = (
        bullish_leg
        & df["Close"].between(
            np.minimum(df["FIB_618"], df["FIB_500"]),
            np.maximum(df["FIB_618"], df["FIB_500"])
        )
    )

    bear_core_zone = (
        bearish_leg
        & df["Close"].between(
            np.minimum(df["FIB_618"], df["FIB_500"]),
            np.maximum(df["FIB_618"], df["FIB_500"])
        )
    )

    bull_wide_zone = (
        bullish_leg
        & df["Close"].between(
            np.minimum(df["FIB_786"], df["FIB_382"]),
            np.maximum(df["FIB_786"], df["FIB_382"])
        )
    )

    bear_wide_zone = (
        bearish_leg
        & df["Close"].between(
            np.minimum(df["FIB_786"], df["FIB_382"]),
            np.maximum(df["FIB_786"], df["FIB_382"])
        )
    )

    df["FIB_ZONE"] = np.select(
        [
            bull_core_zone,
            bear_core_zone,
            bull_wide_zone,
            bear_wide_zone
        ],
        [
            "BULLISH_50_61.8_PULLBACK",
            "BEARISH_50_61.8_PULLBACK",
            "BULLISH_38.2_78.6_ZONE",
            "BEARISH_38.2_78.6_ZONE"
        ],
        default=""
    )

    # --------------------------------------------------------
    # Entry / SL / target
    # --------------------------------------------------------
    atr = (
        df["ATR_14"]
        if "ATR_14" in df.columns
        else (
            df["RANGE"].rolling(14).mean()
            if "RANGE" in df.columns
            else (
                (df["High"] - df["Low"]).rolling(14).mean()
            )
        )
    )

    atr_safe = atr.fillna(
        (df["High"] - df["Low"]).rolling(14).mean()
    )

    # 61.8 pullback as reference entry.
    df["FIB_ENTRY"] = np.where(
        bullish_leg | bearish_leg,
        df["FIB_618"],
        np.nan
    )

    df["FIB_SL"] = np.where(
        bullish_leg,
        swing_low - atr_safe.fillna(0) * 0.50,
        np.where(
            bearish_leg,
            swing_high + atr_safe.fillna(0) * 0.50,
            np.nan
        )
    )

    normal_bull_target = (
        swing_high - atr_safe.fillna(0) * 0.25
    )

    normal_bear_target = (
        swing_low + atr_safe.fillna(0) * 0.25
    )

    bull_target = np.where(
        df["FIB_EXT_BREAKOUT"],
        df["FIB_1618"],
        np.where(
            df["FIB_SWING_BREAKOUT"],
            df["FIB_1272"],
            normal_bull_target
        )
    )

    bear_target = np.where(
        df["FIB_EXT_BREAKDOWN"],
        df["FIB_1618"],
        np.where(
            df["FIB_SWING_BREAKDOWN"],
            df["FIB_1272"],
            normal_bear_target
        )
    )

    df["FIB_TARGET"] = np.where(
        bullish_leg,
        bull_target,
        np.where(
            bearish_leg,
            bear_target,
            np.nan
        )
    )

    risk = np.where(
        bullish_leg,
        df["FIB_ENTRY"] - df["FIB_SL"],
        np.where(
            bearish_leg,
            df["FIB_SL"] - df["FIB_ENTRY"],
            np.nan
        )
    )

    reward = np.where(
        bullish_leg,
        df["FIB_TARGET"] - df["FIB_ENTRY"],
        np.where(
            bearish_leg,
            df["FIB_ENTRY"] - df["FIB_TARGET"],
            np.nan
        )
    )

    df["FIB_RR"] = np.where(
        np.asarray(risk) > 0,
        np.asarray(reward) / np.asarray(risk),
        np.nan
    )

    # --------------------------------------------------------
    # Human-readable Fibonacci signal
    # --------------------------------------------------------
    df["FIB_SIGNAL"] = np.select(
        [
            df["FIB_STRONG_BREAKOUT"],
            df["FIB_STRONG_BREAKDOWN"],
            df["FIB_SWING_BREAKOUT"],
            df["FIB_SWING_BREAKDOWN"],
            df["FIB_EXT_BREAKOUT"],
            df["FIB_EXT_BREAKDOWN"],
            bull_core_zone & bullish_candle & ema_bull,
            bear_core_zone & bearish_candle & ema_bear
        ],
        [
            "FIB_STRONG_BREAKOUT",
            "FIB_STRONG_BREAKDOWN",
            "FIB_SWING_BREAKOUT",
            "FIB_SWING_BREAKDOWN",
            "FIB_1272_BREAKOUT",
            "FIB_1272_BREAKDOWN",
            "FIB_BULLISH_PULLBACK",
            "FIB_BEARISH_PULLBACK"
        ],
        default=""
    )

    return df


# ============================================================
# POTENTIAL / PREDICTIVE SWING HIGH + LOW
# ============================================================

def add_potential_swings(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Predict potential swing high / swing low candidates
    using ONLY current and historical information.

    IMPORTANT:
    This function intentionally does NOT use future candles.

    It is therefore an early-warning model, not a confirmed
    swing detector.

    Score components:

    1. Proximity to recent 20-bar extreme
    2. Wick rejection
    3. Candle direction
    4. EMA trend / slope
    5. Price position
    6. Volume confirmation
    """

    df = df.copy()

    # --------------------------------------------------------
    # INITIALIZE
    # --------------------------------------------------------

    df["POTENTIAL_SWING_HIGH"] = np.nan
    df["POTENTIAL_SWING_LOW"] = np.nan

    df["SWING_HIGH_SCORE"] = 0.0
    df["SWING_LOW_SCORE"] = 0.0

    df["POTENTIAL_SWING_SIGNAL"] = ""

    if len(df) < 20:
        return df

    # --------------------------------------------------------
    # BASIC CANDLE STRUCTURE
    # --------------------------------------------------------

    candle_range = (
        df["High"]
        -
        df["Low"]
    ).replace(
        0,
        np.nan
    )

    body = (
        df["Close"]
        -
        df["Open"]
    ).abs()

    upper_wick = (
        df["High"]
        -
        df[
            ["Open", "Close"]
        ].max(axis=1)
    )

    lower_wick = (
        df[
            ["Open", "Close"]
        ].min(axis=1)
        -
        df["Low"]
    )

    upper_wick_ratio = (
        upper_wick
        /
        candle_range
    ).clip(
        lower=0,
        upper=1
    )

    lower_wick_ratio = (
        lower_wick
        /
        candle_range
    ).clip(
        lower=0,
        upper=1
    )

    # --------------------------------------------------------
    # RECENT EXTREMES
    #
    # SHIFT(1) IS IMPORTANT.
    #
    # It means the current candle is compared against the
    # previously completed 20-bar range.
    # --------------------------------------------------------

    recent_high_20 = (
        df["High"]
        .rolling(20)
        .max()
        .shift(1)
    )

    recent_low_20 = (
        df["Low"]
        .rolling(20)
        .min()
        .shift(1)
    )

    recent_high_10 = (
        df["High"]
        .rolling(10)
        .max()
        .shift(1)
    )

    recent_low_10 = (
        df["Low"]
        .rolling(10)
        .min()
        .shift(1)
    )

    # --------------------------------------------------------
    # ATR-LIKE RANGE
    # --------------------------------------------------------

    tr = np.maximum(
        df["High"] - df["Low"],

        np.maximum(
            (
                df["High"]
                -
                df["Close"].shift(1)
            ).abs(),

            (
                df["Low"]
                -
                df["Close"].shift(1)
            ).abs()
        )
    )

    atr = (
        pd.Series(
            tr,
            index=df.index
        )
        .rolling(14)
        .mean()
    )

    # --------------------------------------------------------
    # EMA SLOPE
    # --------------------------------------------------------

    ema_fast = df["EMA_7"]

    ema20 = df["EMA_20"]

    ema50 = df["EMA_50"]

    ema_fast_slope_up = (
        ema_fast
        >
        ema_fast.shift(2)
    )

    ema_fast_slope_down = (
        ema_fast
        <
        ema_fast.shift(2)
    )

    ema20_slope_up = (
        ema20
        >
        ema20.shift(3)
    )

    ema20_slope_down = (
        ema20
        <
        ema20.shift(3)
    )

    # --------------------------------------------------------
    # TREND CONTEXT
    # --------------------------------------------------------

    bullish_trend = (
        (ema_fast > ema20)
        &
        (ema20 > ema50)
    )

    bearish_trend = (
        (ema_fast < ema20)
        &
        (ema20 < ema50)
    )

    # --------------------------------------------------------
    # PROXIMITY TO RECENT HIGH
    #
    # Current high close to previous 20-bar high.
    # ATR is used so the tolerance adapts to volatility.
    # --------------------------------------------------------

    high_distance = (
        recent_high_20
        -
        df["High"]
    ).abs()

    low_distance = (
        df["Low"]
        -
        recent_low_20
    ).abs()

    atr_safe = atr.replace(
        0,
        np.nan
    )

    near_recent_high = (
        (
            high_distance
            <=
            0.50 * atr_safe
        )
        |
        (
            df["High"]
            >=
            recent_high_20 * 0.997
        )
    )

    near_recent_low = (
        (
            low_distance
            <=
            0.50 * atr_safe
        )
        |
        (
            df["Low"]
            <=
            recent_low_20 * 1.003
        )
    )

    # --------------------------------------------------------
    # 1. EXTREME SCORE
    # --------------------------------------------------------

    high_extreme_score = np.where(
        near_recent_high,
        25,
        0
    )

    low_extreme_score = np.where(
        near_recent_low,
        25,
        0
    )

    # --------------------------------------------------------
    # 2. WICK REJECTION SCORE
    # --------------------------------------------------------

    high_wick_score = (
        (
            upper_wick_ratio
            >=
            0.30
        )
        .astype(int)
        *
        20
    )

    low_wick_score = (
        (
            lower_wick_ratio
            >=
            0.30
        )
        .astype(int)
        *
        20
    )

    # Stronger rejection gets additional weight
    high_wick_score += np.where(
        upper_wick_ratio >= 0.50,
        10,
        0
    )

    low_wick_score += np.where(
        lower_wick_ratio >= 0.50,
        10,
        0
    )

    # --------------------------------------------------------
    # 3. CANDLE DIRECTION
    # --------------------------------------------------------

    bearish_candle = (
        df["Close"]
        <
        df["Open"]
    )

    bullish_candle = (
        df["Close"]
        >
        df["Open"]
    )

    high_candle_score = np.where(
        bearish_candle,
        15,
        np.where(
            df["Close"] < df["High"],
            8,
            0
        )
    )

    low_candle_score = np.where(
        bullish_candle,
        15,
        np.where(
            df["Close"] > df["Low"],
            8,
            0
        )
    )

    # --------------------------------------------------------
    # 4. EMA / TREND SCORE
    #
    # At a potential HIGH:
    #     bearish slope / bearish alignment increases score.
    #
    # At a potential LOW:
    #     bullish slope / bullish alignment increases score.
    # --------------------------------------------------------

    high_trend_score = np.zeros(
        len(df)
    )

    low_trend_score = np.zeros(
        len(df)
    )

    high_trend_score += np.where(
        ema_fast_slope_down,
        10,
        0
    )

    high_trend_score += np.where(
        ema20_slope_down,
        5,
        0
    )

    high_trend_score += np.where(
        bearish_trend,
        5,
        0
    )

    low_trend_score += np.where(
        ema_fast_slope_up,
        10,
        0
    )

    low_trend_score += np.where(
        ema20_slope_up,
        5,
        0
    )

    low_trend_score += np.where(
        bullish_trend,
        5,
        0
    )

    # --------------------------------------------------------
    # 5. PRICE POSITION SCORE
    #
    # HIGH:
    # price closes below the upper part of the candle after
    # testing the high.
    #
    # LOW:
    # price closes above the lower part after testing the low.
    # --------------------------------------------------------

    high_close_rejection = (
        df["Close"]
        <
        (
            df["Low"]
            +
            0.65 * candle_range
        )
    )

    low_close_rejection = (
        df["Close"]
        >
        (
            df["Low"]
            +
            0.35 * candle_range
        )
    )

    high_price_score = np.where(
        high_close_rejection,
        10,
        0
    )

    low_price_score = np.where(
        low_close_rejection,
        10,
        0
    )

    # --------------------------------------------------------
    # 6. VOLUME SCORE
    # --------------------------------------------------------

    volume_avg = (
        df["Volume"]
        .rolling(20)
        .mean()
    )

    volume_ratio = (
        df["Volume"]
        /
        volume_avg.replace(
            0,
            np.nan
        )
    )

    high_volume_score = np.select(
        [
            volume_ratio >= 1.5,
            volume_ratio >= 1.2,
            volume_ratio >= 1.0
        ],
        [
            15,
            10,
            5
        ],
        default=0
    )

    low_volume_score = np.select(
        [
            volume_ratio >= 1.5,
            volume_ratio >= 1.2,
            volume_ratio >= 1.0
        ],
        [
            15,
            10,
            5
        ],
        default=0
    )

    # --------------------------------------------------------
    # TOTAL SCORES
    # --------------------------------------------------------

    high_score = (
        high_extreme_score
        +
        high_wick_score
        +
        high_candle_score
        +
        high_trend_score
        +
        high_price_score
        +
        high_volume_score
    )

    low_score = (
        low_extreme_score
        +
        low_wick_score
        +
        low_candle_score
        +
        low_trend_score
        +
        low_price_score
        +
        low_volume_score
    )

    # --------------------------------------------------------
    # NORMALIZE TO 100
    #
    # Maximum theoretical score is 100.
    # --------------------------------------------------------

    df["SWING_HIGH_SCORE"] = (
        pd.Series(
            high_score,
            index=df.index
        )
        .clip(0, 100)
        .round(1)
    )

    df["SWING_LOW_SCORE"] = (
        pd.Series(
            low_score,
            index=df.index
        )
        .clip(0, 100)
        .round(1)
    )

    # --------------------------------------------------------
    # CANDIDATE THRESHOLD
    #
    # 50 = possible candidate
    # 65 = stronger candidate
    # 75+ = very strong candidate
    # --------------------------------------------------------

    high_candidate = (
        df["SWING_HIGH_SCORE"]
        >=
        50
    )

    low_candidate = (
        df["SWING_LOW_SCORE"]
        >=
        50
    )

    # --------------------------------------------------------
    # POTENTIAL LEVEL
    #
    # Use the current extreme when it is a candidate.
    #
    # This is NOT a future swing value.
    # It represents the current price level that is showing
    # characteristics of becoming a swing.
    # --------------------------------------------------------

    potential_high_level = pd.concat(
        [
            df["High"],
            recent_high_10
        ],
        axis=1
    ).max(axis=1)

    potential_low_level = pd.concat(
        [
            df["Low"],
            recent_low_10
        ],
        axis=1
    ).min(axis=1)

    df.loc[
        high_candidate,
        "POTENTIAL_SWING_HIGH"
    ] = (
        potential_high_level[
            high_candidate
        ]
        .round(2)
    )

    df.loc[
        low_candidate,
        "POTENTIAL_SWING_LOW"
    ] = (
        potential_low_level[
            low_candidate
        ]
        .round(2)
    )

    # --------------------------------------------------------
    # SIGNAL
    # --------------------------------------------------------

    high_strong = (
        df["SWING_HIGH_SCORE"]
        >=
        65
    )

    low_strong = (
        df["SWING_LOW_SCORE"]
        >=
        65
    )

    df["POTENTIAL_SWING_SIGNAL"] = np.select(
        [
            high_strong & low_strong &
            (
                df["SWING_HIGH_SCORE"]
                >
                df["SWING_LOW_SCORE"]
            ),

            high_strong & low_strong &
            (
                df["SWING_LOW_SCORE"]
                >
                df["SWING_HIGH_SCORE"]
            ),

            high_strong,

            low_strong,

            high_candidate,

            low_candidate,
        ],
        [
            "POTENTIAL_HIGH",
            "POTENTIAL_LOW",
            "STRONG_POTENTIAL_HIGH",
            "STRONG_POTENTIAL_LOW",
            "POTENTIAL_HIGH",
            "POTENTIAL_LOW",
        ],
        default=""
    )

    return df


# ============================================================
# VOLUME PROFILE
# ============================================================

def add_volume_profile(
    df: pd.DataFrame,
    interval: str
) -> pd.DataFrame:

    df = df.copy()

    if interval in {
        "1m",
        "2m",
        "5m",
        "15m"
    }:

        df_vp = df[
            df["TradeDate"]
            ==
            df["TradeDate"].iloc[-1]
        ].copy()

    elif interval == "1h":

        df_vp = df.tail(
            100
        ).copy()

    elif interval in DAILY_INTERVALS:

        df_vp = df.tail(
            30
        ).copy()

    else:

        df_vp = df.tail(
            20
        ).copy()

    df["POC"] = np.nan
    df["VAL"] = np.nan
    df["VAH"] = np.nan

    if len(df_vp) < 20:
        return df

    price = (
        df_vp["High"]
        +
        df_vp["Low"]
    ) / 2

    if price.min() == price.max():
        return df

    bins = np.linspace(
        price.min(),
        price.max(),
        40
    )

    price_bins = pd.cut(
        price,
        bins=bins
    )

    volume_profile = (
        df_vp
        .groupby(
            price_bins,
            observed=False
        )["Volume"]
        .sum()
    )

    volume_profile = (
        volume_profile[
            volume_profile > 0
        ]
    )

    if volume_profile.empty:
        return df

    poc_bin = (
        volume_profile.idxmax()
    )

    total_volume = (
        volume_profile.sum()
    )

    cum_volume = 0

    value_area_bins = []

    for idx, vol in (
        volume_profile
        .sort_values(
            ascending=False
        )
        .items()
    ):

        cum_volume += vol

        value_area_bins.append(
            idx
        )

        if cum_volume >= (
            0.7 * total_volume
        ):

            break

    mids = [
        item.mid
        for item in value_area_bins
    ]

    val = min(mids)
    vah = max(mids)
    poc = poc_bin.mid

    if val <= poc <= vah:

        df["POC"] = round(
            poc,
            2
        )

        df["VAL"] = round(
            val,
            2
        )

        df["VAH"] = round(
            vah,
            2
        )

    return df


# ============================================================
# ORB
# ============================================================

def keep_first_signal(
    values: pd.Series
) -> list[str]:

    seen = False
    output = []

    for value in values:

        if value and not seen:

            output.append(
                value
            )

            seen = True

        else:

            output.append("")

    return output


def add_orb(
    df: pd.DataFrame,
    interval: str
) -> pd.DataFrame:

    df = df.copy()

    df["ORB_HIGH"] = np.nan
    df["ORB_LOW"] = np.nan
    df["ORB_SIGNAL"] = ""

    if interval in DAILY_INTERVALS or df.empty:
        return df

    hour = df["DateTime"].dt.hour
    minute = df["DateTime"].dt.minute

    orb_window = (
        (hour == 9)
        & (minute >= 15)
        & (minute < 30)
    )

    # Vectorized per-day ORB levels.
    df["ORB_HIGH"] = (
        df["High"]
        .where(orb_window)
        .groupby(df["TradeDate"])
        .transform("max")
    )

    df["ORB_LOW"] = (
        df["Low"]
        .where(orb_window)
        .groupby(df["TradeDate"])
        .transform("min")
    )

    after_orb = (
        (hour > 9)
        |
        (
            (hour == 9)
            & (minute >= 30)
        )
    )

    raw_signal = np.select(
        [
            after_orb & df["Close"].gt(df["ORB_HIGH"]),
            after_orb & df["Close"].lt(df["ORB_LOW"])
        ],
        [
            "ORB_BUY",
            "ORB_SELL"
        ],
        default=""
    )

    signal_series = pd.Series(
        raw_signal,
        index=df.index
    )

    # Keep only the first ORB signal of each trading day.
    signal_number = (
        signal_series.ne("")
        .groupby(df["TradeDate"])
        .cumsum()
    )

    df["ORB_SIGNAL"] = signal_series.where(
        signal_series.eq("") | signal_number.eq(1),
        ""
    )

    return df


# ============================================================
# CORE INDICATORS
# ============================================================


# ============================================================
# CORE INDICATORS
# ============================================================

def add_core_indicators(
    df: pd.DataFrame,
    ema_fast: int,
    ema_slow: int,
    rr: float
) -> pd.DataFrame:

    df = df.copy()

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df[f"EMA_{ema_fast}"] = (
        df["Close"]
        .ewm(
            span=ema_fast,
            adjust=False
        )
        .mean()
    )

    df[f"EMA_{ema_slow}"] = (
        df["Close"]
        .ewm(
            span=ema_slow,
            adjust=False
        )
        .mean()
    )

    df["EMA_7"] = (
        df["Close"]
        .ewm(
            span=7,
            adjust=False
        )
        .mean()
    )

    df["EMA_20"] = (
        df["Close"]
        .ewm(
            span=20,
            adjust=False
        )
        .mean()
    )

    df["EMA_50"] = (
        df["Close"]
        .ewm(
            span=50,
            adjust=False
        )
        .mean()
    )

    df["EMA_200"] = (
        df["Close"]
        .ewm(
            span=200,
            adjust=False
        )
        .mean()
    )

    # --------------------------------------------------------
    # VOLUME
    # --------------------------------------------------------

    df["VOL_AVG_20"] = (
        df["Volume"]
        .rolling(20)
        .mean()
    )

    df["VOL_STRONG"] = (
        df["Volume"]
        >
        df["VOL_AVG_20"]
    )

    df["VOL_HUGE"] = (
        df["Volume"]
        >
        1.2 * df["VOL_AVG_20"]
    )

    # --------------------------------------------------------
    # CANDLE
    # --------------------------------------------------------

    df["RANGE"] = (
        df["High"]
        -
        df["Low"]
    ).replace(
        0,
        np.nan
    )

    df["BODY"] = (
        df["Close"]
        -
        df["Open"]
    ).abs()

    df["STRONG_BODY"] = (
        df["BODY"]
        >=
        0.6 * df["RANGE"]
    )

    df["BUYER_DOMINANT"] = (
        (df["Close"] > df["Open"])
        &
        df["STRONG_BODY"]
        &
        df["VOL_HUGE"]
    )

    df["SELLER_DOMINANT"] = (
        (df["Close"] < df["Open"])
        &
        df["STRONG_BODY"]
        &
        df["VOL_HUGE"]
    )

    df["BUYER_PRICE_LEVEL"] = np.where(
        df["BUYER_DOMINANT"],
        df["Low"],
        np.nan
    )

    df["SELLER_PRICE_LEVEL"] = np.where(
        df["SELLER_DOMINANT"],
        df["High"],
        np.nan
    )

    # --------------------------------------------------------
    # PREVIOUS CANDLE
    # --------------------------------------------------------

    df["PREV_HIGH"] = (
        df["High"].shift(1)
    )

    df["PREV_LOW"] = (
        df["Low"].shift(1)
    )

    df["PREV_CLOSE"] = (
        df["Close"].shift(1)
    )

    df["PRICE_UP"] = (
        df["Close"]
        >
        df["PREV_CLOSE"]
    )

    df["PRICE_DOWN"] = (
        df["Close"]
        <
        df["PREV_CLOSE"]
    )

    # --------------------------------------------------------
    # PRICE BREAKOUT
    # --------------------------------------------------------

    df["PRICE_BREAKOUT"] = (
        (df["Close"] > df["PREV_HIGH"])
        &
        (df["Close"] > df["Open"])
        &
        (df["BODY"] > 0.4 * df["RANGE"])
    )

    df["PRICE_BREAKDOWN"] = (
        (df["Close"] < df["PREV_LOW"])
        &
        (df["Close"] < df["Open"])
        &
        (df["BODY"] > 0.4 * df["RANGE"])
    )

    df["PV_BREAKOUT"] = (
        df["PRICE_BREAKOUT"]
        &
        (
            df["Volume"]
            >=
            1.2 * df["VOL_AVG_20"]
        )
    )

    df["PV_BREAKDOWN"] = (
        df["PRICE_BREAKDOWN"]
        &
        (
            df["Volume"]
            >=
            1.2 * df["VOL_AVG_20"]
        )
    )

    df["PV_STRONG_BREAKOUT"] = (
        df["PRICE_BREAKOUT"]
        &
        (
            df["Volume"]
            >=
            1.5 * df["VOL_AVG_20"]
        )
        &
        (
            df[f"EMA_{ema_fast}"]
            >
            df[f"EMA_{ema_slow}"]
        )
    )

    df["PV_STRONG_BREAKDOWN"] = (
        df["PRICE_BREAKDOWN"]
        &
        (
            df["Volume"]
            >=
            1.5 * df["VOL_AVG_20"]
        )
        &
        (
            df[f"EMA_{ema_fast}"]
            <
            df[f"EMA_{ema_slow}"]
        )
    )

    # --------------------------------------------------------
    # DAY HIGH / LOW
    # --------------------------------------------------------

    day_high_so_far = (
        df.groupby(
            "TradeDate"
        )["High"]
        .cummax()
    )

    day_low_so_far = (
        df.groupby(
            "TradeDate"
        )["Low"]
        .cummin()
    )

    df["DAY_HIGH_SO_FAR"] = (
        day_high_so_far
        .groupby(
            df["TradeDate"]
        )
        .shift(1)
    )

    df["DAY_LOW_SO_FAR"] = (
        day_low_so_far
        .groupby(
            df["TradeDate"]
        )
        .shift(1)
    )

    day_buffer = (
        0.001 * df["Close"]
    )

    df["DAY_HIGH_BREAKOUT"] = (
        df["DAY_HIGH_SO_FAR"].notna()
        &
        (
            df["Close"]
            >
            df["DAY_HIGH_SO_FAR"]
            +
            day_buffer
        )
        &
        (df["Close"] > df["Open"])
    )

    df["DAY_LOW_BREAKDOWN"] = (
        df["DAY_LOW_SO_FAR"].notna()
        &
        (
            df["Close"]
            <
            df["DAY_LOW_SO_FAR"]
            -
            day_buffer
        )
        &
        (df["Close"] < df["Open"])
    )

    df["DAY_VOLUME_BREAKOUT"] = (
        df["DAY_HIGH_BREAKOUT"]
        &
        (
            df["Volume"]
            >=
            1.2 * df["VOL_AVG_20"]
        )
    )

    df["DAY_VOLUME_BREAKDOWN"] = (
        df["DAY_LOW_BREAKDOWN"]
        &
        (
            df["Volume"]
            >=
            1.2 * df["VOL_AVG_20"]
        )
    )

    df["DAY_STRONG_VOLUME_BREAKOUT"] = (
        df["DAY_HIGH_BREAKOUT"]
        &
        (
            df["Volume"]
            >=
            1.5 * df["VOL_AVG_20"]
        )
        &
        (
            df[f"EMA_{ema_fast}"]
            >
            df[f"EMA_{ema_slow}"]
        )
    )

    df["DAY_STRONG_VOLUME_BREAKDOWN"] = (
        df["DAY_LOW_BREAKDOWN"]
        &
        (
            df["Volume"]
            >=
            1.5 * df["VOL_AVG_20"]
        )
        &
        (
            df[f"EMA_{ema_fast}"]
            <
            df[f"EMA_{ema_slow}"]
        )
    )

    near_day_buffer = (
        0.002 * df["Close"]
    )

    df["NEAR_DAY_HIGH"] = (
        df["DAY_HIGH_SO_FAR"].notna()
        &
        (~df["DAY_HIGH_BREAKOUT"])
        &
        (
            df["Close"]
            >=
            df["DAY_HIGH_SO_FAR"]
            -
            near_day_buffer
        )
        &
        (
            df["Close"]
            <=
            df["DAY_HIGH_SO_FAR"]
            +
            day_buffer
        )
    )

    df["NEAR_DAY_LOW"] = (
        df["DAY_LOW_SO_FAR"].notna()
        &
        (~df["DAY_LOW_BREAKDOWN"])
        &
        (
            df["Close"]
            <=
            df["DAY_LOW_SO_FAR"]
            +
            near_day_buffer
        )
        &
        (
            df["Close"]
            >=
            df["DAY_LOW_SO_FAR"]
            -
            day_buffer
        )
    )

    # --------------------------------------------------------
    # SWING BREAKOUT
    # --------------------------------------------------------

    buffer = (
        0.001 * df["Close"]
    )

    df["PRICE_SW_HIGH_BREAKOUT"] = (
        df["LAST_SWING_HIGH"].notna()
        &
        (
            df["Close"]
            >
            df["LAST_SWING_HIGH"]
            +
            buffer
        )
        &
        (
            df[f"EMA_{ema_fast}"]
            >
            df[f"EMA_{ema_slow}"]
        )
        &
        (
            df["Volume"]
            >
            1.2 * df["VOL_AVG_20"]
        )
    )

    df["PRICE_SW_LOW_BREAKDOWN"] = (
        df["LAST_SWING_LOW"].notna()
        &
        (
            df["Close"]
            <
            df["LAST_SWING_LOW"]
            -
            buffer
        )
        &
        (
            df[f"EMA_{ema_fast}"]
            <
            df[f"EMA_{ema_slow}"]
        )
        &
        (
            df["Volume"]
            >
            1.2 * df["VOL_AVG_20"]
        )
    )

    # --------------------------------------------------------
    # FIBONACCI SWING ENGINE
    # --------------------------------------------------------
    df = add_fibonacci_swings(df)

    # --------------------------------------------------------
    # HA SWING SIGNAL
    # --------------------------------------------------------

    df["SIGNAL"] = ""

    buy_cond = (
        df["HA_SWING_LOW"].notna()
        &
        df["HA_Bull"]
        &
        (
            df[f"EMA_{ema_fast}"]
            >
            df[f"EMA_{ema_slow}"]
        )
        &
        (
            df["Close"]
            >
            df[f"EMA_{ema_fast}"]
        )
    )

    sell_cond = (
        df["HA_SWING_HIGH"].notna()
        &
        (~df["HA_Bull"])
        &
        (
            df[f"EMA_{ema_fast}"]
            <
            df[f"EMA_{ema_slow}"]
        )
        &
        (
            df["Close"]
            <
            df[f"EMA_{ema_fast}"]
        )
    )

    df.loc[
        buy_cond,
        "SIGNAL"
    ] = "BUY"

    df.loc[
        ~buy_cond & sell_cond,
        "SIGNAL"
    ] = "SELL"

    # --------------------------------------------------------
    # STOP LOSS
    # --------------------------------------------------------

    df["SL"] = np.where(
        df["SIGNAL"] == "BUY",
        df["HA_SW_LOW"] - 0.1,

        np.where(
            df["SIGNAL"] == "SELL",
            df["HA_SW_HIGH"] + 0.1,
            np.nan
        )
    )

    # --------------------------------------------------------
    # TARGET
    # --------------------------------------------------------

    df["TARGET"] = np.where(
        df["SIGNAL"] == "BUY",

        df["Close"]
        +
        (
            df["Close"]
            -
            df["SL"]
        )
        *
        rr,

        np.where(
            df["SIGNAL"] == "SELL",

            df["Close"]
            -
            (
                df["SL"]
                -
                df["Close"]
            )
            *
            rr,

            np.nan
        )
    )

    df = add_breakout_labels(df)

    df = add_smart_money(
        df,
        ema_fast,
        ema_slow
    )

    df = add_adx_and_options_signal(
        df,
        ema_fast,
        ema_slow
    )

    df = add_buy_strength_signals(
        df
    )

    return df


# ============================================================
# MACD + CPR
# ============================================================

def add_macd_cpr_signal(
    df: pd.DataFrame,
    ema_fast: int,
    ema_slow: int
) -> pd.DataFrame:

    df = df.copy()

    df["EMA_12"] = (
        df["Close"]
        .ewm(
            span=12,
            adjust=False
        )
        .mean()
    )

    df["EMA_26"] = (
        df["Close"]
        .ewm(
            span=26,
            adjust=False
        )
        .mean()
    )

    df["MACD"] = (
        df["EMA_12"]
        -
        df["EMA_26"]
    )

    df["MACD_SIGNAL_LINE"] = (
        df["MACD"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    df["MACD_HIST"] = (
        df["MACD"]
        -
        df["MACD_SIGNAL_LINE"]
    )

    df["MACD_BULL_CROSS"] = (
        (df["MACD"] > df["MACD_SIGNAL_LINE"])
        &
        (
            df["MACD"].shift(1)
            <=
            df["MACD_SIGNAL_LINE"].shift(1)
        )
    )

    df["MACD_BEAR_CROSS"] = (
        (df["MACD"] < df["MACD_SIGNAL_LINE"])
        &
        (
            df["MACD"].shift(1)
            >=
            df["MACD_SIGNAL_LINE"].shift(1)
        )
    )

    df["MACD_SIGNAL"] = np.select(
        [
            df["MACD_BULL_CROSS"],
            df["MACD_BEAR_CROSS"]
        ],
        [
            "MACD_BUY",
            "MACD_SELL"
        ],
        default="NO_TRADE",
    )

    if "TR" not in df.columns:

        df["TR"] = np.maximum(
            df["High"] - df["Low"],
            np.maximum(
                (
                    df["High"]
                    -
                    df["Close"].shift(1)
                ).abs(),

                (
                    df["Low"]
                    -
                    df["Close"].shift(1)
                ).abs()
            )
        )

    df["ATR_14"] = (
        df["TR"]
        .rolling(14)
        .mean()
    )

    # --------------------------------------------------------
    # DIVERGENCE
    # --------------------------------------------------------

    df["PRICE_LOWER_LOW"] = (
        df["Low"]
        <
        df["Low"]
        .rolling(5)
        .min()
        .shift(1)
    )

    df["MACD_HIGHER_LOW"] = (
        df["MACD"]
        >
        df["MACD"]
        .rolling(5)
        .min()
        .shift(1)
    )

    df["BULLISH_DIVERGENCE"] = (
        df["PRICE_LOWER_LOW"]
        &
        df["MACD_HIGHER_LOW"]
    )

    df["PRICE_HIGHER_HIGH"] = (
        df["High"]
        >
        df["High"]
        .rolling(5)
        .max()
        .shift(1)
    )

    df["MACD_LOWER_HIGH"] = (
        df["MACD"]
        <
        df["MACD"]
        .rolling(5)
        .max()
        .shift(1)
    )

    df["BEARISH_DIVERGENCE"] = (
        df["PRICE_HIGHER_HIGH"]
        &
        df["MACD_LOWER_HIGH"]
    )

    # --------------------------------------------------------
    # CPR
    # --------------------------------------------------------

    required_cpr = [
        "CPR_TC",
        "CPR_BC",
        "CPR_AVG_10",
        "CPR_WIDTH"
    ]

    has_cpr = all(
        column in df.columns
        for column in required_cpr
    )

    if has_cpr:

        df["NARROW_CPR"] = (
            df["CPR_WIDTH"]
            <
            df["CPR_AVG_10"]
        )

    else:

        df["NARROW_CPR"] = False

    # --------------------------------------------------------
    # CONTEXT
    # --------------------------------------------------------

    bullish_context = (
        df["PRICE_BREAKOUT"]
        |
        df["PV_BREAKOUT"]
        |
        df["PV_STRONG_BREAKOUT"]
        |
        df["PRICE_SW_HIGH_BREAKOUT"]
        |
        (
            (df["Close"] > df["PREV_HIGH"])
            &
            (df["Close"] > df["Open"])
        )
    )

    bearish_context = (
        df["PRICE_BREAKDOWN"]
        |
        df["PV_BREAKDOWN"]
        |
        df["PV_STRONG_BREAKDOWN"]
        |
        df["PRICE_SW_LOW_BREAKDOWN"]
        |
        (
            (df["Close"] < df["PREV_LOW"])
            &
            (df["Close"] < df["Open"])
        )
    )

    # --------------------------------------------------------
    # CPR BUY / SELL
    # --------------------------------------------------------

    cpr_buy = (
        has_cpr
        &
        df["MACD_BULL_CROSS"]
        &
        (
            df["Close"]
            >
            df["CPR_TC"]
        )
        &
        bullish_context
    )

    cpr_sell = (
        has_cpr
        &
        df["MACD_BEAR_CROSS"]
        &
        (
            df["Close"]
            <
            df["CPR_BC"]
        )
        &
        bearish_context
    )

    bullish_divergence_confirmed = (
        df["BULLISH_DIVERGENCE"]
        &
        (df["Close"] > df["Open"])
        &
        (
            df["Close"]
            >
            df["CPR_TC"]
        )
        &
        bullish_context
    )

    bearish_divergence_confirmed = (
        df["BEARISH_DIVERGENCE"]
        &
        (df["Close"] < df["Open"])
        &
        (
            df["Close"]
            <
            df["CPR_BC"]
        )
        &
        bearish_context
    )

    cpr_buy_confirmed = (
        cpr_buy
        &
        ~bearish_context
    )

    cpr_sell_confirmed = (
        cpr_sell
        &
        ~bullish_context
    )

    buy_case = (
        cpr_buy_confirmed
        |
        bullish_divergence_confirmed
    ) & ~bearish_context

    sell_case = (
        cpr_sell_confirmed
        |
        bearish_divergence_confirmed
    ) & ~bullish_context

    df["CPR_SIGNAL"] = np.select(
        [
            cpr_buy_confirmed,
            cpr_sell_confirmed
        ],
        [
            "CPR_BUY",
            "CPR_SELL"
        ],
        default="NO_CPR_TRADE"
    )

    # --------------------------------------------------------
    # PREDICTED LOW / HIGH
    # --------------------------------------------------------

    df["PREDICTED_LOW"] = np.nan
    df["PREDICTED_HIGH"] = np.nan

    buy_low_base = (
        df["CPR_TC"]
        .where(
            df["CPR_TC"].notna(),
            df["Close"]
        )
    )

    buy_low_raw = (
        buy_low_base
        -
        (
            df["ATR_14"]
            *
            0.40
        )
    )

    buy_high_raw = (
        df["Close"]
        +
        (
            df["ATR_14"]
            *
            1.20
        )
    )

    df.loc[
        buy_case,
        "PREDICTED_LOW"
    ] = np.minimum(
        buy_low_raw[buy_case],
        buy_high_raw[buy_case]
    )

    df.loc[
        buy_case,
        "PREDICTED_HIGH"
    ] = np.maximum(
        buy_low_raw[buy_case],
        buy_high_raw[buy_case]
    )

    sell_high_base = (
        df["CPR_BC"]
        .where(
            df["CPR_BC"].notna(),
            df["Close"]
        )
    )

    sell_high_raw = np.maximum(
        sell_high_base
        +
        (
            df["ATR_14"]
            *
            0.40
        ),
        df["Close"]
    )

    sell_low_raw = (
        df["Close"]
        -
        (
            df["ATR_14"]
            *
            1.20
        )
    )

    df.loc[
        sell_case,
        "PREDICTED_LOW"
    ] = np.minimum(
        sell_low_raw[sell_case],
        sell_high_raw[sell_case]
    )

    df.loc[
        sell_case,
        "PREDICTED_HIGH"
    ] = np.maximum(
        sell_low_raw[sell_case],
        sell_high_raw[sell_case]
    )

    df["MACD_CPR_SIGNAL"] = np.select(
        [
            buy_case,
            sell_case
        ],
        [
            "BUY_LOW_TO_HIGH",
            "SELL_HIGH_TO_LOW"
        ],
        default="NO_TRADE"
    )

    return df


# ============================================================
# BREAKOUT LABELS
# ============================================================

def add_breakout_labels(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    df["BREAKOUT_TYPE"] = ""

    rules = [

        (
            "PV_STRONG_BREAKOUT",
            "1.PRICE + STRONG VOLUME BREAKOUT"
        ),

        (
            "PV_STRONG_BREAKDOWN",
            "1.PRICE + STRONG VOLUME BREAKDOWN"
        ),

        (
            "DAY_STRONG_VOLUME_BREAKOUT",
            "1.DAY HIGH + STRONG VOLUME BREAKOUT"
        ),

        (
            "DAY_STRONG_VOLUME_BREAKDOWN",
            "1.DAY LOW + STRONG VOLUME BREAKDOWN"
        ),

        (
            "PV_BREAKOUT",
            "2.PRICE + VOLUME BREAKOUT"
        ),

        (
            "PV_BREAKDOWN",
            "2.PRICE + VOLUME BREAKDOWN"
        ),

        (
            "DAY_VOLUME_BREAKOUT",
            "2.DAY HIGH + VOLUME BREAKOUT"
        ),

        (
            "DAY_VOLUME_BREAKDOWN",
            "2.DAY LOW + VOLUME BREAKDOWN"
        ),

        (
            "FIB_STRONG_BREAKOUT",
            "0.FIB STRONG BREAKOUT"
        ),

        (
            "FIB_STRONG_BREAKDOWN",
            "0.FIB STRONG BREAKDOWN"
        ),

        (
            "FIB_EXT_BREAKOUT",
            "1.FIB 127.2 BREAKOUT"
        ),

        (
            "FIB_EXT_BREAKDOWN",
            "1.FIB 127.2 BREAKDOWN"
        ),

        (
            "FIB_SWING_BREAKOUT",
            "2.FIB SWING HIGH BREAKOUT"
        ),

        (
            "FIB_SWING_BREAKDOWN",
            "2.FIB SWING LOW BREAKDOWN"
        ),

        (
            "PRICE_SW_HIGH_BREAKOUT",
            "3.SWING HIGH BREAKOUT"
        ),

        (
            "PRICE_SW_LOW_BREAKDOWN",
            "3.SWING LOW BREAKDOWN"
        ),

        (
            "DAY_HIGH_BREAKOUT",
            "1.DAY HIGH BREAKOUT"
        ),

        (
            "DAY_LOW_BREAKDOWN",
            "1.DAY LOW BREAKDOWN"
        ),

        (
            "PRICE_BREAKOUT",
            "3.PRICE BREAKOUT"
        ),

        (
            "PRICE_BREAKDOWN",
            "3.PRICE BREAKDOWN"
        ),

        (
            "NEAR_DAY_HIGH",
            "4.NEAR DAY HIGH"
        ),

        (
            "NEAR_DAY_LOW",
            "4.NEAR DAY LOW"
        ),
    ]

    for column, label in rules:

        df.loc[
            (
                df["BREAKOUT_TYPE"]
                ==
                ""
            )
            &
            df[column],
            "BREAKOUT_TYPE"
        ] = label

    df["PV_BREAKOUT_SIGNAL"] = np.select(
        [
            df["PV_BREAKOUT"],
            df["PV_BREAKDOWN"]
        ],
        [
            "PV_BREAKOUT",
            "PV_BREAKDOWN"
        ],
        default=""
    )

    return df


# ============================================================
# SMART MONEY
# ============================================================

def add_smart_money(
    df: pd.DataFrame,
    ema_fast: int,
    ema_slow: int
) -> pd.DataFrame:

    df = df.copy()

    df["CANDLE_RANGE"] = (
        df["High"]
        -
        df["Low"]
    ).replace(
        0,
        np.nan
    )

    df["UPPER_WICK"] = (
        df["High"]
        -
        df[
            ["Open", "Close"]
        ].max(axis=1)
    )

    df["LOWER_WICK"] = (
        df[
            ["Open", "Close"]
        ].min(axis=1)
        -
        df["Low"]
    )

    df["PRICE_CHANGE"] = (
        df["Close"].diff()
    )

    df["BUY_VOLUME"] = np.where(
        df["Close"] > df["Open"],
        df["Volume"],
        0
    )

    df["SELL_VOLUME"] = np.where(
        df["Close"] < df["Open"],
        df["Volume"],
        0
    )

    df["VOLUME_DELTA"] = (
        df["BUY_VOLUME"]
        -
        df["SELL_VOLUME"]
    )

    df["CUM_DELTA"] = (
        df["VOLUME_DELTA"]
        .cumsum()
    )

    df["SMART_SIGNAL"] = np.select(
        [
            (
                (df["PRICE_CHANGE"] < 0)
                &
                (df["VOLUME_DELTA"] > 0)
                &
                (
                    df["LOWER_WICK"]
                    >
                    df["CANDLE_RANGE"]
                    *
                    0.4
                )
                &
                df["VOL_STRONG"]
            ),

            (
                (df["PRICE_CHANGE"] > 0)
                &
                (df["VOLUME_DELTA"] < 0)
                &
                (
                    df["UPPER_WICK"]
                    >
                    df["CANDLE_RANGE"]
                    *
                    0.4
                )
                &
                df["VOL_STRONG"]
            ),
        ],
        [
            "Hidden Accumulation",
            "Hidden Distribution"
        ],
        default=""
    )

    df["ORDER_BLOCK"] = np.select(
        [
            (
                (
                    df["Close"].shift(1)
                    <
                    df["Open"].shift(1)
                )
                &
                (
                    df["Close"]
                    >
                    df["High"].shift(1)
                )
                &
                df["VOL_STRONG"]
            ),

            (
                (
                    df["Close"].shift(1)
                    >
                    df["Open"].shift(1)
                )
                &
                (
                    df["Close"]
                    <
                    df["Low"].shift(1)
                )
                &
                df["VOL_STRONG"]
            ),
        ],
        [
            "BULLISH_OB",
            "BEARISH_OB"
        ],
        default=""
    )

    df["BUY_SCORE"] = 0
    df["SELL_SCORE"] = 0

    df.loc[
        df[f"EMA_{ema_fast}"]
        >
        df[f"EMA_{ema_slow}"],
        "BUY_SCORE"
    ] += 2

    df.loc[
        df[f"EMA_{ema_fast}"]
        <
        df[f"EMA_{ema_slow}"],
        "SELL_SCORE"
    ] += 2

    df.loc[
        (
            (df["Close"] > df["Open"])
            &
            df["VOL_STRONG"]
        ),
        "BUY_SCORE"
    ] += 1

    df.loc[
        (
            (df["Close"] < df["Open"])
            &
            df["VOL_STRONG"]
        ),
        "SELL_SCORE"
    ] += 1

    df.loc[
        df["PRICE_BREAKOUT"],
        "BUY_SCORE"
    ] += 2

    df.loc[
        df["PRICE_BREAKDOWN"],
        "SELL_SCORE"
    ] += 2

    df.loc[
        df["SMART_SIGNAL"]
        ==
        "Hidden Accumulation",
        "BUY_SCORE"
    ] += 3

    df.loc[
        df["SMART_SIGNAL"]
        ==
        "Hidden Distribution",
        "SELL_SCORE"
    ] += 3

    df.loc[
        df["ORDER_BLOCK"]
        ==
        "BULLISH_OB",
        "BUY_SCORE"
    ] += 2

    df.loc[
        df["ORDER_BLOCK"]
        ==
        "BEARISH_OB",
        "SELL_SCORE"
    ] += 2

    total = (
        df["BUY_SCORE"]
        +
        df["SELL_SCORE"]
    ).replace(
        0,
        np.nan
    )

    df["BUY_PROB"] = (
        df["BUY_SCORE"]
        /
        total
        *
        100
    ).fillna(50)

    df["SELL_PROB"] = (
        df["SELL_SCORE"]
        /
        total
        *
        100
    ).fillna(50)

    df["AI_SIGNAL"] = np.select(
        [
            df["BUY_PROB"] > 60,
            df["SELL_PROB"] > 60
        ],
        [
            "AI_STRONG_BUY",
            "AI_STRONG_SELL"
        ],
        default="AI_NEUTRAL"
    )

    return df


# ============================================================
# ADX + OPTIONS
# ============================================================

def add_adx_and_options_signal(
    df: pd.DataFrame,
    ema_fast: int,
    ema_slow: int
) -> pd.DataFrame:

    df = df.copy()

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    df["+DM"] = np.where(
        (
            high
            -
            high.shift(1)
        )
        >
        (
            low.shift(1)
            -
            low
        ),
        np.maximum(
            high
            -
            high.shift(1),
            0
        ),
        0
    )

    df["-DM"] = np.where(
        (
            low.shift(1)
            -
            low
        )
        >
        (
            high.shift(1)
            -
            high
        ),
        np.maximum(
            low.shift(1)
            -
            low,
            0
        ),
        0
    )

    df["TR"] = np.maximum(
        high - low,

        np.maximum(
            (
                high
                -
                close.shift(1)
            ).abs(),

            (
                low
                -
                close.shift(1)
            ).abs()
        )
    )

    df["ATR_ADX"] = (
        df["TR"]
        .rolling(14)
        .mean()
    )

    df["+DI"] = (
        100
        *
        (
            pd.Series(
                df["+DM"],
                index=df.index
            )
            .rolling(14)
            .mean()
            /
            df["ATR_ADX"]
        )
    )

    df["-DI"] = (
        100
        *
        (
            pd.Series(
                df["-DM"],
                index=df.index
            )
            .rolling(14)
            .mean()
            /
            df["ATR_ADX"]
        )
    )

    df["DX"] = (
        100
        *
        (
            df["+DI"]
            -
            df["-DI"]
        ).abs()
        /
        (
            df["+DI"]
            +
            df["-DI"]
        ).replace(
            0,
            np.nan
        )
    )

    df["ADX"] = (
        df["DX"]
        .rolling(14)
        .mean()
    )

    df["ADX_TREND"] = np.select(
        [
            (
                (df["+DI"] > df["-DI"])
                &
                (df["ADX"] > 20)
            ),

            (
                (df["-DI"] > df["+DI"])
                &
                (df["ADX"] > 20)
            ),
        ],
        [
            "BULL",
            "BEAR"
        ],
        default="NEUTRAL"
    )

    df["RANGE_AVG_20"] = (
        df["RANGE"]
        .rolling(20)
        .mean()
    )

    df["VOL_EXPAND"] = (
        df["RANGE"]
        >
        1.3 * df["RANGE_AVG_20"]
    )

    df["VOL_EXPAND_UP"] = (
        df["VOL_EXPAND"]
        &
        (df["Close"] > df["Open"])
    )

    df["VOL_EXPAND_DOWN"] = (
        df["VOL_EXPAND"]
        &
        (df["Close"] < df["Open"])
    )

    df["Trend_"] = np.select(
        [
            (
                (df["Close"] > df["PREV_HIGH"])
                &
                df["PRICE_UP"]
                &
                (
                    df[f"EMA_{ema_fast}"]
                    >
                    df[f"EMA_{ema_slow}"]
                )
                &
                (
                    df["Close"]
                    >
                    df[f"EMA_{ema_fast}"]
                )
            ),

            (
                (df["Close"] < df["PREV_LOW"])
                &
                df["PRICE_DOWN"]
                &
                (
                    df[f"EMA_{ema_fast}"]
                    <
                    df[f"EMA_{ema_slow}"]
                )
                &
                (
                    df["Close"]
                    <
                    df[f"EMA_{ema_fast}"]
                )
            ),
        ],
        [
            "BULLISH",
            "BEARISH"
        ],
        default=""
    )

    df["OPTIONS_SIGNAL"] = np.select(
        [
            (
                (df["Trend_"] == "BULLISH")
                &
                df["VOL_EXPAND_UP"]
            ),

            (
                (df["Trend_"] == "BEARISH")
                &
                df["VOL_EXPAND_DOWN"]
            ),
        ],
        [
            "BUY_CALL",
            "BUY_PUT"
        ],
        default="NO_TRADE"
    )

    df["HH_LL_SIGNAL"] = np.select(
        [
            df["Close"] > df["PREV_HIGH"],
            df["Close"] < df["PREV_LOW"]
        ],
        [
            "HH_BREAKOUT",
            "LL_BREAKDOWN"
        ],
        default=""
    )

    df["HH_LL_SIGNAL"] = (
        df["HH_LL_SIGNAL"]
        +
        "->"
        +
        df["Trend_"]
        +
        "->"
        +
        df["OPTIONS_SIGNAL"]
    )

    return df


# ============================================================
# BUY STRENGTH
# ============================================================

def add_buy_strength_signals(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    df["avg_body20"] = (
        df["BODY"]
        .rolling(20)
        .mean()
    )

    df["avg_vol50"] = (
        df["Volume"]
        .rolling(50)
        .mean()
    )

    df["prev20_high"] = (
        df["High"]
        .rolling(20)
        .max()
        .shift(1)
    )

    df["prev50_high"] = (
        df["High"]
        .rolling(50)
        .max()
        .shift(1)
    )

    df["prev_252_high"] = (
        df["High"]
        .rolling(252)
        .max()
        .shift(1)
    )

    bullish = (
        df["Close"]
        >
        df["Open"]
    )

    close_near_high = (
        df["Close"]
        >=
        df["High"]
        -
        (
            0.25
            *
            df["RANGE"]
        )
    )

    uptrend = (
        (df["Close"] > df["EMA_20"])
        &
        (
            df["EMA_20"]
            >
            df["EMA_50"]
        )
    )

    long_term_uptrend = (
        (df["Close"] > df["EMA_200"])
        &
        (
            df["EMA_20"]
            >
            df["EMA_50"]
        )
    )

    breakout20 = (
        df["Close"]
        >
        df["prev20_high"]
    )

    breakout50 = (
        df["Close"]
        >
        df["prev50_high"]
    )

    vol_above_avg = (
        df["Volume"]
        >
        df["VOL_AVG_20"]
    )

    vol_spike = (
        df["Volume"]
        >
        1.5 * df["VOL_AVG_20"]
    )

    vol_big_spike = (
        df["Volume"]
        >
        2.0 * df["VOL_AVG_20"]
    )

    accumulation_day = (
        bullish
        &
        close_near_high
        &
        (
            df["Volume"]
            >
            1.3 * df["VOL_AVG_20"]
        )
    )

    institutional_accumulation = (
        accumulation_day
        .rolling(10)
        .sum()
        >=
        3
    )

    defended_price_zone = (
        (
            (
                df["Low"]
                <=
                df["EMA_20"] * 1.01
            )
            &
            (
                df["Close"]
                >
                df["EMA_20"]
            )
            &
            bullish
        )
        .rolling(15)
        .sum()
        >=
        2
    )

    near_52w_high = (
        df["Close"]
        >=
        0.90 * df["prev_252_high"]
    )

    breakout_52w = (
        df["Close"]
        >
        df["prev_252_high"]
    )

    df["New_Buy_Score"] = 0

    score_rules = [

        (
            df["Close"]
            >
            df["EMA_20"],
            1
        ),

        (
            df["EMA_20"]
            >
            df["EMA_50"],
            1
        ),

        (
            df["Close"]
            >
            df["EMA_200"],
            1
        ),

        (
            breakout20,
            2
        ),

        (
            breakout50,
            2
        ),

        (
            vol_above_avg,
            1
        ),

        (
            vol_spike,
            2
        ),

        (
            vol_big_spike,
            3
        ),

        (
            bullish
            &
            (
                df["BODY"]
                >
                1.2
                *
                df["avg_body20"]
            )
            &
            close_near_high,
            2
        ),

        (
            institutional_accumulation,
            2
        ),

        (
            defended_price_zone,
            2
        ),

        (
            near_52w_high,
            1
        ),

        (
            breakout_52w,
            3
        ),
    ]

    for mask, points in score_rules:

        df.loc[
            mask,
            "New_Buy_Score"
        ] += points

    df["New_Signal"] = np.select(
        [
            (
                (df["New_Buy_Score"] >= 12)
                &
                long_term_uptrend
                &
                institutional_accumulation
                &
                (
                    breakout50
                    |
                    breakout_52w
                )
            ),

            (
                (df["New_Buy_Score"] >= 8)
                &
                uptrend
                &
                breakout20
                &
                vol_spike
            ),

            (
                (df["New_Buy_Score"] >= 5)
                &
                uptrend
                &
                vol_above_avg
            ),
        ],
        [
            "MULTIBAGGER_WATCH",
            "STRONG_BUY",
            "BUY"
        ],
        default=""
    )

    return df


# ============================================================
# TRADE EXITS
# ============================================================

# DAILY LEVELS + CPR
# ============================================================

def add_daily_levels(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.copy()

    daily = (
        df.groupby("TradeDate")
        .agg(
            DAY_HIGH=("High", "max"),
            DAY_LOW=("Low", "min"),
            DAY_CLOSE=("Close", "last")
        )
    )

    daily["YDAY_HIGH"] = (
        daily["DAY_HIGH"]
        .shift(1)
    )

    daily["YDAY_LOW"] = (
        daily["DAY_LOW"]
        .shift(1)
    )

    daily["LAST_5D_HIGH"] = (
        daily["DAY_HIGH"]
        .shift(1)
        .rolling(5)
        .max()
    )

    daily["LAST_5D_LOW"] = (
        daily["DAY_LOW"]
        .shift(1)
        .rolling(5)
        .min()
    )

    pivot = (
        daily["DAY_HIGH"]
        +
        daily["DAY_LOW"]
        +
        daily["DAY_CLOSE"]
    ) / 3

    raw_bc = (
        daily["DAY_HIGH"]
        +
        daily["DAY_LOW"]
    ) / 2

    raw_tc = (
        pivot
        +
        (
            pivot
            -
            raw_bc
        )
    )

    bc = pd.concat(
        [
            raw_bc,
            raw_tc
        ],
        axis=1
    ).min(axis=1)

    tc = pd.concat(
        [
            raw_bc,
            raw_tc
        ],
        axis=1
    ).max(axis=1)

    daily["CPR_PIVOT"] = (
        pivot.shift(1)
    )

    daily["CPR_BC"] = (
        bc.shift(1)
    )

    daily["CPR_TC"] = (
        tc.shift(1)
    )

    daily["CPR_WIDTH"] = (
        (tc - bc)
        .abs()
        .shift(1)
    )

    daily["CPR_AVG_10"] = (
        (tc - bc)
        .abs()
        .shift(1)
        .rolling(10)
        .mean()
    )

    columns = [

        "YDAY_HIGH",
        "YDAY_LOW",

        "LAST_5D_HIGH",
        "LAST_5D_LOW",

        "CPR_PIVOT",
        "CPR_BC",
        "CPR_TC",
        "CPR_WIDTH",
        "CPR_AVG_10",
    ]

    for column in columns:

        df[column] = (
            df["TradeDate"]
            .map(
                daily[column]
            )
        )

    return df


# ============================================================
# CLEAN SUPPORT / RESISTANCE
# ============================================================

def detect_clean_levels(
    df: pd.DataFrame,
    lookback: int = 200,
    min_touches: int = 3,
    tolerance: float = 0.003
) -> list[tuple[float, int]]:

    recent = df.tail(
        lookback
    )

    levels = []

    for level in (
        pd.concat(
            [
                recent["High"],
                recent["Low"]
            ]
        )
        .dropna()
    ):

        touches = (
            recent["High"].between(
                level * (1 - tolerance),
                level * (1 + tolerance)
            )
            |
            recent["Low"].between(
                level * (1 - tolerance),
                level * (1 + tolerance)
            )
        ).sum()

        if touches >= min_touches:

            levels.append(
                (
                    float(level),
                    int(touches)
                )
            )

    cleaned = []

    for level, strength in sorted(
        levels,
        key=lambda item: -item[1]
    ):

        if not any(
            abs(
                level
                -
                existing[0]
            )
            <
            level * 0.005
            for existing in cleaned
        ):

            cleaned.append(
                (
                    level,
                    strength
                )
            )

    return cleaned[:5]


# ============================================================
# CHART
# ============================================================

def build_chart(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    ema_fast: int,
    ema_slow: int
) -> go.Figure:

    chart_df = df.tail(
        150
    ).copy()

    fig = go.Figure()

    # --------------------------------------------------------
    # CANDLESTICK
    # --------------------------------------------------------

    fig.add_trace(
        go.Candlestick(

            x=chart_df[
                "DateTime"
            ],

            open=chart_df[
                "Open"
            ],

            high=chart_df[
                "High"
            ],

            low=chart_df[
                "Low"
            ],

            close=chart_df[
                "Close"
            ],

            name="Price",

            increasing=dict(
                line=dict(
                    width=1,
                    color="#00b050"
                ),
                fillcolor="#00b050"
            ),

            decreasing=dict(
                line=dict(
                    width=1,
                    color="#ff4d4d"
                ),
                fillcolor="#ff4d4d"
            )
        )
    )

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    for ema in [
        ema_fast,
        ema_slow
    ]:

        fig.add_trace(
            go.Scatter(

                x=chart_df[
                    "DateTime"
                ],

                y=chart_df[
                    f"EMA_{ema}"
                ],

                mode="lines",

                name=f"EMA {ema}"
            )
        )

    # --------------------------------------------------------
    # CONFIRMED + POTENTIAL SWING MARKERS
    # --------------------------------------------------------

    confirmed_highs = chart_df[
        chart_df["SWING_HIGH"]
    ]

    confirmed_lows = chart_df[
        chart_df["SWING_LOW"]
    ]

    potential_highs = chart_df[
        chart_df["POTENTIAL_SWING_HIGH"].notna()
    ]

    potential_lows = chart_df[
        chart_df["POTENTIAL_SWING_LOW"].notna()
    ]

    if not confirmed_highs.empty:

        fig.add_trace(
            go.Scatter(

                x=confirmed_highs[
                    "DateTime"
                ],

                y=confirmed_highs[
                    "High"
                ],

                mode="markers",

                marker=dict(
                    symbol="diamond",
                    size=10,
                    color="green"
                ),

                name="Confirmed Swing High"
            )
        )

    if not confirmed_lows.empty:

        fig.add_trace(
            go.Scatter(

                x=confirmed_lows[
                    "DateTime"
                ],

                y=confirmed_lows[
                    "Low"
                ],

                mode="markers",

                marker=dict(
                    symbol="diamond",
                    size=10,
                    color="red"
                ),

                name="Confirmed Swing Low"
            )
        )

    if not potential_highs.empty:

        fig.add_trace(
            go.Scatter(

                x=potential_highs[
                    "DateTime"
                ],

                y=potential_highs[
                    "POTENTIAL_SWING_HIGH"
                ],

                mode="markers",

                marker=dict(
                    symbol="triangle-down",
                    size=9,
                    color="orange"
                ),

                name="Potential Swing High"
            )
        )

    if not potential_lows.empty:

        fig.add_trace(
            go.Scatter(

                x=potential_lows[
                    "DateTime"
                ],

                y=potential_lows[
                    "POTENTIAL_SWING_LOW"
                ],

                mode="markers",

                marker=dict(
                    symbol="triangle-up",
                    size=9,
                    color="blue"
                ),

                name="Potential Swing Low"
            )
        )

    # --------------------------------------------------------
    # FIBONACCI LEVELS
    # --------------------------------------------------------
    latest_chart = (
        chart_df.iloc[-1]
        if not chart_df.empty
        else None
    )

    if (
        latest_chart is not None
        and pd.notna(latest_chart.get("FIB_SWING_LOW"))
        and pd.notna(latest_chart.get("FIB_SWING_HIGH"))
    ):

        for label, column in [
            ("FIB 38.2%", "FIB_382"),
            ("FIB 50%", "FIB_500"),
            ("FIB 61.8%", "FIB_618"),
            ("FIB 78.6%", "FIB_786"),
            ("FIB 127.2%", "FIB_1272"),
            ("FIB 161.8%", "FIB_1618"),
        ]:

            if column not in chart_df.columns:
                continue

            level = chart_df[column].iloc[-1]

            if pd.notna(level):
                fig.add_hline(
                    y=float(level),
                    line_dash=(
                        "dot"
                        if "FIB 1" not in label
                        else "dash"
                    ),
                    annotation_text=label,
                    annotation_position="top left"
                )

    # --------------------------------------------------------
    # FIBONACCI BREAKOUT / BREAKDOWN MARKERS
    # --------------------------------------------------------
    if "FIB_STRONG_BREAKOUT" in chart_df.columns:
        fib_buys = chart_df[
            chart_df["FIB_STRONG_BREAKOUT"]
        ]

        if not fib_buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=fib_buys["DateTime"],
                    y=fib_buys["High"],
                    mode="markers",
                    marker=dict(
                        symbol="star",
                        size=12,
                        color="green"
                    ),
                    name="FIB Strong Breakout"
                )
            )

    if "FIB_STRONG_BREAKDOWN" in chart_df.columns:
        fib_sells = chart_df[
            chart_df["FIB_STRONG_BREAKDOWN"]
        ]

        if not fib_sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=fib_sells["DateTime"],
                    y=fib_sells["Low"],
                    mode="markers",
                    marker=dict(
                        symbol="star",
                        size=12,
                        color="red"
                    ),
                    name="FIB Strong Breakdown"
                )
            )

    # --------------------------------------------------------
    # SIGNAL MARKERS
    # --------------------------------------------------------

    marker_specs = [

        (
            "PV_BREAKOUT_SIGNAL",
            "PV_BREAKOUT",
            "High",
            "triangle-up",
            "lime",
            "PV Breakout"
        ),

        (
            "PV_BREAKOUT_SIGNAL",
            "PV_BREAKDOWN",
            "Low",
            "triangle-down",
            "red",
            "PV Breakdown"
        ),

        (
            "SIGNAL",
            "BUY",
            "Low",
            "arrow-up",
            "green",
            "HA Buy"
        ),

        (
            "SIGNAL",
            "SELL",
            "High",
            "arrow-down",
            "red",
            "HA Sell"
        ),
    ]

    for (
        column,
        value,
        price_col,
        symbol_name,
        color,
        name
    ) in marker_specs:

        marker_df = chart_df[
            chart_df[column] == value
        ]

        fig.add_trace(
            go.Scatter(

                x=marker_df[
                    "DateTime"
                ],

                y=marker_df[
                    price_col
                ],

                mode="markers",

                marker=dict(
                    symbol=symbol_name,
                    size=13,
                    color=color
                ),

                name=name
            )
        )

    # --------------------------------------------------------
    # SUPPORT / RESISTANCE
    # --------------------------------------------------------

    for level, strength in (
        detect_clean_levels(
            chart_df
        )
    ):

        fig.add_shape(

            type="line",

            x0=chart_df[
                "DateTime"
            ].iloc[0],

            x1=chart_df[
                "DateTime"
            ].iloc[-1],

            y0=level,

            y1=level,

            line=dict(

                color=(
                    "blue"
                    if
                    level
                    <
                    chart_df[
                        "Close"
                    ].iloc[-1]
                    else
                    "red"
                ),

                width=2
            )
        )

        fig.add_annotation(

            x=chart_df[
                "DateTime"
            ].iloc[-1],

            y=level,

            text=(
                f"{round(level, 2)}"
                f" | S={strength}"
            ),

            showarrow=False,

            xanchor="left"
        )

    # --------------------------------------------------------
    # LAYOUT
    # --------------------------------------------------------

    fig.update_layout(

        title=(
            f"{symbol} | "
            f"{interval} | "
            f"Candlestick + EMA + Swing Prediction"
        ),

        height=550,

        xaxis_rangeslider_visible=False,

        yaxis=dict(
            title="Price"
        ),

        legend=dict(
            orientation="h",
            y=1.05
        )
    )

    # --------------------------------------------------------
    # TIME RANGE
    # --------------------------------------------------------

    if interval in INTRADAY_INTERVALS:

        fig.update_xaxes(

            rangebreaks=[

                dict(
                    bounds=[
                        "sat",
                        "mon"
                    ]
                ),

                dict(
                    bounds=[
                        15.5,
                        9.25
                    ],
                    pattern="hour"
                ),
            ]
        )

    else:

        fig.update_xaxes(

            rangebreaks=[

                dict(
                    bounds=[
                        "sat",
                        "mon"
                    ]
                )
            ]
        )

    return fig


# ============================================================
# TABLE COLORS
# ============================================================

def color_breakout(
    value: object
) -> str:

    if isinstance(
        value,
        str
    ):

        if (
            "BREAKOUT" in value
            and
            "DOWN" not in value
        ):

            return (
                "color: green; "
                "font-weight: bold;"
            )

        if "BREAKDOWN" in value:

            return (
                "color: red; "
                "font-weight: bold;"
            )

    return ""


def color_macd(
    value: object
) -> str:

    if isinstance(
        value,
        str
    ):

        if (
            "BUY" in value
            and
            "DOWN" not in value
        ):

            return (
                "color: green; "
                "font-weight: bold;"
            )

        if "SELL" in value:

            return (
                "color: red; "
                "font-weight: bold;"
            )

    return ""


def color_potential_swing(
    value: object
) -> str:

    if not isinstance(
        value,
        str
    ):
        return ""

    if (
        "POTENTIAL_HIGH" in value
        or
        "STRONG_POTENTIAL_HIGH" in value
    ):

        return (
            "color: #D35400; "
            "font-weight: bold;"
        )

    if (
        "POTENTIAL_LOW" in value
        or
        "STRONG_POTENTIAL_LOW" in value
    ):

        return (
            "color: #2471A3; "
            "font-weight: bold;"
        )

    return ""


def color_swing_score(
    value: object
) -> str:

    try:

        if pd.isna(value):
            return ""

        value = float(value)

        if value >= 75:

            return (
                "font-weight: bold; "
                "color: green;"
            )

        if value >= 65:

            return (
                "font-weight: bold; "
                "color: #D35400;"
            )

    except Exception:
        pass

    return ""


def color_fibonacci(value) -> str:
    """Color Fibonacci breakout/breakdown/pullback labels."""
    text = str(value)

    if "BREAKOUT" in text or "BULLISH_PULLBACK" in text:
        return (
            "background-color:#C6EFCE; "
            "color:#006100; font-weight:bold;"
        )

    if "BREAKDOWN" in text or "BEARISH_PULLBACK" in text:
        return (
            "background-color:#FFC7CE; "
            "color:#9C0006; font-weight:bold;"
        )

    return ""


def highlight_signal(
    row: pd.Series
) -> list[str]:

    signal = row.get(
        "OPTIONS_SIGNAL",
        ""
    )

    if signal == "BUY_CALL":

        return [
            "background-color:#90EE90"
        ] * len(row)

    if signal == "BUY_PUT":

        return [
            "background-color:#FFB3B3"
        ] * len(row)

    return [
        ""
    ] * len(row)


# ============================================================
# SWING PRICE CELL HIGHLIGHTING
# ============================================================

def highlight_swing_price_cells(
    row: pd.Series,
    source_df: pd.DataFrame
) -> list[str]:

    styles = [
        ""
    ] * len(row)

    columns = list(
        row.index
    )

    if row.name not in source_df.index:

        return styles

    source_row = source_df.loc[
        row.name
    ]

    # --------------------------------------------------------
    # CONFIRMED SWING HIGH
    # --------------------------------------------------------

    normal_swing_high = bool(
        source_row.get(
            "SWING_HIGH",
            False
        )
    )

    ha_swing_high = bool(
        source_row.get(
            "HA_SWING_HIGH",
            False
        )
    )

    if (
        normal_swing_high
        or
        ha_swing_high
    ):

        if "High" in columns:

            high_idx = columns.index(
                "High"
            )

            styles[high_idx] = (
                "background-color: #90EE90; "
                "color: black; "
                "font-weight: bold;"
            )

    # --------------------------------------------------------
    # CONFIRMED SWING LOW
    # --------------------------------------------------------

    normal_swing_low = bool(
        source_row.get(
            "SWING_LOW",
            False
        )
    )

    ha_swing_low = bool(
        source_row.get(
            "HA_SWING_LOW",
            False
        )
    )

    if (
        normal_swing_low
        or
        ha_swing_low
    ):

        if "Low" in columns:

            low_idx = columns.index(
                "Low"
            )

            styles[low_idx] = (
                "background-color: #FFB3B3; "
                "color: black; "
                "font-weight: bold;"
            )

    return styles


# ============================================================
# POTENTIAL SWING PRICE CELL HIGHLIGHTING
# ============================================================

def highlight_potential_swing_cells(
    row: pd.Series
) -> list[str]:

    styles = [
        ""
    ] * len(row)

    columns = list(
        row.index
    )

    signal = row.get(
        "POTENTIAL_SWING_SIGNAL",
        ""
    )

    high_score = row.get(
        "SWING_HIGH_SCORE",
        0
    )

    low_score = row.get(
        "SWING_LOW_SCORE",
        0
    )

    # --------------------------------------------------------
    # Potential high
    # --------------------------------------------------------

    if (
        "POTENTIAL_HIGH"
        in str(signal)
        or
        "STRONG_POTENTIAL_HIGH"
        in str(signal)
    ):

        if "POTENTIAL_SWING_HIGH" in columns:

            idx = columns.index(
                "POTENTIAL_SWING_HIGH"
            )

            if (
                pd.notna(high_score)
                and
                high_score >= 65
            ):

                styles[idx] = (
                    "background-color:#FFD580; "
                    "color:black; "
                    "font-weight:bold;"
                )

            else:

                styles[idx] = (
                    "background-color:#FFF2CC; "
                    "color:black; "
                    "font-weight:bold;"
                )

    # --------------------------------------------------------
    # Potential low
    # --------------------------------------------------------

    if (
        "POTENTIAL_LOW"
        in str(signal)
        or
        "STRONG_POTENTIAL_LOW"
        in str(signal)
    ):

        if "POTENTIAL_SWING_LOW" in columns:

            idx = columns.index(
                "POTENTIAL_SWING_LOW"
            )

            if (
                pd.notna(low_score)
                and
                low_score >= 65
            ):

                styles[idx] = (
                    "background-color:#ADD8E6; "
                    "color:black; "
                    "font-weight:bold;"
                )

            else:

                styles[idx] = (
                    "background-color:#EAF4F8; "
                    "color:black; "
                    "font-weight:bold;"
                )

    return styles


# ============================================================
# MAIN STRATEGY
# ============================================================

# ============================================================
# SWING RANGE SETUPS (long/short entry, breakout, breakdown)
# ============================================================

def add_swing_setups(
    df: pd.DataFrame,
    entry_atr_mult: float = 0.50,    # Entry = Swing Low + 0.5 x ATR
    sl_atr_mult: float = 0.25,       # SL    = Swing Low - 0.25 x ATR
    target_atr_gap: float = 0.10,    # Target sits just inside the Swing High
    buffer_pct: float = 0.001,       # breakout buffer (0.1% of price)
    volume_mult: float = 1.20,       # volume confirmation
) -> pd.DataFrame:
    """
    Swing range trade setups (uses only confirmed, shifted swing levels).

    Requires: LAST_SWING_LOW, LAST_SWING_HIGH, Open, Close, Low, High, Volume.
    Optional: ATR_14, VOL_AVG_20 (computed here if missing).
    Call AFTER add_macd_cpr_signal() so ATR_14 exists.

    Setups
    ------
    SWING_LONG_ENTRY   : price dips into swing low zone and holds
                         Entry = SwingLow + 0.5*ATR, SL below SwingLow,
                         Target just below SwingHigh
    SWING_SHORT_ENTRY  : mirror at the swing high
                         Entry = SwingHigh - 0.5*ATR, SL above SwingHigh,
                         Target just above SwingLow
    SWING_BREAKOUT     : Close > SwingHigh + buffer, volume confirmed
    SWING_BREAKDOWN    : Close < SwingLow  - buffer, volume confirmed
    """
    df = df.copy()

    for col in ["SW_ENTRY", "SW_SL", "SW_TARGET", "SW_RR"]:
        df[col] = np.nan
    df["SW_SETUP"] = ""

    if df.empty:
        return df

    low = df["LAST_SWING_LOW"]
    high = df["LAST_SWING_HIGH"]
    valid = low.notna() & high.notna() & high.gt(low)
    rng = (high - low).where(valid)

    fallback_atr = (df["High"] - df["Low"]).rolling(14).mean()
    atr = (df["ATR_14"] if "ATR_14" in df.columns else fallback_atr)
    atr = atr.fillna(fallback_atr).fillna(0)

    vol_avg = (
        df["VOL_AVG_20"] if "VOL_AVG_20" in df.columns
        else df["Volume"].rolling(20).mean()
    )
    vol_ok = (df["Volume"] >= volume_mult * vol_avg).fillna(False)

    buf = df["Close"].abs() * buffer_pct
    bull = df["Close"] > df["Open"]
    bear = df["Close"] < df["Open"]

    # ---------------- Range (mean-reversion) levels ----------------
    long_entry = low + entry_atr_mult * atr
    long_sl = low - sl_atr_mult * atr
    long_tp = high - target_atr_gap * atr

    short_entry = high - entry_atr_mult * atr
    short_sl = high + sl_atr_mult * atr
    short_tp = low + target_atr_gap * atr

    # Price touched the entry zone, held above SL, closed back above entry
    long_setup = (
        valid & bull
        & (df["Low"] <= long_entry)
        & (df["Low"] > long_sl)
        & (df["Close"] > long_entry)
        & (long_tp > long_entry)
    )
    short_setup = (
        valid & bear
        & (df["High"] >= short_entry)
        & (df["High"] < short_sl)
        & (df["Close"] < short_entry)
        & (short_tp < short_entry)
    )

    # ---------------- Breakout / breakdown ----------------
    up_lvl = high + buf
    dn_lvl = low - buf

    breakout = (
        valid & bull & vol_ok
        & (df["Close"] > up_lvl)
        & (df["Close"].shift(1) <= up_lvl.shift(1))
    ).fillna(False)

    breakdown = (
        valid & bear & vol_ok
        & (df["Close"] < dn_lvl)
        & (df["Close"].shift(1) >= dn_lvl.shift(1))
    ).fillna(False)

    # ---------------- Assemble (breakouts take priority) ----------------
    conds = [breakout, breakdown, long_setup, short_setup]
    df["SW_SETUP"] = np.select(
        conds,
        ["SWING_BREAKOUT", "SWING_BREAKDOWN",
         "SWING_LONG_ENTRY", "SWING_SHORT_ENTRY"],
        default="",
    )

    # Breakout: SL back inside the range, target = 127.2% range extension
    df["SW_ENTRY"] = np.select(
        conds, [df["Close"], df["Close"], long_entry, short_entry],
        default=np.nan,
    )
    df["SW_SL"] = np.select(
        conds,
        [high - 0.5 * atr, low + 0.5 * atr, long_sl, short_sl],
        default=np.nan,
    )
    df["SW_TARGET"] = np.select(
        conds,
        [low + 1.272 * rng, high - 1.272 * rng, long_tp, short_tp],
        default=np.nan,
    )

    is_long = df["SW_SETUP"].isin(["SWING_BREAKOUT", "SWING_LONG_ENTRY"])
    is_short = df["SW_SETUP"].isin(["SWING_BREAKDOWN", "SWING_SHORT_ENTRY"])

    risk = np.where(is_long, df["SW_ENTRY"] - df["SW_SL"],
           np.where(is_short, df["SW_SL"] - df["SW_ENTRY"], np.nan))
    reward = np.where(is_long, df["SW_TARGET"] - df["SW_ENTRY"],
             np.where(is_short, df["SW_ENTRY"] - df["SW_TARGET"], np.nan))

    df["SW_RR"] = np.where(
        np.asarray(risk) > 0, np.asarray(reward) / np.asarray(risk), np.nan
    ).round(2)

    return df


def color_swing_setup(value) -> str:
    text = str(value)
    if text in ("SWING_BREAKOUT", "SWING_LONG_ENTRY"):
        return "background-color:#C6EFCE; color:#006100; font-weight:bold;"
    if text in ("SWING_BREAKDOWN", "SWING_SHORT_ENTRY"):
        return "background-color:#FFC7CE; color:#9C0006; font-weight:bold;"
    return ""


def run_strategy(
    symbol: str,
    interval: str,
    ema_fast: int,
    ema_slow: int,
    rr: float
) -> pd.DataFrame:

    period = get_yahoo_period(
        interval
    )

    df = fetch_yahoo_data(
        symbol,
        interval,
        period
    )

    if df.empty:
        return df

    # --------------------------------------------------------
    # DATA PIPELINE
    # --------------------------------------------------------

    df = add_heikin_ashi(
        df
    )

    df = add_swings(
        df
    )

    df = add_orb(
        df,
        interval
    )

    df = add_volume_profile(
        df,
        interval
    )

    df = add_core_indicators(
        df,
        ema_fast,
        ema_slow,
        rr
    )

    # --------------------------------------------------------
    # POTENTIAL SWING PREDICTION
    #
    # Called after EMA, volume and candle indicators exist.
    #
    # This does not use future candles.
    # --------------------------------------------------------

    df = add_potential_swings(
        df
    )

    df = add_daily_levels(
        df
    )

    df = add_macd_cpr_signal(
        df,
        ema_fast,
        ema_slow
    )

    # Swing range setups (needs ATR_14 from add_macd_cpr_signal)
    df = add_swing_setups(
        df
    )

    return df


# ============================================================
# STREAMLIT UI
# ============================================================

st.title(
    "HA Swing Intraday Strategy"
)

st.caption(
    "Educational and research tool only. "
    "This is not investment advice."
)


# ============================================================
# DATA REFRESH
# ============================================================

refresh_col1, refresh_col2 = st.columns([1, 5])

with refresh_col1:
    if st.button("Refresh Data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

with refresh_col2:
    st.caption(
        "Yahoo intraday data is cached for 60 seconds. "
        "Use Refresh Data for an immediate new fetch."
    )


# ============================================================
# INPUT FORM
# ============================================================

with st.form(
    "strategy_form"
):

    col1, col2, col3, col4, col5 = st.columns(
        [
            1.4,
            1,
            1,
            1,
            1
        ]
    )

    symbol = (
        col1
        .text_input(
            "Symbol (Yahoo)",
            value="^NSEI"
        )
        .strip()
        .upper()
    )

    interval = col2.selectbox(
        "Interval",
        [
            "1m",
            "2m",
            "5m",
            "15m",
            "1h",
            "1d",
            "1wk",
            "1mo"
        ],
        index=1
    )

    ema_fast = col3.number_input(
        "EMA Fast",
        value=20,
        min_value=5
    )

    ema_slow = col4.number_input(
        "EMA Slow",
        value=50,
        min_value=10
    )

    rr = col5.slider(
        "Risk : Reward",
        1.0,
        3.0,
        1.5,
        0.1
    )

    run = st.form_submit_button(
        "Run Strategy",
        width="stretch"
    )


# ============================================================
# RUN STRATEGY
# ============================================================

if run:

    with st.spinner(
        "Fetching market data and calculating signals..."
    ):

        df = run_strategy(
            symbol,
            interval,
            int(ema_fast),
            int(ema_slow),
            float(rr)
        )

    if df.empty:

        st.error(
            "No data returned from Yahoo Finance. "
            "Please check the symbol or interval."
        )

        st.stop()

    # ========================================================
    # ATR
    # ========================================================

    df["ATR"] = (
        df["TR"]
        .rolling(14)
        .mean()
    )

    df["ATR_BREAKOUT"] = (
        (
            df["RANGE"]
            >
            1.2 * df["ATR"]
        )
        &
        (
            df["Close"]
            >
            df["Open"]
        )
    )

    df["ATR_BREAKDOWN"] = (
        (
            df["RANGE"]
            >
            1.2 * df["ATR"]
        )
        &
        (
            df["Close"]
            <
            df["Open"]
        )
    )

    df["ATR_SIGNAL"] = np.select(
        [
            df["ATR_BREAKOUT"],
            df["ATR_BREAKDOWN"]
        ],
        [
            "ATR_BUY",
            "ATR_SELL"
        ],
        default="NO_ATR"
    )

    # ========================================================
    # LATEST DATA
    # ========================================================

    latest = df.iloc[-1]

    if interval in INTRADAY_INTERVALS:

        buy_zone = (
            latest["LAST_SWING_LOW"]
        )

        sell_zone = (
            latest["LAST_SWING_HIGH"]
        )

    else:

        buy_zone = (
            df["Low"]
            .tail(30)
            .min()
        )

        sell_zone = (
            df["High"]
            .tail(30)
            .max()
        )

    latest_delta = int(
        (
            np.where(
                df["Close"]
                >
                df["Open"],
                df["Volume"],
                0
            )
            -
            np.where(
                df["Close"]
                <
                df["Open"],
                df["Volume"],
                0
            )
        ).sum()
    )

    volume_zone = (
        "BUYING ZONE"
        if latest_delta > 0
        else
        "SELLING ZONE"
        if latest_delta < 0
        else
        "NEUTRAL"
    )

    # ========================================================
    # MARKET SNAPSHOT
    # ========================================================

    st.subheader(
        "Market Snapshot"
    )

    m1, m2, m3, m4, m5 = st.columns(
        5
    )

    m1.metric(
        "BUY Probability",
        f"{latest['BUY_PROB']:.1f}%"
    )

    m2.metric(
        "SELL Probability",
        f"{latest['SELL_PROB']:.1f}%"
    )

    m3.metric(
        "AI Signal",
        latest["AI_SIGNAL"]
    )

    m4.metric(
        "Volume Zone",
        volume_zone
    )

    m5.metric(
        "Net Volume Delta",
        f"{latest_delta:,}"
    )

    # ========================================================
    # POTENTIAL SWING SNAPSHOT
    # ========================================================

    st.subheader(
        "Potential Swing Prediction"
    )

    ps1, ps2, ps3, ps4 = st.columns(
        4
    )

    potential_high = latest[
        "POTENTIAL_SWING_HIGH"
    ]

    potential_low = latest[
        "POTENTIAL_SWING_LOW"
    ]

    high_score = latest[
        "SWING_HIGH_SCORE"
    ]

    low_score = latest[
        "SWING_LOW_SCORE"
    ]

    potential_signal = latest[
        "POTENTIAL_SWING_SIGNAL"
    ]

    ps1.metric(
        "Potential Swing High",
        (
            f"{potential_high:.2f}"
            if pd.notna(
                potential_high
            )
            else
            "N/A"
        )
    )

    ps2.metric(
        "High Score",
        (
            f"{high_score:.0f}/100"
            if pd.notna(
                high_score
            )
            else
            "0/100"
        )
    )

    ps3.metric(
        "Potential Swing Low",
        (
            f"{potential_low:.2f}"
            if pd.notna(
                potential_low
            )
            else
            "N/A"
        )
    )

    ps4.metric(
        "Low Score",
        (
            f"{low_score:.0f}/100"
            if pd.notna(
                low_score
            )
            else
            "0/100"
        )
    )

    if potential_signal:

        if (
            "HIGH"
            in potential_signal
        ):

            st.warning(
                f"Potential swing high detected: "
                f"{potential_high:.2f} | "
                f"Score: {high_score:.0f}/100"
            )

        elif (
            "LOW"
            in potential_signal
        ):

            st.info(
                f"Potential swing low detected: "
                f"{potential_low:.2f} | "
                f"Score: {low_score:.0f}/100"
            )

    # ========================================================
    # FIBONACCI SNAPSHOT
    # ========================================================

    st.subheader("Fibonacci Swing Levels")

    f1, f2, f3, f4, f5 = st.columns(5)

    f1.metric(
        "Swing Low",
        (
            f"{latest['FIB_SWING_LOW']:.2f}"
            if pd.notna(latest.get("FIB_SWING_LOW"))
            else "N/A"
        )
    )

    f2.metric(
        "Swing High",
        (
            f"{latest['FIB_SWING_HIGH']:.2f}"
            if pd.notna(latest.get("FIB_SWING_HIGH"))
            else "N/A"
        )
    )

    f3.metric(
        "Fib 61.8%",
        (
            f"{latest['FIB_618']:.2f}"
            if pd.notna(latest.get("FIB_618"))
            else "N/A"
        )
    )

    f4.metric(
        "Fib Signal",
        latest.get("FIB_SIGNAL", "") or "NONE"
    )

    f5.metric(
        "Fib Target",
        (
            f"{latest['FIB_TARGET']:.2f}"
            if pd.notna(latest.get("FIB_TARGET"))
            else "N/A"
        )
    )

    # ========================================================
    # PRICE ZONES
    # ========================================================

    st.subheader(
        "Price Zones"
    )

    z1, z2, z3, z4 = st.columns(
        4
    )

    z1.metric(
        "Buy Zone",
        (
            round(
                buy_zone,
                2
            )
            if pd.notna(
                buy_zone
            )
            else
            "N/A"
        )
    )

    z2.metric(
        "Sell Zone",
        (
            round(
                sell_zone,
                2
            )
            if pd.notna(
                sell_zone
            )
            else
            "N/A"
        )
    )

    z3.metric(
        "POC",
        (
            round(
                latest["POC"],
                2
            )
            if pd.notna(
                latest["POC"]
            )
            else
            "N/A"
        )
    )

    z4.metric(
        "ADX Trend",
        latest["ADX_TREND"]
    )

    # ========================================================
    # ORB
    # ========================================================

    latest_orb = (
        df[
            df["TradeDate"]
            ==
            df["TradeDate"].max()
        ][
            [
                "ORB_HIGH",
                "ORB_LOW"
            ]
        ]
        .dropna()
    )

    if not latest_orb.empty:

        st.info(

            f"ORB High: "
            f"{round(latest_orb['ORB_HIGH'].iloc[0], 2)}"
            f" | "
            f"ORB Low: "
            f"{round(latest_orb['ORB_LOW'].iloc[0], 2)}"
            f" | "
            f"Yesterday High: "
            f"{round(latest['YDAY_HIGH'], 2) if pd.notna(latest['YDAY_HIGH']) else 'N/A'}"
            f" | "
            f"Yesterday Low: "
            f"{round(latest['YDAY_LOW'], 2) if pd.notna(latest['YDAY_LOW']) else 'N/A'}"
          
        )

    # ========================================================
    # DISPLAY COLUMNS
    # ========================================================

    # Confirmed swing boolean columns are intentionally hidden.
    #
    # SWING_HIGH
    # SWING_LOW
    # HA_SWING_HIGH
    # HA_SWING_LOW
    #
    # They remain internally available for price-cell
    # highlighting and chart markers.

    display_cols = [

        "Open",
        "Close",
        "High",
        "Low",
        "BREAKOUT_TYPE",
        "POTENTIAL_SWING_LOW",
        "POTENTIAL_SWING_HIGH",
        "MACD_SIGNAL",
        "MACD_CPR_SIGNAL",
        "ATR",
        "POTENTIAL_SWING_SIGNAL",
        # "SWING_LOW",
        # "SWING_HIGH",

        # ----------------------------------------------------
        # Fibonacci swing engine
        # ----------------------------------------------------
        "FIB_SIGNAL",

        # ----------------------------------------------------
        # Swing range setups
        # ----------------------------------------------------
        "SW_SETUP",
        "SW_ENTRY",
        "SW_SL",
        "SW_TARGET",
        "SW_RR",

        # "FIB_DIRECTION",
        # "FIB_ZONE",
        # "FIB_SWING_LOW",
        # "FIB_SWING_HIGH",
        # "FIB_382",
        # "FIB_500",
        # "FIB_618",
        # "FIB_786",
        # "FIB_1272",
        # "FIB_1618",
        # "FIB_ENTRY",
        # "FIB_SL",
        # "FIB_TARGET",
        # "FIB_RR",

       

        "STRONG_BODY",

        "SIGNAL",

        "CPR_SIGNAL",

        "HH_LL_SIGNAL",
       

        "HA_TREND",
        "ADX_TREND",
        
        
        "SWING_LOW_SCORE",

        
        "SWING_HIGH_SCORE",

       
        # ----------------------------------------------------
        # Buyer / seller levels
        # ----------------------------------------------------

        "BUYER_PRICE_LEVEL",
        "SELLER_PRICE_LEVEL",

        # ----------------------------------------------------
        # Volume
        # ----------------------------------------------------

        "Volume",
        "VOL_STRONG",

        # ----------------------------------------------------
        # Confirmed HA swing levels
        # ----------------------------------------------------

        "HA_SW_LOW",
        "HA_SW_HIGH",

        # ----------------------------------------------------
        # NEW: Potential swing prediction
        # ----------------------------------------------------


        # ----------------------------------------------------
        # EMA
        # ----------------------------------------------------

        "EMA_7",
        f"EMA_{int(ema_fast)}",
        f"EMA_{int(ema_slow)}",
        "OPTIONS_SIGNAL",

        # # ----------------------------------------------------
        # # CPR
        # # ----------------------------------------------------

        # "CPR_PIVOT",
        # "CPR_BC",
        # "CPR_TC",

        # "NARROW_CPR",

        # # ----------------------------------------------------
        # # Predicted trading range
        # # ----------------------------------------------------

        # "PREDICTED_LOW",
        # "PREDICTED_HIGH",

        # ----------------------------------------------------
        # Options
        # ----------------------------------------------------

      
    ]

    # --------------------------------------------------------
    # Safety: only use columns that exist.
    # --------------------------------------------------------

    display_cols = [
        column
        for column in display_cols
        if column in df.columns
    ]

    # ========================================================
    # CHART
    # ========================================================

    st.plotly_chart(
        build_chart(
            df,
            symbol,
            interval,
            int(ema_fast),
            int(ema_slow)
        ),
        width="stretch"
    )

    # ========================================================
    # DATA TABLE
    # ========================================================

    st.subheader(
        f"Last 200 Candles ({interval})"
    )

    # --------------------------------------------------------
    # Create table_df BEFORE styling.
    #
    # This also fixes the previous:
    #
    # NameError: name 'table_df' is not defined
    #
    # --------------------------------------------------------

    table_df = (
        df[
            display_cols
        ]
        .tail(20)
        .copy()
    )

    # --------------------------------------------------------
    # Styled table
    # --------------------------------------------------------

    styled_df = (
        table_df
        .style

        # ----------------------------------------------------
        # Breakout colors
        # ----------------------------------------------------

        .map(
            color_breakout,
            subset=[
                "BREAKOUT_TYPE"
            ]
        )

        # ----------------------------------------------------
        # Fibonacci signal colors
        # ----------------------------------------------------
        .map(
            color_fibonacci,
            subset=[
                "FIB_SIGNAL"
            ]
        )

        # ----------------------------------------------------
        # Swing range setup colors
        # ----------------------------------------------------
        .map(
            color_swing_setup,
            subset=[
                "SW_SETUP"
            ]
        )

        # ----------------------------------------------------
        # MACD colors
        # ----------------------------------------------------

        .map(
            color_macd,
            subset=[
                "MACD_SIGNAL"
            ]
        )

        # ----------------------------------------------------
        # Potential swing signal colors
        # ----------------------------------------------------

        .map(
            color_potential_swing,
            subset=[
                "POTENTIAL_SWING_SIGNAL"
            ]
        )

        # ----------------------------------------------------
        # Potential swing scores
        # ----------------------------------------------------

        .map(
            color_swing_score,
            subset=[
                "SWING_HIGH_SCORE",
                "SWING_LOW_SCORE"
            ]
        )

        # ----------------------------------------------------
        # Options signal row
        # ----------------------------------------------------

        .apply(
            highlight_signal,
            axis=1
        )

        # ----------------------------------------------------
        # Confirmed swing price cells
        #
        # Applied after row highlighting.
        # ----------------------------------------------------

        .apply(
            lambda row:
            highlight_swing_price_cells(
                row,
                df
            ),
            axis=1
        )

        # ----------------------------------------------------
        # Potential swing cells
        #
        # Applied last.
        # ----------------------------------------------------

        .apply(
            highlight_potential_swing_cells,
            axis=1
        )
    )

    # ========================================================
    # DISPLAY
    # ========================================================

    st.dataframe(
        styled_df,
        width="stretch",
        height=700
    )

    # ========================================================
    # SCORE EXPLANATION
    # ========================================================

    # ========================================================
    # SUCCESS
    # ========================================================

    st.success(
        "Strategy executed successfully."
    )

else:

    st.info(
        "Choose symbol, interval, EMA settings, "
        "then click Run Strategy."
    )