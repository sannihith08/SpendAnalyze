"""
StockMaster Pro — NSE Stocks Opening O=H / O=L Scanner
DhanHQ | NSE cash equity instruments | Streamlit

- Monitors NSE_EQ cash instruments for every NSE F&O stock underlying
  (derived from Dhan's NSE FUTSTK contracts).
- 5-second polling of Dhan's REST OHLC snapshot, NOT a tick-by-tick engine.
- Signal-only: no orders are placed.
"""

import re
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from dhanhq import DhanContext, dhanhq

from pages.config_Dhan import CLIENT_ID, ACCESS_TOKEN

MASTER_URL = "https://images.dhan.co/api-data/api-scrip-master.csv"
IST = timezone(timedelta(hours=5, minutes=30))
POLL_SECONDS = 5
BATCH_SIZE = 200          # Dhan allows up to 1000 IDs per quote request
REQUEST_GAP_SEC = 1.1     # Dhan market-quote limit is ~1 request / second
TICK = 0.05

# Matches the expiry part of a futures trading symbol, e.g.
# RELIANCE-Dec2026-FUT, M&M-Dec2026-FUT, BAJAJ-AUTO-Dec2026-FUT
FUT_SUFFIX = re.compile(r"-(?:\d{1,2}-)?[A-Z]{3}-?\d{2,4}(?:-FUT)?$")

st.set_page_config(
    page_title="StockMaster Pro — Opening Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.big-font{font-size:30px;font-weight:800;margin-bottom:0}
.sub-font{font-size:13px;color:#6B7280}
</style>
""", unsafe_allow_html=True)


# -------------------- Dhan client / master --------------------
@st.cache_resource
def get_dhan_client():
    return dhanhq(DhanContext(CLIENT_ID, ACCESS_TOKEN))


@st.cache_data(ttl=300, show_spinner=False)
def check_auth():
    """Cached auth check so it is not repeated on every 5-second refresh."""
    return get_dhan_client().get_fund_limits()


@st.cache_data(ttl=3600, show_spinner=False)
def load_scrip_master():
    df = pd.read_csv(MASTER_URL, low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


def pick_column(df, names):
    for name in names:
        if name in df.columns:
            return name
    return None


def futures_underlying(trading_symbol):
    """'BAJAJ-AUTO-DEC2026-FUT' -> 'BAJAJ-AUTO'."""
    return FUT_SUFFIX.sub("", str(trading_symbol).strip().upper())


def prepare_stock_universe(raw):
    """
    Join NSE FUTSTK underlyings to NSE_EQ cash security IDs.
    Returns (universe_df, diagnostics_dict).
    """
    ex = pick_column(raw, ["SEM_EXM_EXCH_ID", "EXCH_ID", "EXCHANGE"])
    seg = pick_column(raw, ["SEM_SEGMENT", "SEGMENT"])
    iid = pick_column(raw, ["SEM_SMST_SECURITY_ID", "SECURITY_ID", "SEM_SECURITY_ID"])
    typ = pick_column(raw, ["SEM_INSTRUMENT_NAME", "INSTRUMENT"])
    sym = pick_column(raw, ["SEM_TRADING_SYMBOL", "TRADING_SYMBOL", "SYMBOL_NAME"])
    und = pick_column(raw, ["SEM_UNDERLYING_SYMBOL", "UNDERLYING_SYMBOL"])
    ser = pick_column(raw, ["SEM_SERIES", "SERIES"])
    custom = pick_column(raw, ["SEM_CUSTOM_SYMBOL", "DISPLAY_NAME"])

    required = {"exchange": ex, "segment": seg, "security id": iid,
                "instrument": typ, "symbol": sym}
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(
            "Cannot map Dhan master columns: " + ", ".join(missing)
            + f". Columns found: {list(raw.columns)}"
        )

    m = pd.DataFrame({
        "exchange": raw[ex].astype(str).str.upper().str.strip(),
        "segment": raw[seg].astype(str).str.upper().str.strip(),
        "instrument": raw[typ].astype(str).str.upper().str.strip(),
        "security_id": raw[iid].astype(str).str.replace(r"\.0$", "", regex=True).str.strip(),
        "trading_symbol": raw[sym].astype(str).str.upper().str.strip(),
        "underlying": raw[und].astype(str).str.upper().str.strip() if und else "",
        "series": raw[ser].astype(str).str.upper().str.strip() if ser else "",
        "custom_symbol": raw[custom].astype(str).str.strip() if custom else raw[sym].astype(str).str.strip(),
    })

    # --- Cash equities ---
    eq = m[m.exchange.eq("NSE") & m.segment.eq("E")
           & m.instrument.isin(["EQUITY", "EQ"]) & m.security_id.ne("")].copy()
    if eq.empty:  # segment coded differently in some master variants
        eq = m[m.exchange.eq("NSE") & m.instrument.isin(["EQUITY", "EQ"])].copy()
    if ser and eq["series"].eq("EQ").any():
        eq = eq[eq["series"].eq("EQ")]

    # --- Stock futures (excludes FUTIDX) ---
    fut = m[m.exchange.eq("NSE") & m.segment.eq("D") & m.instrument.eq("FUTSTK")].copy()

    diag = {
        "master rows": len(m),
        "NSE equity rows": len(eq),
        "NSE FUTSTK rows": len(fut),
        "FUTSTK sample": fut["trading_symbol"].head(3).tolist(),
    }

    if eq.empty:
        raise ValueError(f"No NSE cash-equity rows found. Diagnostics: {diag}")

    if fut.empty:
        diag["note"] = "No FUTSTK rows found; showing the full NSE equity list instead."
    else:
        # Prefer the master's underlying column when it is populated,
        # otherwise derive the underlying from the contract symbol.
        names = set()
        if und:
            names = {x for x in fut["underlying"] if x and x not in ("NAN", "NA", "0")}
        if not names:
            names = {futures_underlying(s) for s in fut["trading_symbol"]}
        diag["underlying symbols"] = len(names)
        diag["underlying sample"] = sorted(names)[:5]

        matched = eq[eq["trading_symbol"].isin(names)]
        if matched.empty:
            diag["note"] = "Underlying names did not match any equity symbol; showing full NSE equity list."
        else:
            eq = matched

    eq = eq.drop_duplicates("trading_symbol")
    eq["display"] = eq["trading_symbol"] + " (" + eq["security_id"] + ")"
    eq = eq.sort_values("trading_symbol").reset_index(drop=True)
    diag["final universe"] = len(eq)
    return eq[["trading_symbol", "security_id", "custom_symbol", "display"]], diag


# -------------------- Time helpers --------------------
def ist_now():
    return datetime.now(IST)


def market_state(now):
    if now.weekday() >= 5:
        return False, "Weekend — NSE normally closed"
    start = now.replace(hour=9, minute=15, second=0, microsecond=0)
    end = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if start <= now <= end:
        return True, "Market hours"
    return False, "Outside NSE market hours"


def chunks(items, size=BATCH_SIZE):
    for i in range(0, len(items), size):
        yield items[i:i + size]


# -------------------- Market data --------------------
def _extract_market_rows(response):
    """Normalise Dhan OHLC response into {security_id: {ltp, open, high, low, close, volume}}."""
    if not isinstance(response, dict):
        raise RuntimeError(f"Unexpected Dhan response: {response!r}")
    if response.get("status") == "failure":
        raise RuntimeError(str(response.get("remarks") or response))

    data = response.get("data") or {}
    # SDK sometimes nests another {"data": {...}} level
    if isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = data["data"]

    result = {}

    def parse(sid, item):
        ohlc = item.get("ohlc") or item.get("OHLC") or {}
        result[str(sid)] = {
            "ltp": item.get("last_price", item.get("ltp", item.get("LTP"))),
            "open": ohlc.get("open", item.get("open")),
            "high": ohlc.get("high", item.get("high")),
            "low": ohlc.get("low", item.get("low")),
            "close": ohlc.get("close", item.get("close")),
            "volume": item.get("volume", item.get("total_volume")),
        }

    if isinstance(data, dict):
        for seg_value in data.values():
            if isinstance(seg_value, dict):
                for sid, item in seg_value.items():
                    if isinstance(item, dict):
                        parse(sid, item)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                sid = item.get("security_id", item.get("securityId"))
                if sid is not None:
                    parse(sid, item)
    return result


def fetch_ohlc_snapshots(dhan, stock_df):
    all_rows = {}
    ids = [int(x) if str(x).isdigit() else x for x in stock_df["security_id"]]
    for batch in chunks(ids):
        for attempt in range(3):
            try:
                response = dhan.ohlc_data({"NSE_EQ": batch})
                all_rows.update(_extract_market_rows(response))
                break
            except RuntimeError as exc:
                # rate-limit style errors: back off and retry
                if attempt == 2 or not any(k in str(exc).lower() for k in ("429", "805", "limit", "too many")):
                    raise
                time.sleep(2 * (attempt + 1))
        time.sleep(REQUEST_GAP_SEC)
    return all_rows


# -------------------- Signal logic --------------------
def update_opening_state(stock_df, snapshots, now):
    day_key = now.strftime("%Y-%m-%d")
    if st.session_state.get("opening_day") != day_key:
        st.session_state.opening_day = day_key
        st.session_state.opening_state = {}

    state = st.session_state.opening_state
    rows = []

    for r in stock_df.itertuples(index=False):
        q = snapshots.get(str(r.security_id))
        if not q:
            continue
        try:
            op, high, low, ltp = (float(q[k]) for k in ("open", "high", "low", "ltp"))
        except (TypeError, ValueError, KeyError):
            continue
        if not all(np.isfinite(x) and x > 0 for x in (op, high, low, ltp)):
            continue

        key = str(r.security_id)
        rec = state.get(key)
        if rec is None or abs(float(rec["open"]) - op) > TICK:
            rec = {"first_seen": now, "open": op, "local_high": high, "local_low": low,
                   "candidate_side": "", "candidate_since": None}

        rec["local_high"] = max(float(rec["local_high"]), high, ltp)
        rec["local_low"] = min(float(rec["local_low"]), low, ltp)

        oh_invalid = high > op + TICK or rec["local_high"] > op + TICK
        ol_invalid = low < op - TICK or rec["local_low"] < op - TICK

        open_is_high = (not oh_invalid) and ltp < op - TICK
        open_is_low = (not ol_invalid) and ltp > op + TICK

        if open_is_high:
            side, signal = "SELL", "O=H SELL"
            reason = "Open remains day high; LTP below open"
        elif open_is_low:
            side, signal = "BUY", "O=L BUY"
            reason = "Open remains day low; LTP above open"
        else:
            side, signal = "", "WAIT"
            reason = "Waiting for price to move away from open without breaking it"

        if side:
            if rec["candidate_side"] != side or rec["candidate_since"] is None:
                rec["candidate_side"], rec["candidate_since"] = side, now
            secs = (now - rec["candidate_since"]).total_seconds()
            status = "CONFIRMED" if secs >= 60 else "PROVISIONAL"
        else:
            rec["candidate_side"], rec["candidate_since"] = "", None
            secs = max(0.0, (now - rec["first_seen"]).total_seconds())
            status = "WAIT"

        if oh_invalid and ol_invalid:
            signal, status = "NO O=H/O=L", "INVALIDATED"
            reason = "Both opening extremes have been exceeded"
        elif oh_invalid and not side:
            reason = "High exceeded open (O=H invalid)"
        elif ol_invalid and not side:
            reason = "Low went below open (O=L invalid)"

        state[key] = rec
        rows.append({
            "Symbol": r.trading_symbol, "Security ID": key,
            "Open": op, "High": high, "Low": low, "LTP": ltp,
            "Change %": round((ltp - op) / op * 100, 3),
            "Signal": signal, "Status": status,
            "Elapsed sec": round(secs, 1), "Reason": reason,
            "Volume": q.get("volume"),
        })

    return pd.DataFrame(rows)


def add_confirmation_filters(frame):
    if frame.empty:
        return frame
    out = frame.copy()
    out["Score"] = np.select(
        [out["Status"].eq("CONFIRMED"), out["Status"].eq("PROVISIONAL")], [70, 45], default=0)
    out["Distance from open %"] = out["Change %"].abs().round(3)
    return out


# -------------------- Connection --------------------
try:
    dhan = get_dhan_client()
    auth = check_auth()
    if isinstance(auth, dict) and auth.get("status") == "failure":
        st.error("Dhan authentication failed. Check CLIENT_ID and ACCESS_TOKEN.")
        st.json(auth)
        st.stop()
except Exception as exc:
    st.error(f"Could not connect to Dhan: {exc}")
    st.stop()

# -------------------- Page --------------------
st.markdown('<p class="big-font">📈 StockMaster Pro — NSE Opening O=H / O=L Scanner</p>',
            unsafe_allow_html=True)
st.markdown('<p class="sub-font">NSE cash equities · F&O stock universe · Dhan market data · '
            '5-second snapshots · Signal-only</p>', unsafe_allow_html=True)

now = ist_now()
is_open, market_msg = market_state(now)
st.caption(f"IST: {now:%d-%b-%Y %H:%M:%S} · {market_msg}")

try:
    with st.spinner("Loading Dhan instrument master..."):
        raw_master = load_scrip_master()
        universe, diag = prepare_stock_universe(raw_master)
except Exception as exc:
    st.error(f"Could not prepare NSE stock universe: {exc}")
    st.stop()

with st.expander("Universe diagnostics"):
    st.json(diag)

if universe.empty:
    st.error("No stock instruments found. See diagnostics above.")
    st.stop()
if diag.get("note"):
    st.warning(diag["note"])

st.download_button(
    "⬇️ Download NSE F&O stock list (CSV)",
    data=universe[["trading_symbol", "security_id", "custom_symbol"]].to_csv(index=False).encode("utf-8"),
    file_name="stockmaster_nse_fno_stocks.csv", mime="text/csv",
)

st.subheader("🔎 Stock Search & Watchlist")
left, right = st.columns([2, 1])
with left:
    search_text = st.text_input("Search stock symbol / name", placeholder="Example: ASHOKLEY, BEL, AUBANK")
with right:
    scan_all = st.toggle("Scan all F&O stocks", value=True)

uploaded = st.file_uploader("Upload watchlist CSV (symbol or trading_symbol column)", type=["csv"])
watch_symbols = None
if uploaded is not None:
    try:
        up = pd.read_csv(uploaded)
        up.columns = [str(c).strip().lower() for c in up.columns]
        col = next((c for c in ["trading_symbol", "symbol", "tradingsymbol", "stock"] if c in up.columns), None)
        if col is None:
            st.error("CSV must contain a column named symbol or trading_symbol.")
        else:
            watch_symbols = set(up[col].dropna().astype(str).str.strip().str.upper())
            st.success(f"Loaded {len(watch_symbols)} symbols from uploaded CSV.")
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")

filtered = universe.copy()
if search_text.strip():
    needle = search_text.strip().upper()
    filtered = filtered[
        filtered["trading_symbol"].str.contains(needle, na=False, regex=False)
        | filtered["custom_symbol"].str.upper().str.contains(needle, na=False, regex=False)
    ]
if watch_symbols is not None:
    filtered = filtered[filtered["trading_symbol"].isin(watch_symbols)]

if not scan_all:
    selected = st.multiselect(
        "Choose stocks to scan",
        options=filtered["trading_symbol"].tolist(),
        default=filtered["trading_symbol"].head(min(10, len(filtered))).tolist(),
    )
    scan_df = filtered[filtered["trading_symbol"].isin(selected)].copy()
else:
    scan_df = filtered.copy()

st.caption(f"Universe available: {len(universe)} stocks · Selected for scan: {len(scan_df)}")
st.download_button(
    "⬇️ Download current selected stocks (CSV)",
    data=scan_df[["trading_symbol", "security_id", "custom_symbol"]].to_csv(index=False).encode("utf-8"),
    file_name="stockmaster_selected_stocks.csv", mime="text/csv",
)

c1, c2, c3 = st.columns(3)
with c1:
    auto_refresh = st.toggle("Auto refresh every 5 seconds", value=False)
with c2:
    show_wait = st.toggle("Show WAIT stocks", value=False)
with c3:
    st.metric("Polling batch size", f"{BATCH_SIZE} IDs")

st.info(
    "Detection rule: O=H when session High remains at Open and LTP moves below Open; "
    "O=L when session Low remains at Open and LTP moves above Open. "
    "A later break of the opening extreme invalidates that candidate."
)

scan_clicked = st.button("🔄 Scan now", type="primary", use_container_width=True)

if scan_df.empty:
    st.warning("No stocks match the current search/watchlist selection.")
    st.stop()

if not is_open:
    st.warning("Market is closed. Values below are the last available snapshot; "
               "opening signals are meaningful only during the live session.")

# Only hit the API on button click, auto-refresh, or first load —
# not on every widget interaction.
if scan_clicked or auto_refresh or "last_live" not in st.session_state:
    try:
        with st.spinner(f"Fetching NSE_EQ OHLC snapshots for {len(scan_df)} stocks..."):
            snapshots = fetch_ohlc_snapshots(dhan, scan_df)
        live_new = update_opening_state(scan_df, snapshots, ist_now())
        st.session_state["last_live"] = add_confirmation_filters(live_new)
        st.session_state["last_scan_time"] = ist_now()
    except Exception as exc:
        st.error(f"Live market-data scan failed: {exc}")
        st.caption("Check Dhan Data API subscription, rate limits, SDK version and security IDs.")
        st.stop()

live = st.session_state.get("last_live", pd.DataFrame())
if not live.empty:
    live = live[live["Symbol"].isin(scan_df["trading_symbol"])]
if "last_scan_time" in st.session_state:
    st.caption(f"Last scan: {st.session_state['last_scan_time']:%H:%M:%S} IST")

if live.empty:
    st.warning("No valid OHLC snapshots were returned. Check Dhan market-data access.")
else:
    buy = live[live["Signal"].eq("O=L BUY")].sort_values(["Status", "Change %"], ascending=[True, False])
    sell = live[live["Signal"].eq("O=H SELL")].sort_values(["Status", "Change %"], ascending=[True, True])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("O=L BUY candidates", len(buy))
    m2.metric("O=H SELL candidates", len(sell))
    m3.metric("Provisional", int(live["Status"].eq("PROVISIONAL").sum()))
    m4.metric("Confirmed", int(live["Status"].eq("CONFIRMED").sum()))

    tab_buy, tab_sell, tab_all = st.tabs(["🟢 O=L BUY", "🔴 O=H SELL", "📋 All scanned stocks"])
    display = ["Symbol", "Open", "High", "Low", "LTP", "Change %", "Status", "Elapsed sec", "Reason"]
    with tab_buy:
        st.dataframe(buy[display], use_container_width=True, hide_index=True)
    with tab_sell:
        st.dataframe(sell[display], use_container_width=True, hide_index=True)
    with tab_all:
        view = live if show_wait else live[live["Signal"].ne("WAIT")]
        st.dataframe(view[display + ["Signal"]], use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download live scan results (CSV)",
        data=live.to_csv(index=False).encode("utf-8"),
        file_name=f"opening_ohl_scan_{ist_now():%Y%m%d_%H%M%S}.csv", mime="text/csv",
    )

    st.subheader("Confirmation checklist")
    st.markdown("""
    - **Provisional:** opening extreme intact and LTP has moved away from Open.
    - **Confirmed:** same condition persisted for at least 60 seconds.
    - **Invalidated:** price traded beyond the opening high/low.
    - VWAP, relative volume and candle trend are not available in OHLC snapshots;
      add them from quote/candle data before treating a candidate as a trade.
    """)

st.caption("No orders are placed by this scanner. For observation and signal validation only.")

if auto_refresh:
    st_autorefresh(interval=POLL_SECONDS * 1000, key="opening_ohl_autorefresh")
