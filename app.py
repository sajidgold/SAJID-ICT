"""SAJID ICT - live gold dashboard (Streamlit)."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
import streamlit as st
import yfinance as yf

try:
    import dukascopy_python as dk
except Exception:  # library missing -> fall back to yfinance
    dk = None

st.set_page_config(page_title="SAJID ICT", layout="wide", initial_sidebar_state="collapsed")

NY = pytz.timezone("America/New_York")
REFRESH_SEC = 10

st.markdown(
    """
    <style>
    .stApp {background:#0b0f17;color:#e6e9ef;}
    .block-container {padding-top:0.8rem;padding-bottom:0.5rem;}
    .tile {background:#121826;border:1px solid #1f2a3d;border-radius:8px;padding:8px 10px;}
    .tile .n {font-size:11px;color:#8a94a8;}
    .tile .v {font-size:18px;font-weight:700;}
    .tile .s {font-size:10px;color:#6b7488;}
    .up {color:#22c55e;} .dn {color:#ef4444;}
    .box {background:#121826;border:1px solid #1f2a3d;border-radius:8px;padding:10px;margin-bottom:8px;}
    .h {font-size:12px;color:#8a94a8;letter-spacing:1px;margin-bottom:6px;}
    </style>
    """,
    unsafe_allow_html=True,
)

TF = {
    "1m": ("INTERVAL_MIN_1", "1m", 1, 1),
    "5m": ("INTERVAL_MIN_5", "5m", 3, 5),
    "15m": ("INTERVAL_MIN_15", "15m", 7, 15),
    "30m": ("INTERVAL_MIN_30", "30m", 12, 30),
    "1h": ("INTERVAL_HOUR_1", "1h", 25, 60),
    "4h": ("INTERVAL_HOUR_4", "1h", 90, 240),
    "1D": ("INTERVAL_DAY_1", "1d", 400, 1440),
    "1W": ("INTERVAL_WEEK_1", "1wk", 1500, 10080),
}


# ---------------------------------------------------------------- data
def _clean(df):
    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close"]].dropna()
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx.tz_convert(NY)
    return df


def _from_dukascopy(tf):
    name, _, days, _ = TF[tf]
    interval = getattr(dk, name)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    df = dk.fetch("XAU/USD", interval, dk.OFFER_SIDE_BID, start, end)
    return _clean(df)


def _from_yahoo(tf):
    _, yint, days, _ = TF[tf]
    period = f"{min(days, 59)}d" if yint in ("1m", "5m", "15m", "30m") else f"{min(days, 700)}d"
    if yint == "1m":
        period = "5d"
    df = yf.download("GC=F", period=period, interval=yint, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _clean(df)
    if tf == "4h":
        df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return df


@st.cache_data(ttl=REFRESH_SEC, show_spinner=False)
def gold(tf):
    if dk is not None:
        try:
            df = _from_dukascopy(tf)
            if len(df) > 20:
                return df, "Dukascopy spot (live)"
        except Exception:
            pass
    return _from_yahoo(tf), "Gold futures GC=F (delayed)"


@st.cache_data(ttl=60, show_spinner=False)
def tile(sym):
    try:
        d = yf.Ticker(sym).history(period="5d", interval="1d")
        last, prev = float(d["Close"].iloc[-1]), float(d["Close"].iloc[-2])
        return last, last - prev, float(d["High"].iloc[-1]), float(d["Low"].iloc[-1])
    except Exception:
        return None


# ---------------------------------------------------------------- ICT logic
def swings(df, n=3):
    h, l = df["high"].values, df["low"].values
    sh, sl = [], []
    for i in range(n, len(df) - n):
        if h[i] == max(h[i - n:i + n + 1]):
            sh.append(i)
        if l[i] == min(l[i - n:i + n + 1]):
            sl.append(i)
    return sh, sl


def fvgs(df, keep=6):
    out = []
    h, l = df["high"].values, df["low"].values
    for i in range(2, len(df)):
        if l[i] > h[i - 2]:
            lo, hi = h[i - 2], l[i]
            if df["low"].values[i + 1:].min(initial=np.inf) > lo:
                out.append((i - 1, lo, hi, "bull"))
        elif h[i] < l[i - 2]:
            lo, hi = h[i], l[i - 2]
            if df["high"].values[i + 1:].max(initial=-np.inf) < hi:
                out.append((i - 1, lo, hi, "bear"))
    return out[-keep:]


def sweeps_mss(df, sh, sl):
    """Liquidity sweep of a swing, then market structure shift."""
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    sweeps, mss = [], []
    for j in sh:
        for k in range(j + 1, min(j + 40, len(df))):
            if h[k] > h[j]:
                if c[k] < h[j]:
                    sweeps.append((k, h[j], "bear"))
                    lows = [s for s in sl if j < s < k]
                    ref = l[lows[-1]] if lows else l[j:k + 1].min()
                    for m in range(k + 1, min(k + 30, len(df))):
                        if c[m] < ref:
                            mss.append((m, ref, "bear", k))
                            break
                break
    for j in sl:
        for k in range(j + 1, min(j + 40, len(df))):
            if l[k] < l[j]:
                if c[k] > l[j]:
                    sweeps.append((k, l[j], "bull"))
                    highs = [s for s in sh if j < s < k]
                    ref = h[highs[-1]] if highs else h[j:k + 1].max()
                    for m in range(k + 1, min(k + 30, len(df))):
                        if c[m] > ref:
                            mss.append((m, ref, "bull", k))
                            break
                break
    return sorted(sweeps)[-8:], sorted(mss)[-6:]


def sr_levels(df, sh, sl, tol=0.0015):
    pts = [df["high"].values[i] for i in sh] + [df["low"].values[i] for i in sl]
    pts.sort()
    groups = []
    for p in pts:
        if groups and abs(p - np.mean(groups[-1])) / p < tol:
            groups[-1].append(p)
        else:
            groups.append([p])
    lv = [(float(np.mean(g)), len(g)) for g in groups if len(g) >= 2]
    price = df["close"].iloc[-1]
    lv.sort(key=lambda x: abs(x[0] - price))
    return lv[:8]


def bias(df):
    if len(df) < 60:
        return "—", 0
    ema = df["close"].ewm(span=50).mean()
    sh, sl = swings(df)
    up = df["close"].iloc[-1] > ema.iloc[-1]
    hh = len(sh) > 1 and df["high"].values[sh[-1]] > df["high"].values[sh[-2]]
    hl = len(sl) > 1 and df["low"].values[sl[-1]] > df["low"].values[sl[-2]]
    score = (1 if up else -1) + (1 if hh else -1) + (1 if hl else -1)
    return ("▲ Bullish" if score > 0 else "▼ Bearish"), score


def make_signal(df, mss, fv, tf):
    if not mss:
        return None
    m, ref, d, sweep_i = mss[-1]
    if len(df) - m > 12:
        return None
    zone = [f for f in fv if f[3] == d and f[0] >= sweep_i]
    if not zone:
        return None
    _, lo, hi, _ = zone[-1]
    entry = (lo + hi) / 2
    if d == "bear":
        sl = df["high"].values[sweep_i] + 0.5
        r = sl - entry
        tps = [entry - r * k for k in (1, 2, 3, 4)]
    else:
        sl = df["low"].values[sweep_i] - 0.5
        r = entry - sl
        tps = [entry + r * k for k in (1, 2, 3, 4)]
    if r <= 0:
        return None
    return {"dir": "SELL" if d == "bear" else "BUY", "tf": tf, "entry": entry, "sl": sl, "tps": tps,
            "time": df.index[m].strftime("%b %d %H:%M ET")}


# ---------------------------------------------------------------- UI
def session_now():
    t = datetime.now(NY)
    hr = t.hour + t.minute / 60
    if 20 <= hr or hr < 3:
        return "Asia"
    if 3 <= hr < 8:
        return "London"
    if 8 <= hr < 17:
        return "New York"
    return "Between sessions"


def header():
    now = datetime.now(timezone.utc)
    clocks = " &nbsp;|&nbsp; ".join(
        f"<b>{n}</b> {now.astimezone(pytz.timezone(z)).strftime('%H:%M:%S')}"
        for n, z in [("Tokyo", "Asia/Tokyo"), ("London", "Europe/London"), ("New York", "America/New_York")]
    )
    st.markdown(
        f"<div class='box' style='display:flex;justify-content:space-between;flex-wrap:wrap'>"
        f"<span style='font-size:20px;font-weight:800;color:#f5c542'>SAJID ICT</span>"
        f"<span>{clocks}</span><span>Session: <b>{session_now()}</b> · <span class='up'>● Online</span></span></div>",
        unsafe_allow_html=True,
    )


def tiles(spot):
    items = [("XAU/USD", spot), ("DXY", "DX-Y.NYB"), ("EUR/USD", "EURUSD=X"), ("USD/JPY", "JPY=X"),
             ("US 10Y", "^TNX"), ("US 2Y", "2YY=F"), ("Gold Vol", "^GVZ")]
    cols = st.columns(len(items))
    for col, (name, sym) in zip(cols, items):
        if name == "XAU/USD":
            df = spot
            last, chg = df["close"].iloc[-1], df["close"].iloc[-1] - df["close"].iloc[0]
            hi, lo = df["high"].max(), df["low"].min()
        else:
            t = tile(sym)
            if t is None:
                col.markdown(f"<div class='tile'><div class='n'>{name}</div><div class='v'>—</div></div>",
                             unsafe_allow_html=True)
                continue
            last, chg, hi, lo = t
        cls = "up" if chg >= 0 else "dn"
        col.markdown(
            f"<div class='tile'><div class='n'>{name}</div><div class='v {cls}'>{last:,.2f}</div>"
            f"<div class='s'><span class='{cls}'>{chg:+.2f}</span> · H {hi:,.2f} L {lo:,.2f}</div></div>",
            unsafe_allow_html=True,
        )


def chart(df, tf, opt, sh, sl, fv, sw, ms, lv):
    fig = go.Figure(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        increasing_line_color="#22c55e", decreasing_line_color="#ef4444", name="XAU/USD"))
    x_end = df.index[-1] + (df.index[-1] - df.index[-2]) * 15

    if opt["sessions"] and TF[tf][3] <= 60:
        days = sorted(set(df.index.date))[-4:]
        for d in days:
            base = NY.localize(datetime(d.year, d.month, d.day))
            for name, a, b, colr in [("Asia", -4, 0, "rgba(120,120,255,0.07)"),
                                      ("London", 3, 5, "rgba(255,200,0,0.07)"),
                                      ("NY AM", 8, 11, "rgba(0,200,255,0.07)"),
                                      ("SB London", 3, 4, "rgba(255,255,255,0.06)"),
                                      ("SB NY AM", 10, 11, "rgba(255,255,255,0.06)"),
                                      ("SB NY PM", 14, 15, "rgba(255,255,255,0.06)")]:
                x0, x1 = base + timedelta(hours=a), base + timedelta(hours=b)
                if x1 < df.index[0] or x0 > df.index[-1]:
                    continue
                fig.add_vrect(x0=x0, x1=x1, fillcolor=colr, line_width=0, annotation_text=name,
                              annotation_position="top left", annotation_font_size=9,
                              annotation_font_color="#8a94a8")

    if opt["sr"]:
        price = df["close"].iloc[-1]
        for p, n in lv:
            colr = "#22c55e" if p < price else "#ef4444"
            fig.add_hline(y=p, line_color=colr, line_width=2 if n >= 3 else 1,
                          line_dash="solid" if n >= 3 else "dot",
                          annotation_text=f"{'S' if p < price else 'R'} {p:,.2f} ({n})",
                          annotation_font_color=colr, annotation_font_size=10)

    if opt["fvg"]:
        for i, lo, hi, d in fv:
            colr = "rgba(34,197,94,0.18)" if d == "bull" else "rgba(239,68,68,0.18)"
            fig.add_shape(type="rect", x0=df.index[i], x1=x_end, y0=lo, y1=hi, fillcolor=colr, line_width=0)
            fig.add_annotation(x=df.index[i], y=hi, text="FVG", showarrow=False, font_size=9,
                               font_color="#cbd5e1", xanchor="left", yanchor="bottom")

    if opt["sweep"]:
        for k, lvl, d in sw:
            fig.add_annotation(x=df.index[k], y=lvl, text="$ sweep", showarrow=True, arrowhead=2,
                               ay=-25 if d == "bear" else 25, font_size=9,
                               font_color="#f5c542", arrowcolor="#f5c542")

    if opt["mss"]:
        for m, ref, d, _ in ms:
            colr = "#22c55e" if d == "bull" else "#ef4444"
            fig.add_shape(type="line", x0=df.index[max(m - 8, 0)], x1=df.index[m], y0=ref, y1=ref,
                          line=dict(color=colr, width=2, dash="dash"))
            fig.add_annotation(x=df.index[m], y=ref, text="MSS", showarrow=False, font_color=colr,
                               font_size=10, yanchor="bottom")

    show = min(len(df), opt["bars"])
    ys = df.iloc[-show:]
    pad = (ys["high"].max() - ys["low"].min()) * 0.08
    fig.update_layout(
        height=640, template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#0b0f17",
        margin=dict(l=5, r=60, t=10, b=10), xaxis_rangeslider_visible=False, dragmode="pan",
        showlegend=False, uirevision=tf,
        xaxis=dict(range=[df.index[-show], x_end], gridcolor="#151c2b"),
        yaxis=dict(side="right", range=[ys["low"].min() - pad, ys["high"].max() + pad],
                   gridcolor="#151c2b", fixedrange=False),
    )
    if TF[tf][3] < 1440:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, use_container_width=True,
                    config={"scrollZoom": True, "displaylogo": False})


# ---------------------------------------------------------------- page
c1, c2, c3 = st.columns([2, 5, 3])
tf = c1.radio("Timeframe", list(TF), index=2, horizontal=True, label_visibility="collapsed")
with c2:
    t = st.columns(6)
    opt = {
        "fvg": t[0].checkbox("FVG", True), "sweep": t[1].checkbox("Sweeps", True),
        "mss": t[2].checkbox("MSS", True), "sessions": t[3].checkbox("Sessions", True),
        "sr": t[4].checkbox("S/R", True),
    }
opt["bars"] = c3.slider("Candles on screen", 40, 400, 120, 10, label_visibility="collapsed")


@st.fragment(run_every=REFRESH_SEC)
def live():
    header()
    df, src = gold(tf)
    if df is None or len(df) < 30:
        st.error("Gold data not available right now, retrying…")
        return
    tiles(df.loc[df.index >= df.index[-1] - timedelta(days=1)])

    sh, sl = swings(df)
    fv = fvgs(df)
    sw, ms = sweeps_mss(df, sh, sl)
    lv = sr_levels(df, sh, sl)

    left, right = st.columns([7, 3])
    with left:
        st.caption(f"XAU/USD · {tf} · {src} · updated {datetime.now(NY).strftime('%H:%M:%S')} ET "
                   f"· scroll to zoom, drag to move")
        chart(df, tf, opt, sh, sl, fv, sw, ms, lv)

    with right:
        rows, total = "", 0
        for t_ in ["1W", "1D", "4h", "1h", "15m", "5m"]:
            try:
                b, s = bias(gold(t_)[0])
            except Exception:
                b, s = "—", 0
            total += s
            cls = "up" if s > 0 else "dn"
            rows += f"<div>{t_}: <span class='{cls}'>{b}</span></div>"
        tilt = "BULLISH" if total > 0 else "BEARISH"
        st.markdown(f"<div class='box'><div class='h'>SIGNALS · BIAS</div>{rows}"
                    f"<div style='margin-top:6px'>Overall tilt: <b class='{'up' if total > 0 else 'dn'}'>"
                    f"{tilt} ({total:+d})</b></div></div>", unsafe_allow_html=True)

        price = df["close"].iloc[-1]
        lvl = "".join(f"<div>{'Support' if p < price else 'Resistance'} {p:,.2f} "
                      f"<span class='s'>({p - price:+.1f})</span></div>" for p, _ in lv[:6])
        st.markdown(f"<div class='box'><div class='h'>KEY LEVELS</div>{lvl or 'none'}</div>",
                    unsafe_allow_html=True)

        last_sw = sw[-1] if sw else None
        last_ms = ms[-1] if ms else None
        ev = (f"<div>Liquidity sweep: {'yes, ' + last_sw[2] if last_sw else 'no'}</div>"
              f"<div>MSS: {'yes, ' + last_ms[2] if last_ms else 'no'}</div>"
              f"<div>Open FVGs: {len(fv)}</div><div>Session: {session_now()}</div>")
        st.markdown(f"<div class='box'><div class='h'>EVIDENCE</div>{ev}</div>", unsafe_allow_html=True)

        sig = make_signal(df, ms, fv, tf)
        if sig:
            cls = "dn" if sig["dir"] == "SELL" else "up"
            tp = "".join(f"<div>TP{i + 1}: {v:,.2f} ({i + 1}R)</div>" for i, v in enumerate(sig["tps"]))
            st.markdown(
                f"<div class='box'><div class='h'>SIGNAL</div>"
                f"<div class='{cls}' style='font-size:18px;font-weight:800'>{sig['dir']} XAUUSD</div>"
                f"<div>{sig['tf']} · {sig['time']}</div><hr style='border-color:#1f2a3d'>"
                f"<div>Entry: {sig['entry']:,.2f}</div><div>Stop loss: {sig['sl']:,.2f}</div>{tp}"
                f"<div class='s'>Sweep → MSS → FVG. You decide.</div></div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='box'><div class='h'>SIGNAL</div>No validated setup — waiting for "
                        "liquidity sweep, structure shift and FVG.</div>", unsafe_allow_html=True)


live()
