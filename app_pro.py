"""SAJID ICT PRO - live gold dashboard with macro tiles, news and calendar (Streamlit)."""
import base64
import io
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
import pandas as pd
import plotly.graph_objects as go
import pytz
import streamlit as st
import yfinance as yf

try:
    import dukascopy_python as dk
except Exception:  # library missing -> fall back to yfinance
    dk = None

_HERE = os.path.dirname(os.path.abspath(__file__))
LOGO = next((os.path.join(_HERE, f) for f in ["logo.png", "logo.jpg", "logo.jpeg", "logo.PNG", "logo.JPG", "logo.JPEG"]
             if os.path.exists(os.path.join(_HERE, f))), None)
st.set_page_config(page_title="SAJID ICT PRO", page_icon=LOGO or "🟡", layout="wide",
                   initial_sidebar_state="collapsed")


def logo_html(size=34):
    if not LOGO:
        return ""
    try:
        with open(LOGO, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        mime = "png" if LOGO.lower().endswith("png") else "jpeg"
        return (f"<img src='data:image/{mime};base64,{b64}' style='width:{size}px;height:{size}px;"
                f"border-radius:50%;object-fit:cover;vertical-align:middle;margin-right:8px;"
                f"border:2px solid #f5c542'>")
    except Exception:
        return ""
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SAJID-ICT"}

NY = pytz.timezone("America/New_York")
REFRESH_SEC = 10

st.markdown(
    """
    <style>
    .stApp {background:#0b0f17;color:#e6e9ef;}
    html, body, .stApp, .stMarkdown, p, label {font-size:13px !important;}
    .block-container {padding-top:3rem;padding-bottom:0.3rem;padding-left:0.8rem;padding-right:0.8rem;max-width:100%;}
    header[data-testid="stHeader"] {height:2.4rem;background:#0b0f17;}
    div[data-testid="stVerticalBlock"] {gap:0.35rem;}
    div[data-testid="stHorizontalBlock"] {gap:0.35rem;}
    div[data-testid="stCaptionContainer"] p {font-size:11px !important;margin:0;}
    div[data-testid="stCheckbox"] label p, div[data-testid="stRadio"] label p {font-size:12px !important;}
    div[data-testid="stSlider"] {padding-top:0;margin-top:-6px;}
    button[kind="segmented_control"], button[kind="segmented_controlActive"] {padding:2px 10px !important;min-height:26px !important;font-size:12px !important;}
    .tile {background:#121826;border:1px solid #1f2a3d;border-radius:6px;padding:4px 8px;line-height:1.25;}
    .tile .n {font-size:10px;color:#8a94a8;}
    .tile .v {font-size:14px;font-weight:700;}
    .tile .s {font-size:9px;color:#6b7488;}
    .up {color:#22c55e;} .dn {color:#ef4444;}
    .box {background:#121826;border:1px solid #1f2a3d;border-radius:6px;padding:7px 9px;margin-bottom:5px;font-size:12px;line-height:1.35;}
    .box table td {padding:1px 2px;}
    .h {font-size:10px;color:#8a94a8;letter-spacing:1px;margin-bottom:3px;}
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


INSTR = {"XAU": ("XAU/USD", "GC=F", "Gold"), "XAG": ("XAG/USD", "SI=F", "Silver")}


DK_UNIT = {"1m": (1, "MINUTE"), "5m": (5, "MINUTE"), "15m": (15, "MINUTE"), "30m": (30, "MINUTE"),
           "1h": (1, "HOUR"), "4h": (4, "HOUR"), "1D": (1, "DAY"), "1W": (1, "WEEK")}
LAST_ERR = {}


def _from_dukascopy(tf, inst="XAU"):
    """Dukascopy spot. Tries the old (compat) API first, then the new v2 API."""
    name, _, days, _ = TF[tf]
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    pair = INSTR[inst][0]
    try:
        import dukascopy_python.compat as dkc
        df = dkc.fetch(pair, getattr(dkc, name), dkc.OFFER_SIDE_BID, start, end)
        return _clean(df)
    except Exception as e1:
        err1 = e1
    try:
        n, unit = DK_UNIT[tf]
        if unit in ("DAY", "WEEK") and not hasattr(dk.TimeUnit, unit):
            n, unit = (24 if unit == "DAY" else 168), "HOUR"
        candles = dk.fetch_candles(instrument=pair, interval=n, time_unit=getattr(dk.TimeUnit, unit),
                                   offer_side=dk.OfferSide.BID, start=start, end=end)
        df = dk.to_dataframe(candles) if hasattr(dk, "to_dataframe") else pd.DataFrame(candles)
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")
        return _clean(df)
    except Exception as e2:
        if hasattr(dk, name):  # very old API: top-level constants
            df = dk.fetch(pair, getattr(dk, name), dk.OFFER_SIDE_BID, start, end)
            return _clean(df)
        raise RuntimeError(f"compat: {err1} | v2: {e2}")


KRAKEN_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1D": 1440, "1W": 10080}


def _from_kraken_paxg(tf):
    """PAXG (1 token = 1 oz gold) from Kraken's free public API: real-time, follows spot gold closely."""
    r = requests.get("https://api.kraken.com/0/public/OHLC",
                     params={"pair": "PAXGUSD", "interval": KRAKEN_MIN[tf]}, headers=UA, timeout=10).json()
    if r.get("error"):
        raise RuntimeError(r["error"])
    key = [k for k in r["result"] if k != "last"][0]
    df = pd.DataFrame(r["result"][key], columns=["t", "open", "high", "low", "close", "vwap", "volume", "count"])
    df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].astype(float)
    df.index = pd.to_datetime(df["t"].astype(int), unit="s", utc=True)
    return _clean(df)


def _from_yahoo(tf, inst="XAU"):
    _, yint, days, _ = TF[tf]
    period = f"{min(days, 59)}d" if yint in ("1m", "5m", "15m", "30m") else f"{min(days, 700)}d"
    if yint == "1m":
        period = "5d"
    df = yf.download(INSTR[inst][1], period=period, interval=yint, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _clean(df)
    if tf == "4h":
        df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return df


@st.cache_data(ttl=REFRESH_SEC, show_spinner=False)
def gold(tf, inst="XAU"):
    """Freshest available price: Dukascopy spot -> Kraken PAXG (gold, live) -> Yahoo futures (delayed)."""
    if dk is not None:
        try:
            df = _from_dukascopy(tf, inst)
            if len(df) > 20 and (datetime.now(timezone.utc) - df.index[-1]).total_seconds() < 3 * 3600:
                return df, "Dukascopy spot (live)"
            LAST_ERR["dukascopy"] = f"stale or short data ({len(df)} bars)"
        except Exception as e:
            LAST_ERR["dukascopy"] = str(e)[:160]
    if inst == "XAU":
        try:
            df = _from_kraken_paxg(tf)
            if len(df) > 20:
                return df, "PAXG gold token · Kraken (live)"
        except Exception as e:
            LAST_ERR["kraken"] = str(e)[:160]
    return _from_yahoo(tf, inst), f"{INSTR[inst][2]} futures {INSTR[inst][1]} (delayed)"


@st.cache_data(ttl=30, show_spinner=False)
def tile(sym):
    """Yahoo quote: last, change, day high, day low, time."""
    try:
        d = yf.Ticker(sym).history(period="5d", interval="1d")
        last, prev = float(d["Close"].iloc[-1]), float(d["Close"].iloc[-2])
        try:
            m = yf.Ticker(sym).history(period="1d", interval="1m")
            if len(m):
                last = float(m["Close"].iloc[-1])
        except Exception:
            pass
        return last, last - prev, float(d["High"].iloc[-1]), float(d["Low"].iloc[-1]), datetime.now(NY)
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def fred(series):
    """Free FRED daily series (no key): last, change, date."""
    try:
        r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}", headers=UA, timeout=15)
        df = pd.read_csv(io.StringIO(r.text))
        df.iloc[:, 1] = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        df = df.dropna()
        last, prev = float(df.iloc[-1, 1]), float(df.iloc[-2, 1])
        return last, last - prev, max(last, prev), min(last, prev), pd.to_datetime(df.iloc[-1, 0])
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def calendar():
    """Forex Factory weekly calendar (free JSON feed)."""
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers=UA, timeout=15)
        df = pd.DataFrame(r.json())
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(NY)
        return df
    except Exception:
        return None


NEWS_FEEDS = {
    "Google News · Gold": "https://news.google.com/rss/search?q=gold+price+OR+XAUUSD&hl=en-US&gl=US&ceid=US:en",
    "Google News · Trump/Fed": "https://news.google.com/rss/search?q=Trump+OR+%22Federal+Reserve%22+OR+tariffs&hl=en-US&gl=US&ceid=US:en",
    "FXStreet": "https://www.fxstreet.com/rss/news",
    "Investing.com": "https://www.investing.com/rss/news_11.rss",
}


@st.cache_data(ttl=300, show_spinner=False)
def headlines():
    items, ok = [], 0
    for src, url in NEWS_FEEDS.items():
        try:
            r = requests.get(url, headers=UA, timeout=10)
            root = ET.fromstring(r.content)
            n = 0
            for it in root.iter("item"):
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                pub = pd.to_datetime(it.findtext("pubDate"), utc=True, errors="coerce")
                if title:
                    items.append({"src": src, "title": title, "link": link, "time": pub})
                    n += 1
                if n >= 15:
                    break
            ok += 1 if n else 0
        except Exception:
            pass
    df = pd.DataFrame(items)
    if len(df):
        df = df.dropna(subset=["time"]).drop_duplicates("title").sort_values("time", ascending=False)
    return df, ok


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


def sweeps_mss(df, sh, sl, keep_sw=8, keep_ms=6):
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
    return sorted(sweeps)[-keep_sw:], sorted(set(mss))[-keep_ms:]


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


def make_signal(df, mss, fv, tf, ctx):
    """Sweep -> MSS -> displacement FVG -> price retraces INTO the FVG -> entry."""
    if not mss:
        return None
    m, ref, d, sweep_i = mss[-1]
    if len(df) - m > 16:
        return None
    zone = [f for f in fv if f[3] == d and f[0] >= sweep_i]
    if not zone:
        return None
    i, lo, hi, _ = zone[-1]
    after = df.iloc[i + 2:]
    if len(after) == 0:
        return None
    if d == "bull" and after["low"].min() > hi:
        return None  # no retracement into FVG yet
    if d == "bear" and after["high"].max() < lo:
        return None
    entry = (lo + hi) / 2
    if d == "bear":
        sl = df["high"].values[sweep_i] + df["close"].iloc[-1] * 0.00015
        r = sl - entry
        tps = [entry - r * k for k in (1, 2, 3, 4)]
    else:
        sl = df["low"].values[sweep_i] - df["close"].iloc[-1] * 0.00015
        r = entry - sl
        tps = [entry + r * k for k in (1, 2, 3, 4)]
    if r <= 0:
        return None
    want = 1 if d == "bull" else -1
    reasons, score = ["Liquidity sweep", "Market structure shift", "Retrace into FVG"], 0
    if ctx["htf"] * want > 0:
        score += 1
        reasons.append("Higher timeframe agrees")
    if ctx["macro"] * want > 0:
        score += 1
        reasons.append("DXY / yields agree")
    if ctx["session"] in ("London", "New York"):
        score += 1
        reasons.append(f"{ctx['session']} session")
    if ctx["near_major"]:
        score += 1
        reasons.append("At major S/R")
    grade = {4: "A+", 3: "A", 2: "B"}.get(score, "C")
    return {"dir": "SELL" if d == "bear" else "BUY", "tf": tf, "entry": entry, "sl": sl, "tps": tps,
            "time": df.index[m].strftime("%b %d, %Y %I:%M %p ET"), "grade": grade, "reasons": reasons}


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
        height=520, template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#0b0f17",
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



@st.cache_data(ttl=600, show_spinner=False)
def change_5d(sym):
    try:
        d = yf.Ticker(sym).history(period="15d", interval="1d")["Close"].dropna()
        return float(d.iloc[-1] - d.iloc[-6])
    except Exception:
        return None


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def bar(label, v):
    v = int(max(0, min(100, v)))
    return (f"<div style='display:flex;align-items:center;gap:8px;font-size:13px'>"
            f"<span style='width:190px;color:#8a94a8'>{label}</span>"
            f"<span style='flex:1;background:#1f2a3d;height:6px;border-radius:3px'>"
            f"<span style='display:block;width:{v}%;height:6px;background:#e3b341;border-radius:3px'></span></span>"
            f"<span style='width:30px;text-align:right;color:#8a94a8'>{v}</span></div>")


def setup_card(df, tf, sig, sw, ms, fv, lv, pdh, q, mscore):
    price = df["close"].iloc[-1]
    sym = INSTR[INST][0].replace("/", "")
    last_ms = ms[-1] if ms else None
    d = (sig["dir"] if sig else ("BUY" if last_ms and last_ms[2] == "bull" else "SELL" if last_ms else None))
    want = 1 if d == "BUY" else -1

    # higher timeframes
    hb = {}
    for t_ in ["1D", "4h", "1h"]:
        try:
            hb[t_] = bias(gold(t_, INST)[0])[1]
        except Exception:
            hb[t_] = 0
    htf_txt = ", ".join(f"{k} {'bullish' if v > 0 else 'bearish'}" for k, v in hb.items())
    htf_score = 100 * sum(1 for v in hb.values() if v * want > 0) / 3 if d else 50

    # market structure
    if last_ms:
        m, ref, dd, si = last_ms
        leg_lo, leg_hi = df["low"].values[si:m + 1].min(), df["high"].values[si:m + 1].max()
        ms_txt = (f"{tf} {'BOS/MSS up' if dd == 'bull' else 'BOS/MSS down'} through {ref:,.2f}; "
                  f"leg {leg_lo:,.2f}–{leg_hi:,.2f}; {len(df) - 1 - m} bars ago. Higher timeframes: {htf_txt}.")
        ms_score = 100 if (dd == "bull") == (want > 0) else 30
    else:
        leg_lo = leg_hi = None
        ms_txt = f"No fresh structure shift on {tf}. Higher timeframes: {htf_txt}."
        ms_score = 20

    # liquidity
    last_sw = sw[-1] if sw else None
    targets = []
    if len(pdh) > 2:
        targets.append(("PDH", pdh["high"].iloc[-2]))
        targets.append(("PDL", pdh["low"].iloc[-2]))
    for p, n in lv:
        targets.append((f"{'S' if p < price else 'R'}({n})", p))
    if d:
        ahead = sorted([x for x in targets if (x[1] > price if want > 0 else x[1] < price)],
                       key=lambda x: abs(x[1] - price))[:3]
    else:
        ahead = []
    if last_sw and len(df) - last_sw[0] < 40:
        liq_txt = (f"{'Sell-side' if last_sw[2] == 'bull' else 'Buy-side'} liquidity swept at {last_sw[1]:,.2f} "
                   f"({len(df) - 1 - last_sw[0]} bars ago).")
        liq_score = 100 if (last_sw[2] == "bull") == (want > 0) else 40
    else:
        liq_txt = "No recent liquidity sweep (would be continuation, not your reversal model)."
        liq_score = 20
    if ahead:
        liq_txt += " Targets rest at " + ", ".join(f"{n} {v:,.2f}" for n, v in ahead) + "."

    # technical confirmation
    a = atr(df)
    a_now = float(a.iloc[-1])
    a_pct = int((a.dropna() < a_now).mean() * 100)
    h4 = gold("4h", INST)[0].iloc[-20:]
    rng_hi, rng_lo = h4["high"].max(), h4["low"].min()
    pos = (price - rng_lo) / (rng_hi - rng_lo) * 100 if rng_hi > rng_lo else 50
    zone_txt, fvg_score = "no open FVG in direction", 20
    zones = [f for f in fv if d and f[3] == ("bull" if want > 0 else "bear")]
    if zones:
        _, zlo, zhi, _ = zones[-1]
        inside = zlo <= price <= zhi
        zone_txt = f"Entry zone FVG {zlo:,.2f}–{zhi:,.2f}{' (price inside now)' if inside else ''}"
        fvg_score = 100 if inside else 60
    ret_txt = ""
    if leg_lo is not None and leg_hi > leg_lo:
        ret = (leg_hi - price) / (leg_hi - leg_lo) * 100 if want > 0 else (price - leg_lo) / (leg_hi - leg_lo) * 100
        ret_txt = f"; {ret:.0f}% retracement of the leg"
    today = df.loc[df.index.date == df.index[-1].date()]
    mean_px = ((today["high"] + today["low"] + today["close"]) / 3).mean() if len(today) else price
    disp = float((df["close"] - df["open"]).abs().iloc[-20:].max() / a_now) if a_now else 0
    mom_score = min(100, disp * 40)
    pd_ok = (pos < 50) if want > 0 else (pos > 50)
    tech_txt = (f"{zone_txt}; price in the {'discount' if pos < 50 else 'premium'} half of the 4h range ({pos:.0f}%)"
                f"{ret_txt}; {'below' if price < mean_px else 'above'} today's average price {mean_px:,.2f}; "
                f"ATR {a_now:.2f} ({a_pct}th percentile); strongest recent candle {disp:.1f}× ATR.")

    # fundamental context
    parts, fund_score = [], 50
    dxy5, tnx5, ry = change_5d("DX-Y.NYB"), change_5d("^TNX"), q.get("10Y real yield")
    if dxy5 is not None:
        parts.append(f"DXY {dxy5:+.2f} over 5 sessions")
    if tnx5 is not None:
        parts.append(f"US 10Y yield {tnx5 * 100:+.0f} bp over 5 sessions")
    if ry:
        parts.append(f"10Y real yield {ry[0]:.2f}% ({ry[1] * 100:+.0f} bp last day)")
    gv = q.get("Gold Vol (GVZ)")
    if gv:
        parts.append(f"gold volatility GVZ {gv[0]:.1f}")
    if d:
        fund_score = 50 + 25 * mscore * want
    fund_txt = "; ".join(parts) + f". Macro read for gold: {'supportive' if mscore > 0 else 'headwind' if mscore < 0 else 'neutral'}."

    scores = {"Higher-timeframe bias": htf_score, "Market-structure alignment": ms_score,
              "Liquidity confirmation": liq_score, "FVG confluence": fvg_score,
              "Momentum / displacement": mom_score, "Premium / discount": 100 if pd_ok else 30,
              "Fundamental (DXY / yields)": fund_score}
    quality = int(np.mean(list(scores.values())))
    tier = "A+" if quality >= 75 else "A" if quality >= 60 else "B" if quality >= 45 else "C"

    # header + trade levels
    if sig:
        cls = "#ef4444" if sig["dir"] == "SELL" else "#22c55e"
        r = abs(sig["entry"] - sig["sl"])
        cols = [("ENTRY", f"{sig['entry']:,.2f}", "#e6e9ef", f"{tf}"),
                ("STOP LOSS", f"{sig['sl']:,.2f}", "#ef4444", f"{sig['sl'] - sig['entry']:+.2f}")]
        cols += [(f"TP{i + 1}", f"{v:,.2f}", "#22c55e", f"{i + 1}R") for i, v in enumerate(sig["tps"])]
        lv_html = "".join(
            f"<div style='min-width:110px'><div class='s'>{a_}</div><div style='font-weight:700;color:{c_}'>{b_}</div>"
            f"<div class='s'>{s_}</div></div>" for a_, b_, c_, s_ in cols)
        top = (f"<div style='display:flex;align-items:center;gap:10px'>"
               f"<span style='background:{cls};color:#111;font-weight:800;padding:2px 10px;border-radius:4px'>{sig['dir']}</span>"
               f"<b>{sym} · {tf}</b><span class='s'>{sig['time']}</span></div>"
               f"<div style='display:flex;gap:18px;flex-wrap:wrap;margin:8px 0'>{lv_html}</div>"
               f"<div><b style='color:#22c55e'>Tier {tier}</b> · Quality {quality}/100 · "
               f"Risk:Reward up to 1:4 · {', '.join(sig['reasons'])}</div>")
    else:
        lean = f"leaning {'BUY' if want > 0 else 'SELL'}" if d else "no direction yet"
        top = (f"<div style='display:flex;align-items:center;gap:10px'>"
               f"<span style='background:#334155;color:#e6e9ef;font-weight:800;padding:4px 14px;border-radius:4px'>WAIT</span>"
               f"<b>{sym} · {tf}</b><span class='s'>{lean}</span></div>"
               f"<div style='margin-top:6px'>No validated setup — waiting for sweep → MSS → FVG → retracement. "
               f"Current quality {quality}/100 (Tier {tier}).</div>")

    sec = lambda h, body: (f"<div class='h' style='margin-top:10px;margin-bottom:2px'>{h}</div>"
                           f"<div style='font-size:14px'>{body}</div>")
    html = (top + sec("MARKET STRUCTURE", ms_txt) + sec("LIQUIDITY", liq_txt)
            + sec("TECHNICAL CONFIRMATION", tech_txt) + sec("FUNDAMENTAL CONTEXT", fund_txt))
    items = list(scores.items())
    half = (len(items) + 1) // 2
    bars = (f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:4px 24px'>"
            f"<div>{''.join(bar(k, v) for k, v in items[:half])}</div>"
            f"<div>{''.join(bar(k, v) for k, v in items[half:])}</div></div>")
    html += sec("SCORE FACTORS", bars)
    st.markdown(f"<div class='box' style='margin-top:8px'>{html}</div>", unsafe_allow_html=True)



def all_fvgs(df):
    out = []
    h, l = df["high"].values, df["low"].values
    for i in range(2, len(df)):
        if l[i] > h[i - 2]:
            out.append((i - 1, h[i - 2], l[i], "bull"))
        elif h[i] < l[i - 2]:
            out.append((i - 1, h[i], l[i - 2], "bear"))
    return out


@st.cache_data(ttl=60, show_spinner=False)
def signal_history(tf, inst):
    """Re-runs the model (sweep -> MSS -> FVG -> retrace) over past bars and tracks each trade's result."""
    df = gold(tf, inst)[0]
    if len(df) < 80:
        return []
    sh, sl = swings(df)
    _, ms = sweeps_mss(df, sh, sl, keep_sw=500, keep_ms=500)
    fv = all_fvgs(df)
    a = atr(df).values
    ema = df["close"].ewm(span=50).mean().values
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    rows, used = [], set()
    for m, ref, d, si in ms:
        z = [f for f in fv if f[3] == d and si <= f[0] <= m + 3]
        if not z:
            continue
        i, lo, hi, _ = z[-1]
        if i in used:
            continue
        e_i = None
        for k in range(i + 2, min(i + 30, len(df))):
            if (d == "bull" and l[k] <= hi) or (d == "bear" and h[k] >= lo):
                e_i = k
                break
        if e_i is None:
            continue
        used.add(i)
        entry = (lo + hi) / 2
        buf = c[e_i] * 0.00015
        stop = h[si] + buf if d == "bear" else l[si] - buf
        r = abs(entry - stop)
        if r <= 0:
            continue
        sgn = 1 if d == "bull" else -1
        tps = [entry + sgn * r * x for x in (1, 2, 3)]
        status, best = "Active", 0
        for k in range(e_i, len(df)):
            if (d == "bull" and l[k] <= stop) or (d == "bear" and h[k] >= stop):
                status = "Stopped" if best == 0 else f"TP{best} then stop"
                break
            for n, tp in enumerate(tps, 1):
                if (d == "bull" and h[k] >= tp) or (d == "bear" and l[k] <= tp):
                    best = max(best, n)
            if best == 3:
                status = "TP3 hit"
                break
        else:
            if best:
                status = f"TP{best} hit · active"
        with_trend = (c[e_i] > ema[e_i]) == (d == "bull")
        score = 40 + (20 if with_trend else 0)
        score += 20 if a[e_i] and abs(c[m] - ref) / a[e_i] > 0.3 else 0
        score += 20 if (d == "bull" and l[e_i] <= entry) or (d == "bear" and h[e_i] >= entry) else 0
        tier = "A+" if score >= 80 else "A" if score >= 60 else "B"
        rows.append({
            "Time (ET)": df.index[e_i].strftime("%d %b %H:%M"), "TF": tf,
            "Side": "BUY" if d == "bull" else "SELL",
            "Setup": "continuation" if with_trend else "reversal",
            "Entry": round(entry, 2), "Stop": round(stop, 2),
            "TP1": round(tps[0], 2), "TP2": round(tps[1], 2), "TP3": round(tps[2], 2),
            "R:R": 3.0, "Tier · Score": f"{tier} · {score}", "Result": status, "_t": df.index[e_i],
        })
    return rows


def history_section():
    st.markdown(f"<div class='h' style='margin-top:10px'>{INSTR[INST][0].replace('/', '')} SIGNALS</div>",
                unsafe_allow_html=True)
    rows = []
    for t_ in ["5m", "15m", "1h", "4h"]:
        try:
            rows += signal_history(t_, INST)
        except Exception:
            pass
    f = st.radio("Filter", ["All", "BUY", "SELL", "Active", "Completed", "Tier A+"], horizontal=True,
                 key="sigfilter", label_visibility="collapsed")
    if not rows:
        st.info("No signals found in the recent data yet.")
        return
    df = pd.DataFrame(rows).sort_values("_t", ascending=False)
    if f in ("BUY", "SELL"):
        df = df[df["Side"] == f]
    elif f == "Active":
        df = df[df["Result"].str.contains("Active|active")]
    elif f == "Completed":
        df = df[~df["Result"].str.contains("Active|active")]
    elif f == "Tier A+":
        df = df[df["Tier · Score"].str.startswith("A+")]
    done = pd.DataFrame(rows)
    done = done[~done["Result"].str.contains("Active|active")]
    if len(done):
        won = done["Result"].str.startswith("TP").sum()
        st.caption(f"Recent history on this data: {len(done)} closed · {won} reached at least TP1 · "
                   f"{len(done) - won} stopped. For reference only, not a promise.")
    st.dataframe(df.drop(columns=["_t"]).head(40), hide_index=True, use_container_width=True, height=320)

# ---------------------------------------------------------------- page


FEEDS = {"ok": 0, "all": 0}


def _feed(ok):
    FEEDS["all"] += 1
    FEEDS["ok"] += 1 if ok else 0


def header(spot_price):
    now = datetime.now(timezone.utc)
    hr = datetime.now(NY).hour
    act = {"Tokyo": hr >= 19 or hr < 4, "London": 3 <= hr < 12, "New York": 8 <= hr < 17}
    clocks = ""
    for n, z in [("Tokyo", "Asia/Tokyo"), ("London", "Europe/London"), ("New York", "America/New_York")]:
        style = "color:#f5c542;font-weight:700" if act[n] else "color:#6b7488"
        clocks += (f"<span style='{style};margin-right:14px'>{n} "
                   f"{now.astimezone(pytz.timezone(z)).strftime('%H:%M:%S')}</span>")
    open_now = " / ".join(k for k, v in act.items() if v) or "Closed"
    nxt = {"Asia": "London 03:00 ET", "London": "New York 08:00 ET", "New York": "Asia 20:00 ET",
           "Between sessions": "Asia 20:00 ET"}[session_now()]
    st.markdown(
        f"<div class='box' style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap'>"
        f"<span style='font-size:15px;font-weight:800;color:#f5c542'>{logo_html(24)}SAJID ICT PRO "
        f"<span style='color:#e6e9ef;font-size:14px'>{spot_price:,.2f}</span></span>"
        f"<span>{clocks}</span>"
        f"<span>GOLD OPEN · {open_now} · next: {nxt}</span>"
        f"<span class='up'>● Online {FEEDS['ok']}/{FEEDS['all']} feeds</span></div>",
        unsafe_allow_html=True,
    )


def draw_tile(col, name, val, chg, hi, lo, src, when, live=True, dec=2, pct=False):
    if val is None:
        col.markdown(f"<div class='tile'><div class='n'>{name}</div><div class='v'>—</div>"
                     f"<div class='s'>{src} · no data</div></div>", unsafe_allow_html=True)
        return
    cls = "up" if chg >= 0 else "dn"
    tag = ("<span style='color:#22c55e;font-size:9px'>● LIVE</span>" if live
           else "<span style='color:#f59e0b;font-size:9px'>● DELAYED</span>")
    unit = "%" if pct else ""
    col.markdown(
        f"<div class='tile'><div class='n'>{name} {tag}</div>"
        f"<div class='v {cls}'>{val:,.{dec}f}{unit}</div>"
        f"<div class='s'><span class='{cls}'>{chg:+.{dec}f}</span> · H {hi:,.{dec}f} L {lo:,.{dec}f}</div>"
        f"<div class='s'>{src} · {when}</div></div>",
        unsafe_allow_html=True,
    )


def tiles_row(spot, src):
    """Two rows of live tiles. Returns macro readings used by the bias engine."""
    day = spot.loc[spot.index >= spot.index[-1] - timedelta(days=1)]
    t = datetime.now(NY).strftime("%H:%M")
    cols = list(st.columns(5)) + list(st.columns(5))
    draw_tile(cols[0], INSTR[INST][0] + " spot", day["close"].iloc[-1], day["close"].iloc[-1] - day["open"].iloc[0],
              day["high"].max(), day["low"].min(), src.split(" (")[0], t, live="live" in src)
    _feed(True)
    specs = [(("Silver" if INST == "XAU" else "Gold") + " futures", "SI=F" if INST == "XAU" else "GC=F", "Yahoo/CME", False, 3 if INST == "XAU" else 2, "y"), ("PAXG 24/7", "PAXG-USD", "Yahoo/crypto", True, 2, "y"),
             ("DXY", "DX-Y.NYB", "Yahoo/ICE", False, 3, "y"), ("EUR/USD", "EURUSD=X", "Yahoo FX", True, 5, "y"),
             ("USD/JPY", "JPY=X", "Yahoo FX", True, 3, "y"), ("US 10Y", "^TNX", "Yahoo/Cboe", False, 3, "y"),
             ("US 2Y", "DGS2", "FRED", False, 2, "f"), ("10Y real yield", "DFII10", "FRED", False, 2, "f"),
             ("Gold Vol (GVZ)", "^GVZ", "Yahoo/Cboe", False, 2, "y")]
    q = {}
    for col, (name, sym, src_, live, dec, kind) in zip(cols[1:], specs):
        r = tile(sym) if kind == "y" else fred(sym)
        _feed(r is not None)
        q[name] = r
        if r:
            when = r[4].strftime("%H:%M") if kind == "y" else r[4].strftime("%b %d")
            draw_tile(col, name, r[0], r[1], r[2], r[3], src_, when, live, dec, pct=name.startswith(("US", "10Y")))
        else:
            draw_tile(col, name, None, 0, 0, 0, src_, "")
    return q, None


def macro_score(q):
    """Gold usually moves opposite the dollar and real yields. +1 = gold bullish."""
    ev, s = [], 0
    for name, label in [("DXY", "US dollar (DXY)"), ("10Y real yield", "10Y real yield"), ("US 10Y", "US 10Y yield")]:
        r = q.get(name)
        if r:
            v = -1 if r[1] > 0 else 1
            s += v
            ev.append((label, f"{'rising' if r[1] > 0 else 'falling'} {r[1]:+.3f}", v))
    r = q.get("Gold Vol (GVZ)")
    if r:
        ev.append(("Gold volatility", f"{r[0]:.1f} ({'rising' if r[1] > 0 else 'falling'})", 0))
    return s, ev


def call_text(df, tf):
    b, s = bias(df)
    sh, sl = swings(df)
    sw, ms = sweeps_mss(df, sh, sl)
    if ms and len(df) - ms[-1][0] < 20:
        d = ms[-1][2]
        if (d == "bull") != (s > 0):
            return f"Reversal possible on {tf} ({'bullish' if d == 'bull' else 'bearish'} MSS)"
    return f"{'Bullish' if s > 0 else 'Bearish'} continuation expected on {tf}"


def news_section():
    st.markdown("<div class='h' style='margin-top:10px'>ECONOMIC CALENDAR · NEWS</div>", unsafe_allow_html=True)
    a, b = st.columns([5, 5])
    with a:
        cal = calendar()
        _feed(cal is not None)
        f1, f2 = st.columns(2)
        imp = f1.radio("Impact", ["High", "Medium+", "All"], index=1, horizontal=True, key="imp")
        cur = f2.radio("Currency", ["USD", "All"], horizontal=True, key="cur")
        if cal is None or not len(cal):
            st.info("Calendar not available right now.")
        else:
            c = cal.copy()
            if imp == "High":
                c = c[c["impact"] == "High"]
            elif imp == "Medium+":
                c = c[c["impact"].isin(["High", "Medium"])]
            if cur == "USD":
                c = c[c["country"] == "USD"]
            now = datetime.now(NY)
            c = c[c["date"] >= now - timedelta(hours=12)].head(25)
            show = pd.DataFrame({
                "Time (ET)": c["date"].dt.strftime("%a %d %H:%M"),
                "Cur": c["country"], "Impact": c["impact"], "Event": c["title"],
                "Forecast": c.get("forecast", ""), "Previous": c.get("previous", ""),
            })
            st.dataframe(show, hide_index=True, use_container_width=True, height=360)
    with b:
        news, ok = headlines()
        FEEDS["all"] += len(NEWS_FEEDS)
        FEEDS["ok"] += ok
        if news is None or not len(news):
            st.info("Headlines not available right now.")
        else:
            html = ""
            for _, r in news.head(30).iterrows():
                ago = r["time"].tz_convert(NY).strftime("%d %b %H:%M")
                hot = any(k in r["title"].lower() for k in ["trump", "fed", "powell", "cpi", "tariff", "nfp", "war"])
                colr = "#f5c542" if hot else "#e6e9ef"
                html += (f"<div style='padding:4px 0;border-bottom:1px solid #1f2a3d'>"
                         f"<span class='s'>{ago} · {r['src']}</span><br>"
                         f"<a href='{r['link']}' target='_blank' style='color:{colr};text-decoration:none'>"
                         f"{r['title']}</a></div>")
            st.markdown(f"<div class='box' style='height:400px;overflow-y:auto'>{html}</div>",
                        unsafe_allow_html=True)


# ---------------------------------------------------------------- page
def pick(where, label, options, default, key):
    """Compact pill buttons when available, radio otherwise."""
    if hasattr(where, "segmented_control"):
        v = where.segmented_control(label, options, default=default, key=key, label_visibility="collapsed")
        return v or default
    return where.radio(label, options, index=options.index(default), horizontal=True, key=key,
                       label_visibility="collapsed")


i1, i2, i3, i4 = st.columns([2.2, 4.6, 3.6, 1.6])
INST = "XAG" if pick(i1, "Market", ["Gold", "Silver"], "Gold", "mkt") == "Silver" else "XAU"
tf = pick(i2, "Timeframe", list(TF), "15m", "tf")
with i3:
    t = st.columns(5)
    opt = {
        "fvg": t[0].checkbox("FVG", True), "sweep": t[1].checkbox("Sweep", True),
        "mss": t[2].checkbox("MSS", True), "sessions": t[3].checkbox("Sess", True),
        "sr": t[4].checkbox("S/R", True),
    }
opt["bars"] = i4.slider("Candles", 40, 500, 200, 10, label_visibility="collapsed")


@st.fragment(run_every=REFRESH_SEC)
def live():
    FEEDS["ok"], FEEDS["all"] = 0, 0
    df, src = gold(tf, INST)
    if df is None or len(df) < 30:
        st.error("Price data not available right now, retrying…")
        return
    head = st.container()
    q, _ = tiles_row(df, src)

    sh, sl = swings(df)
    fv = fvgs(df)
    sw, ms = sweeps_mss(df, sh, sl)
    lv = sr_levels(df, sh, sl)
    price = df["close"].iloc[-1]

    left, right = st.columns([7, 3])
    with left:
        if "delayed" in src and LAST_ERR:
            st.caption("Live source issue: " + " · ".join(f"{k}: {v}" for k, v in LAST_ERR.items()))
        st.caption(f"{INSTR[INST][0]} · {tf} · {src} · updated {datetime.now(NY).strftime('%H:%M:%S')} ET "
                   f"· scroll to zoom, drag to move")
        chart(df, tf, opt, sh, sl, fv, sw, ms, lv)

    with right:
        rows, total, htf = "", 0, 0
        for t_ in ["1W", "1D", "4h", "1h", "30m", "15m", "5m", "1m"]:
            try:
                b, s = bias(gold(t_, INST)[0])
            except Exception:
                b, s = "—", 0
            total += s
            if t_ in ("1D", "4h"):
                htf += s
            cls = "up" if s > 0 else "dn"
            rows += f"<span style='margin-right:10px'>{t_} <span class='{cls}'>{b.split()[0]}</span></span>"
        mscore, ev = macro_score(q)
        bull = total + mscore * 2
        tilt = "BULLISH" if bull > 0 else "BEARISH"
        tcls = "up" if bull > 0 else "dn"

        calls = []
        for t_ in ["1W", "1D", "4h", "1h", "30m", "15m", "5m", "1m"]:
            try:
                txt = call_text(gold(t_, INST)[0], t_)
                arrow = "<span class='up'>▲</span>" if "Bullish" in txt or "bullish MSS" in txt else "<span class='dn'>▼</span>"
                calls.append(f"{arrow} {txt}")
            except Exception:
                pass
        st.markdown(
            f"<div class='box'><div class='h'>SIGNALS</div><div>{rows}</div>"
            f"<div style='margin-top:6px'>" + "".join(f"<div>{c}</div>" for c in calls) + "</div></div>",
            unsafe_allow_html=True)

        near_major = any(n >= 5 and abs(p - price) < price * 0.002 for p, n in lv)
        lvl = "".join(
            f"<tr><td>{'Support' if p < price else 'Resistance'} ({n} touches)</td>"
            f"<td style='text-align:right'>{p:,.2f}</td><td style='text-align:right' class='s'>{p - price:+.1f}</td></tr>"
            for p, n in lv[:6])
        pdh = gold("1D", INST)[0]
        extra = ""
        if len(pdh) > 2:
            for lab, v in [("Prev day high", pdh["high"].iloc[-2]), ("Prev day low", pdh["low"].iloc[-2])]:
                extra += (f"<tr><td>{lab}</td><td style='text-align:right'>{v:,.2f}</td>"
                          f"<td style='text-align:right' class='s'>{v - price:+.1f}</td></tr>")
        st.markdown(
            f"<div class='box'><div class='h'>MARKET INTELLIGENCE</div>"
            f"<div>Overall tilt: <b class='{tcls}'>{tilt}</b> "
            f"<span class='s'>(charts {total:+d}, macro {mscore:+d})</span></div>"
            f"<table style='width:100%;font-size:13px;margin-top:6px'>{extra}{lvl}</table></div>",
            unsafe_allow_html=True)

        last_sw = sw[-1] if sw else None
        last_ms = ms[-1] if ms else None
        evh = "".join(
            f"<div>{lab}: <span class='{'up' if v > 0 else 'dn' if v < 0 else ''}'>{txt} "
            f"{'▲ gold' if v > 0 else '▼ gold' if v < 0 else ''}</span></div>" for lab, txt, v in ev)
        evh += (f"<div>Liquidity sweep: {'yes, ' + last_sw[2] if last_sw else 'no'}</div>"
                f"<div>MSS: {'yes, ' + last_ms[2] if last_ms else 'no'}</div>"
                f"<div>Open FVGs: {len(fv)} · Session: {session_now()}</div>")
        st.markdown(f"<div class='box'><div class='h'>EVIDENCE</div>{evh}</div>", unsafe_allow_html=True)

        ctx = {"htf": htf, "macro": mscore, "session": session_now(), "near_major": near_major}
        sig = make_signal(df, ms, fv, tf, ctx)

    try:
        setup_card(df, tf, sig, sw, ms, fv, lv, pdh, q, mscore)
    except Exception as e:
        st.caption(f"Setup analysis unavailable: {e}")

    history_section()
    news_section()
    with head:
        header(price)
    st.markdown(f"<div class='s' style='text-align:center;margin-top:8px'>New York time · "
                f"{datetime.now(NY).strftime('%Y-%m-%d %H:%M:%S')} · connected · SAJID ICT PRO v2</div>",
                unsafe_allow_html=True)


live()
