# SAJID ICT - Gold (XAU/USD) dashboard for Streamlit
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytz
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mplfinance as mpf
import streamlit as st

try:
    import dukascopy_python as duka
except Exception:
    duka = None

TITLE = "SAJID ICT"
VERSION = "v1.0"
BG, CARD, LINE, TXT = "#0d1117", "#161b22", "#30363d", "#e6e6e6"
GREEN, RED, GREY, GOLD = "#26c281", "#ff4d4d", "#8b949e", "#f0a500"
AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}

st.set_page_config(page_title=TITLE, page_icon="🟡", layout="wide")
st.markdown(f"""<style>
.stApp {{background:{BG}; color:{TXT};}}
.stApp p, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3 {{color:{TXT};}}
header[data-testid="stHeader"] {{background:{BG};}}
section[data-testid="stSidebar"] {{background:{CARD};}}
.block-container {{padding-top:1.2rem; max-width:100%;}}
.tiles {{display:flex; flex-wrap:wrap; gap:8px; margin:8px 0 14px 0;}}
.tile {{background:{CARD}; border:1px solid {LINE}; border-radius:8px; padding:8px 10px; min-width:135px; flex:1;}}
.tag {{font-size:10px; font-weight:700; padding:1px 5px; border-radius:4px; margin-right:5px;}}
.small {{font-size:11px; color:{GREY};}}
.panel {{background:{CARD}; border:1px solid {LINE}; border-radius:8px; padding:10px 12px; margin-bottom:10px; font-size:13px;}}
.panel h4 {{margin:0 0 6px 0; padding:0; font-size:14px; letter-spacing:1px; color:{TXT};}}
table.lv {{width:100%; border-collapse:collapse; font-size:13px;}}
table.lv td, table.lv th {{border-bottom:1px solid {LINE}; padding:4px 6px; text-align:left; color:{TXT}; background:{CARD};}}
</style>""", unsafe_allow_html=True)

plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.edgecolor": LINE, "text.color": TXT})
DARK = mpf.make_mpf_style(base_mpf_style="nightclouds", facecolor=BG, figcolor=BG, gridcolor="#1f2630",
                          marketcolors=mpf.make_marketcolors(up=GREEN, down=RED, inherit=True))


# ---------------- data ----------------
DAYS = {"5d": 5, "10d": 10, "15d": 15, "30d": 30, "60d": 60, "2mo": 62, "1y": 365, "5y": 1825}


def _yf(sym, period, interval):
    x = yf.download(sym, period=period, interval=interval, auto_adjust=True, progress=False)
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = x.columns.get_level_values(0)
    return x.dropna(how="all")


def _duka(period, interval):
    unit = {"5m": (5, "MINUTE"), "15m": (15, "MINUTE"), "30m": (30, "MINUTE"),
            "1h": (1, "HOUR"), "1d": (1, "DAY"), "1wk": (1, "DAY")}[interval]
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=DAYS[period])
    c = list(duka.fetch_candles(instrument="XAU/USD", interval=unit[0], time_unit=getattr(duka.TimeUnit, unit[1]),
                                offer_side=duka.OfferSide.BID, start=start, end=end,
                                validate_instrument_name=False))
    x = duka.to_dataframe(c)
    x = x.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    x = x[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    x.index = pd.to_datetime(x.index, utc=True)
    if interval == "1wk":
        x = x.resample("W-FRI").agg(AGG).dropna()
    return x


def _fetch(sym, period, interval):
    if sym == "SPOT":
        if duka is not None:
            try:
                x = _duka(period, interval)
                if len(x) > 5:
                    return x, "Dukascopy"
            except Exception:
                pass
        return _yf("GC=F", period, interval), "Yahoo GC=F"
    return _yf(sym, period, interval), "Yahoo"


@st.cache_data(ttl=55, show_spinner=False)
def _fetch_fast(sym, period, interval):
    return _fetch(sym, period, interval)


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_slow(sym, period, interval):
    return _fetch(sym, period, interval)


def get(sym, period, interval, fast=False, with_src=False):
    f = _fetch_fast if (fast or interval in ("5m", "15m", "30m")) else _fetch_slow
    x, src = f(sym, period, interval)
    x = x.copy()
    return (x, src) if with_src else x


@st.cache_data(ttl=3600, show_spinner=False)
def fred(code):
    x = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + code)
    x["v"] = pd.to_numeric(x.iloc[:, 1], errors="coerce")
    x = x.dropna(subset=["v"])
    return float(x["v"].iloc[-1]), float(x["v"].iloc[-2]), str(x.iloc[-1, 0])


# ---------------- analysis ----------------
def swings(d, n=3):
    hi, lo = [], []
    for k in range(n, len(d) - n):
        if d["High"].iloc[k] == d["High"].iloc[k - n:k + n + 1].max():
            hi.append(k)
        if d["Low"].iloc[k] == d["Low"].iloc[k - n:k + n + 1].min():
            lo.append(k)
    return hi, lo


def trend(d, n=3):
    hi, lo = swings(d, n)
    if len(hi) < 2 or len(lo) < 2:
        return "neutral"
    hh = d["High"].iloc[hi[-1]] > d["High"].iloc[hi[-2]]
    hl = d["Low"].iloc[lo[-1]] > d["Low"].iloc[lo[-2]]
    if hh and hl:
        return "bullish"
    if not hh and not hl:
        return "bearish"
    return "neutral"


def detect(d):
    hi, lo = swings(d, 3)
    sweeps, mss, fvgs = [], [], []
    for k in range(5, len(d)):
        ph = [j for j in hi if j < k - 3]
        pl = [j for j in lo if j < k - 3]
        if ph and d["High"].iloc[k] > d["High"].iloc[ph[-1]] and d["Close"].iloc[k] < d["High"].iloc[ph[-1]]:
            sweeps.append((k, d["High"].iloc[k], "sell"))
        if pl and d["Low"].iloc[k] < d["Low"].iloc[pl[-1]] and d["Close"].iloc[k] > d["Low"].iloc[pl[-1]]:
            sweeps.append((k, d["Low"].iloc[k], "buy"))
        if pl and d["Close"].iloc[k] < d["Low"].iloc[pl[-1]] and d["Close"].iloc[k - 1] >= d["Low"].iloc[pl[-1]]:
            mss.append((k, d["Low"].iloc[pl[-1]], "bearish"))
        if ph and d["Close"].iloc[k] > d["High"].iloc[ph[-1]] and d["Close"].iloc[k - 1] <= d["High"].iloc[ph[-1]]:
            mss.append((k, d["High"].iloc[ph[-1]], "bullish"))
        if d["Low"].iloc[k] > d["High"].iloc[k - 2]:
            fvgs.append((k - 2, k, d["High"].iloc[k - 2], d["Low"].iloc[k], "bull"))
        if d["High"].iloc[k] < d["Low"].iloc[k - 2]:
            fvgs.append((k - 2, k, d["High"].iloc[k], d["Low"].iloc[k - 2], "bear"))
    return sweeps, mss, fvgs


def find_levels(d, window=5, tol=0.0015):
    pts = []
    for n in range(window, len(d) - window):
        if d["High"].iloc[n] == d["High"].iloc[n - window:n + window + 1].max():
            pts.append(d["High"].iloc[n])
        if d["Low"].iloc[n] == d["Low"].iloc[n - window:n + window + 1].min():
            pts.append(d["Low"].iloc[n])
    pts.sort()
    groups = []
    for pt in pts:
        if groups and abs(pt - groups[-1][-1]) / pt < tol:
            groups[-1].append(pt)
        else:
            groups.append([pt])
    return [(sum(g) / len(g), len(g)) for g in groups]


TFS = {"1W": ("5y", "1wk"), "1D": ("1y", "1d"), "4h": ("60d", "1h"), "1h": ("30d", "1h"),
       "30m": ("10d", "30m"), "15m": ("5d", "15m"), "5m": ("5d", "5m")}


def analyse():
    tr = {}
    for name, (p, i) in TFS.items():
        try:
            x = get("SPOT", p, i)
            if name == "4h":
                x = x.resample("4h").agg(AGG).dropna()
            tr[name] = trend(x)
        except Exception:
            tr[name] = "neutral"
    d = get("SPOT", "5d", "15m")
    d.index = d.index.tz_convert("America/New_York")
    sweeps, mss, fvgs = detect(d)
    try:
        dx = get("DX-Y.NYB", "10d", "1d", fast=True)
        dxy = "bullish" if dx["Close"].iloc[-1] > dx["Close"].iloc[-2] else "bearish"
    except Exception:
        dxy = "neutral"
    bull = sum(1 for t in tr.values() if t == "bullish") + (dxy == "bearish")
    bear = sum(1 for t in tr.values() if t == "bearish") + (dxy == "bullish")
    tilt = "bullish" if bull > bear else ("bearish" if bear > bull else "neutral")
    return {"trend": tr, "d": d, "last": d["Close"].iloc[-1], "dxy": dxy,
            "sweep": sweeps[-1] if sweeps else None, "mss": mss[-1] if mss else None,
            "bull": bull, "bear": bear, "tilt": tilt}


def find_setup(d):
    sweeps, mss, fvgs = detect(d)
    last = d["Close"].iloc[-1]
    for sk, sp, side in reversed(sweeps[-10:]):
        want = "bearish" if side == "sell" else "bullish"
        shift = [m for m in mss if m[0] > sk and m[2] == want]
        if not shift:
            continue
        mk = shift[0][0]
        kind = "bear" if side == "sell" else "bull"
        gaps = [f for f in fvgs if f[0] >= mk - 2 and f[4] == kind]
        if not gaps:
            continue
        a, b, lo_, hi_, k_ = gaps[0]
        if not (lo_ <= last <= hi_ or (side == "sell" and last < hi_) or (side == "buy" and last > lo_)):
            continue
        entry = (lo_ + hi_) / 2
        stop = sp + 1.0 if side == "sell" else sp - 1.0
        r = abs(entry - stop)
        sgn = -1 if side == "sell" else 1
        return {"side": side.upper(), "entry": entry, "stop": stop, "r": r,
                "tp": [entry + sgn * r * n for n in (2, 3, 4)], "time": d.index[mk]}
    return None


def fresh_setup(d):
    s = find_setup(d)
    if not s:
        return None
    after = d[d.index > s["time"]]
    if len(after) > 8:
        return None
    if s["side"] == "SELL" and (after["High"].max() >= s["stop"] or after["Low"].min() <= s["tp"][0]):
        return None
    if s["side"] == "BUY" and (after["Low"].min() <= s["stop"] or after["High"].max() >= s["tp"][0]):
        return None
    return s


def tf_calls(tr):
    order = ["1W", "1D", "4h", "1h", "30m", "15m", "5m"]
    out = []
    for n in range(1, len(order)):
        t, big = tr[order[n]], tr[order[n - 1]]
        if t == "neutral":
            out.append((order[n], "waiting for structure", "neutral"))
        elif t == big:
            out.append((order[n], "continuation expected (" + t + ")", t))
        else:
            out.append((order[n], "reversal possible (" + t + " against " + order[n - 1] + ")", t))
    return out


def arrow(t):
    return "▲" if t == "bullish" else ("▼" if t == "bearish" else "●")


def colr(t):
    return GREEN if t == "bullish" else (RED if t == "bearish" else GREY)


# ---------------- top bar ----------------
def tile_data():
    tiles = []
    try:
        m15, src = get("SPOT", "5d", "15m", with_src=True)
        days = m15.index.date
        today = days[-1]
        day, before = m15[days == today], m15[days < today]
        c = m15["Close"].iloc[-1]
        p = before["Close"].iloc[-1] if len(before) else m15["Open"].iloc[0]
        tiles.append(("XAU/USD spot", c, p, day["High"].max(), day["Low"].min(), src, True))
    except Exception:
        tiles.append(("XAU/USD spot", None, None, None, None, "Dukascopy", True))
    for name, sym, live in [("Gold futures", "GC=F", False), ("PAXG 24/7", "PAXG-USD", True),
                            ("DXY", "DX-Y.NYB", True), ("EUR/USD", "EURUSD=X", True), ("USD/JPY", "JPY=X", True),
                            ("US 10Y", "^TNX", True), ("Gold Vol", "^GVZ", False)]:
        src = "Cboe via Yahoo" if sym == "^GVZ" else ("Yahoo delayed" if sym == "GC=F" else "Yahoo")
        try:
            x = get(sym, "5d", "1d", fast=True)
            tiles.append((name, x["Close"].iloc[-1], x["Close"].iloc[-2], x["High"].iloc[-1], x["Low"].iloc[-1], src, live))
        except Exception:
            tiles.append((name, None, None, None, None, src, live))
    for name, code in [("US 2Y", "DGS2"), ("10Y real yield", "DFII10")]:
        try:
            c, p, dt = fred(code)
            tiles.append((name, c, p, None, None, "FRED " + dt, False))
        except Exception:
            tiles.append((name, None, None, None, None, "FRED", False))
    return tiles


def tile_html(name, c, p, hi, lo, src, live):
    tag_bg, tag_col, tag = ("#0f3d2a", GREEN, "LIVE") if live else ("#3d2f0f", GOLD, "DELAYED")
    head = f'<div style="font-size:12px;font-weight:700"><span class="tag" style="background:{tag_bg};color:{tag_col}">{tag}</span>{name}</div>'
    if c is None or pd.isna(c):
        body = '<div class="small">no data</div>'
    else:
        nd = 4 if name == "EUR/USD" else 2
        ch = c - p
        pc = ch / p * 100 if p else 0
        col = GREEN if ch >= 0 else RED
        sg = "+" if ch >= 0 else ""
        body = (f'<div style="font-size:20px;font-weight:700">{c:,.{nd}f}</div>'
                f'<div style="color:{col};font-size:12px">{sg}{ch:,.{nd}f} ({sg}{pc:.2f}%)</div>')
        if hi is not None and not pd.isna(hi):
            body += f'<div class="small">H {hi:,.{nd}f} · L {lo:,.{nd}f}</div>'
    return f'<div class="tile">{head}{body}<div class="small">{src}</div></div>'


def next_session(now):
    best = None
    for name, z, h in [("Tokyo", "Asia/Tokyo", 9), ("London", "Europe/London", 8), ("New York", "America/New_York", 8)]:
        t = now.astimezone(pytz.timezone(z))
        o = t.replace(hour=h, minute=0, second=0, microsecond=0)
        if o <= t:
            o += timedelta(days=1)
        if best is None or o - t < best[1]:
            best = (name, o - t)
    m = int(best[1].total_seconds() // 60)
    return best[0] + " opens in " + str(m // 60) + "h " + str(m % 60) + "m"


def top_bar():
    now = datetime.now(pytz.utc)
    clocks, live = "", []
    for k, z, (s, e) in [("Asia-Tokyo", "Asia/Tokyo", (9, 17)), ("London", "Europe/London", (8, 16)),
                         ("New York", "America/New_York", (8, 17))]:
        t = now.astimezone(pytz.timezone(z))
        a = s <= t.hour < e
        if a:
            live.append(k)
        clocks += (f'<span style="margin-right:18px;font-size:15px;color:{GREEN if a else GREY};'
                   f'font-weight:{700 if a else 400}">{k} {t:%H:%M}</span>')
    ny = now.astimezone(pytz.timezone("America/New_York"))
    wd = ny.weekday()
    closed = (wd == 4 and ny.hour >= 17) or wd == 5 or (wd == 6 and ny.hour < 18)
    status = ("GOLD CLOSED (weekend)" if closed else "GOLD OPEN") + "  |  " + \
             (" / ".join(live) if live else "between sessions") + "  |  next: " + next_session(now)
    tiles = tile_data()
    spot = tiles[0][1]
    price = f'<span style="color:{GOLD};font-size:22px;font-weight:700;margin-left:14px">{spot:,.2f}</span>' if spot else ""
    html = (f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px">'
            f'<span style="font-size:26px;font-weight:800;letter-spacing:1px">{TITLE}</span>{price}'
            f'<span style="flex:1"></span>{clocks}</div>'
            f'<div style="font-size:13px;margin-top:4px;color:{GREEN if not closed else RED}">{status}</div>'
            f'<div class="tiles">{"".join(tile_html(*t) for t in tiles)}</div>')
    st.markdown(html, unsafe_allow_html=True)


# ---------------- chart ----------------
def draw_chart(tf, opt):
    per = {"5m": "5d", "15m": "5d", "30m": "10d", "1h": "30d"}[tf]
    d = get("SPOT", per, tf)
    d.index = d.index.tz_convert("America/New_York")
    d = d.iloc[-150:]
    last = d["Close"].iloc[-1]
    fig, axes = mpf.plot(d, type="candle", style=DARK, returnfig=True, figsize=(14, 7.5),
                         title="XAU/USD " + tf + " spot (NY time)", ylabel="", tight_layout=True)
    ax = axes[0]
    if opt["levels"]:
        d1 = get("SPOT", "1y", "1d")
        for x, c in find_levels(d1, 5, 0.004):
            if c >= 2 and d["Low"].min() * 0.995 < x < d["High"].max() * 1.005:
                col = GREEN if x < last else RED
                ax.axhline(x, color=col, linewidth=1.8)
                ax.text(0, x, " " + ("support " if x < last else "resistance ") + str(round(x, 1)),
                        color=col, fontsize=8, va="bottom", fontweight="bold")
    if opt["sessions"]:
        sess = [("Asia", 19, 24, "#4a90d9"), ("London", 2, 5, GOLD), ("New York", 8, 11, "#2e9d4f"),
                ("London SB", 3, 4, "#8e44ad"), ("NY AM SB", 10, 11, "#c0392b"), ("NY PM SB", 14, 15, "#16a085")]
        pos = {t: n for n, t in enumerate(d.index)}
        for k in sorted(set(d.index.date)):
            dd = d[d.index.date == k]
            for name, s, e, c in sess:
                part = dd[(dd.index.hour >= s) & (dd.index.hour < e)]
                if len(part):
                    x0 = pos[part.index[0]] - 0.5
                    lo, hi = part["Low"].min(), part["High"].max()
                    ax.add_patch(Rectangle((x0, lo), len(part), hi - lo, facecolor=c, edgecolor=c, alpha=0.2, zorder=0))
                    ax.text(x0 + len(part) / 2, hi, name, color=c, fontsize=7, ha="center", va="bottom", fontweight="bold")
    sweeps, mss, fvgs = detect(d)
    if opt["fvg"]:
        for a, b, lo_, hi_, kind in fvgs[-6:]:
            ax.add_patch(Rectangle((a, lo_), len(d) - a, hi_ - lo_, facecolor=(GREEN if kind == "bull" else RED), alpha=0.15))
    if opt["sweeps"]:
        for k, p, side in sweeps[-4:]:
            ax.annotate("Sweep", (k, p), color=(GREEN if side == "buy" else RED), fontsize=8, fontweight="bold", ha="center")
    if opt["mss"]:
        for k, p, side in mss[-3:]:
            ax.annotate("MSS", (k, p), color=(GREEN if side == "bullish" else RED), fontsize=8, fontweight="bold", ha="center")
    return fig


# ---------------- side panels ----------------
def side_panel(R):
    tr = R["trend"]
    h = '<div class="panel"><h4>SIGNALS</h4>'
    for tf, txt, t in tf_calls(tr):
        h += f'<div style="color:{colr(t)}"><b>{tf}</b> {arrow(t)} {txt}</div>'
    h += '</div>'
    h += (f'<div class="panel"><h4>MARKET INTELLIGENCE</h4><div style="color:{colr(R["tilt"])};font-weight:700">'
          f'Overall tilt: {arrow(R["tilt"])} {R["tilt"]} (bull {R["bull"]} / bear {R["bear"]})</div></div>')
    rows = [("Daily trend", tr["1D"]), ("4h structure", tr["4h"]), ("1h structure", tr["1h"]),
            ("15m structure", tr["15m"]), ("US dollar DXY", R["dxy"])]
    if R["sweep"]:
        rows.append(("Last liquidity sweep", "bullish" if R["sweep"][2] == "buy" else "bearish"))
    if R["mss"]:
        rows.append(("Last structure shift", R["mss"][2]))
    h += '<div class="panel"><h4>EVIDENCE</h4>'
    for name, t in rows:
        h += f'<div style="display:flex;justify-content:space-between"><span>{name}</span><b style="color:{colr(t)}">{arrow(t)} {t}</b></div>'
    h += '</div>'
    s = fresh_setup(R["d"])
    h += '<div class="panel"><h4>SIGNAL</h4>'
    if not s:
        h += f'<div style="color:{GREY}">No validated setup.<br>Waiting for liquidity sweep, MSS and FVG retrace.</div>'
    else:
        want = "bearish" if s["side"] == "SELL" else "bullish"
        n = [tr["1D"], tr["4h"]].count(want)
        grade = "A+" if n == 2 else ("A" if n == 1 else "B")
        col = RED if s["side"] == "SELL" else GREEN
        t = s["time"].tz_convert("America/New_York").strftime("%d %b %Y %H:%M ET")
        h += (f'<div style="color:{col};font-size:18px;font-weight:800">{s["side"]} XAUUSD</div>'
              f'<div>Timeframe: 15 Minutes</div><div>Signal time: {t}</div>'
              f'<div style="margin-top:6px;font-weight:700">TRADE LEVELS</div>'
              f'<div>Entry: <b>{s["entry"]:.2f}</b></div><div>Stop loss: <b>{s["stop"]:.2f}</b></div>')
        for i, tp in enumerate(s["tp"], 1):
            h += f'<div>TP{i}: <b>{tp:.2f}</b></div>'
        h += (f'<div>Risk to reward: 1:4</div><div>Tier: <b>{grade}</b></div>'
              f'<div class="small" style="margin-top:6px">Reasons: liquidity sweep, structure shift, FVG retrace | '
              f'1D {tr["1D"]} | 4h {tr["4h"]} | DXY {R["dxy"]}</div>')
    h += '</div>'
    return h


def intel_table(R):
    d = R["d"]
    last = d["Close"].iloc[-1]
    day = get("SPOT", "15d", "1d")
    wk = get("SPOT", "2mo", "1wk")
    today = d[d.index.date == d.index[-1].date()]
    lv = [("Prev week high", wk["High"].iloc[-2]), ("Prev week low", wk["Low"].iloc[-2]),
          ("Prev day high", day["High"].iloc[-2]), ("Prev day low", day["Low"].iloc[-2])]
    for name, s, e in [("Asia", 19, 24), ("London", 2, 5), ("New York", 8, 11)]:
        part = today[(today.index.hour >= s) & (today.index.hour < e)]
        if len(part):
            lv += [(name + " high", part["High"].max()), (name + " low", part["Low"].min())]
    h1 = get("SPOT", "60d", "1h")
    for x, c in find_levels(h1, 8, 0.002):
        if c >= 2 and abs(x - last) < 40:
            lv.append(("1h " + ("resistance" if x > last else "support") + " (" + str(c) + " touches)", x))
    lv.sort(key=lambda z: -z[1])
    h = (f'<div class="panel"><h4>KEY LEVELS</h4><div class="small">price {last:,.2f}</div>'
         '<table class="lv"><tr><th>Level</th><th>Price</th><th>Distance</th></tr>')
    for name, p in lv:
        col = RED if p > last else GREEN
        h += f'<tr><td>{name}</td><td>{p:,.2f}</td><td style="color:{col}">{"+" if p > last else ""}{p - last:,.2f}</td></tr>'
    return h + '</table></div>'


# ---------------- page ----------------
with st.sidebar:
    st.markdown("### Settings")
    timeframe = st.radio("Chart timeframe", ["5m", "15m", "30m", "1h"], index=1)
    opt = {"fvg": st.checkbox("FVG", True), "sweeps": st.checkbox("Liquidity sweeps", True),
           "mss": st.checkbox("MSS", True), "sessions": st.checkbox("Sessions / silver bullet", True),
           "levels": st.checkbox("Support / resistance", True)}


@st.fragment(run_every=60)
def dashboard(tf, opt):
    try:
        top_bar()
    except Exception as e:
        st.warning("Top bar data not available right now: " + str(e))
    try:
        R = analyse()
    except Exception as e:
        st.error("Gold data not available right now: " + str(e))
        return
    left, right = st.columns([2.3, 1])
    with left:
        try:
            fig = draw_chart(tf, opt)
            st.pyplot(fig)
            plt.close(fig)
        except Exception as e:
            st.warning("Chart error: " + str(e))
    with right:
        st.markdown(side_panel(R), unsafe_allow_html=True)
    try:
        st.markdown(intel_table(R), unsafe_allow_html=True)
    except Exception as e:
        st.warning("Key levels error: " + str(e))
    now = datetime.now(pytz.timezone("America/New_York"))
    st.markdown(f'<div class="small">New York time {now:%d %b %Y %H:%M:%S} · auto refresh every 60s · '
                f'data: Dukascopy, Yahoo Finance, FRED · {TITLE} {VERSION}</div>', unsafe_allow_html=True)


dashboard(timeframe, opt)
