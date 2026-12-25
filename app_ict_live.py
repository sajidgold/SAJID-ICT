# SAJID ICT MENTOR - one-file Streamlit dashboard built only from the ICT Monthly Mentorship slides
# (Swing model, Short term model, Daytrading model, Amplified daytrading & scalping).
# All times are New York time. Gold pip = $0.10 (20 pips = $2.00, 40 pips = $4.00).
import os
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

try:
    import streamlit as st
except Exception:  # lets the logic be tested without streamlit
    st = None
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except Exception:
    go = None
try:
    import yfinance as yf
except Exception:
    yf = None
try:
    import dukascopy_python as dk
except Exception:
    dk = None

NY = ZoneInfo("America/New_York")
UTC = timezone.utc
PIP = 0.10                       # gold: 1 pip = $0.10
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SAJID-ICT"}
REFRESH_SEC = 30
CHART_SEC = 3                    # the price and the candles redraw every 3 seconds, the analysis every REFRESH_SEC
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def cache(ttl):
    if st is None:
        return lambda f: f
    return st.cache_data(ttl=ttl, show_spinner=False)


# ================================================================ DATA
# tf: (dukascopy interval, yahoo interval, days of history)
TF = {
    "1m": ("1", "MINUTE", "1m", 1), "5m": ("5", "MINUTE", "5m", 3), "15m": ("15", "MINUTE", "15m", 8),
    "30m": ("30", "MINUTE", "30m", 14), "1h": ("1", "HOUR", "1h", 40), "4h": ("4", "HOUR", "1h", 120),
    "1D": ("1", "DAY", "1d", 500), "1W": ("1", "WEEK", "1wk", 2000),
}
LAST_ERR = {}
YF_LOCK = threading.Lock()


def _clean(df):
    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close"]].astype(float).dropna()
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx.tz_convert(NY)
    return df[~df.index.duplicated()].sort_index()


def _resample(df, rule):
    return df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def _dukascopy(tf, pair="XAU/USD"):
    n, unit, _, days = TF[tf]
    end = datetime.now(UTC)
    start = end - timedelta(days=days)
    try:
        import dukascopy_python.compat as dkc
        name = {"MINUTE": "MIN", "HOUR": "HOUR", "DAY": "DAY", "WEEK": "WEEK"}[unit]
        df = dkc.fetch(pair, getattr(dkc, f"INTERVAL_{name}_{n}"), dkc.OFFER_SIDE_BID, start, end)
        return _clean(df)
    except Exception as e1:
        err = e1
    try:
        u = unit
        nn = int(n)
        if u in ("DAY", "WEEK") and not hasattr(dk.TimeUnit, u):
            nn, u = (24 if u == "DAY" else 168), "HOUR"
        c = dk.fetch_candles(instrument=pair, interval=nn, time_unit=getattr(dk.TimeUnit, u),
                             offer_side=dk.OfferSide.BID, start=start, end=end)
        df = dk.to_dataframe(c) if hasattr(dk, "to_dataframe") else pd.DataFrame(c)
        if "timestamp" in df.columns:
            df = df.set_index("timestamp")
        return _clean(df)
    except Exception as e2:
        raise RuntimeError(f"{err} | {e2}")


KRAKEN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1D": 1440, "1W": 10080}


def _kraken(tf):
    r = requests.get("https://api.kraken.com/0/public/OHLC", params={"pair": "PAXGUSD", "interval": KRAKEN[tf]},
                     headers=UA, timeout=10).json()
    if r.get("error"):
        raise RuntimeError(r["error"])
    key = [k for k in r["result"] if k != "last"][0]
    df = pd.DataFrame(r["result"][key], columns=["t", "open", "high", "low", "close", "vwap", "v", "n"])
    df.index = pd.to_datetime(df["t"].astype(int), unit="s", utc=True)
    return _clean(df)


def _yahoo(tf, sym="GC=F"):
    _, _, yint, days = TF[tf]
    period = "5d" if yint == "1m" else (f"{min(days, 59)}d" if yint.endswith("m") else f"{min(days, 700)}d")
    if yint == "1wk":
        period = "10y"
    with YF_LOCK:                                        # yfinance is not safe to call from two threads at once
        df = yf.download(sym, period=period, interval=yint, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = _clean(df)
    return _resample(df, "4h") if tf == "4h" else df


def _gold_history(tf):
    """Freshest gold price available: Dukascopy spot -> Kraken PAXG -> Yahoo futures (delayed)."""
    if dk is not None:
        try:
            df = _dukascopy(tf)
            if len(df) > 20 and (datetime.now(UTC) - df.index[-1]).total_seconds() < 4 * 86400:
                return df, "Dukascopy spot"
        except Exception as e:
            LAST_ERR["dukascopy"] = str(e)[:150]
    try:
        df = _kraken(tf)
        if len(df) > 20:
            return df, "PAXG gold · Kraken"
    except Exception as e:
        LAST_ERR["kraken"] = str(e)[:150]
    return _yahoo(tf), "Gold futures GC=F (delayed)"


def _other_history(inst, base):
    """Silver (Dukascopy spot -> Yahoo SI=F) and the US Dollar Index DXY (Yahoo DX-Y.NYB, delayed)."""
    if inst == "XAG" and dk is not None:
        try:
            df = _dukascopy(base, "XAG/USD")
            if len(df) > 20:
                return df, "Silver spot · Dukascopy"
        except Exception as e:
            LAST_ERR["silver"] = str(e)[:150]
    sym = "SI=F" if inst == "XAG" else "DX-Y.NYB"
    df = _yahoo(base, sym)
    return df, ("Silver futures SI=F (delayed)" if inst == "XAG" else "DXY · ICE (delayed)")


# ================================================================ LIVE FEED (background, so the page never waits for a download)
SPOT_URL = "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD"
TF_SEC = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1D": 86400, "1W": 604800}
HIST_EVERY = {"1m": 20, "5m": 30, "15m": 30, "30m": 60, "1h": 60, "4h": 120, "1D": 120, "1W": 300}   # seconds
TF["1m_tail"] = ("1", "MINUTE", "1m", 0.125)              # last 3 hours only: small and quick


def market_open(t):
    """Spot gold hours: Sunday 18:00 -> Friday 17:00 New York, with a break 17:00-18:00 every day."""
    t = t.astimezone(NY)
    wd, h = t.weekday(), t.hour
    if wd == 5 or (wd == 4 and h >= 17) or (wd == 6 and h < 18):
        return False
    return h != 17


def _spot_quote():
    """Live gold bid from Swissquote's public quote feed: (bid, time of the quote)."""
    best = None
    for q in requests.get(SPOT_URL, headers=UA, timeout=5).json():
        ts = float(q.get("ts") or 0) / 1000
        for x in q.get("spreadProfilePrices") or []:
            bid, ask = float(x["bid"]), float(x["ask"])
            if bid > 0 and ask >= bid and (best is None or (round(ts), bid - ask) > best[0]):
                best = ((round(ts), bid - ask), bid, ts)      # newest quote, then the tightest spread
    if best is None:
        raise RuntimeError("no quote")
    return best[1], best[2]


def _minutes(rows):
    """{minute (epoch s): [o, h, l, c]} -> dataframe"""
    df = pd.DataFrame([rows[k] for k in sorted(rows)], columns=["open", "high", "low", "close"], dtype=float)
    df.index = pd.to_datetime(sorted(rows), unit="s", utc=True).tz_convert(NY)
    return df


def add_live(df, tf, mins, fetched):
    """Put the live minutes into the last candle and open the new candles that the history does not have yet."""
    if mins is None or not len(mins) or not len(df) or mins.index[-1].timestamp() + 60 < fetched:
        return df
    n, t0 = TF_SEC[tf], df.index[-1]
    m = mins[mins.index >= t0]
    k = ((m.index - t0).total_seconds() // n).astype(int)
    if tf in ("1D", "1W"):                                # a new day / week is opened by the history itself
        m, k = m[k == 0], k[k == 0]
    if not len(m):
        return df
    g = m.groupby(k).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    df = df.copy()
    if 0 in g.index:
        b = g.loc[0]
        df.loc[t0, ["high", "low", "close"]] = [max(df.at[t0, "high"], b["high"]), min(df.at[t0, "low"], b["low"]), b["close"]]
    new = g[g.index > 0]
    if len(new):
        new.index = pd.DatetimeIndex([(t0.tz_convert("UTC") + timedelta(seconds=n * int(i))).tz_convert(NY) for i in new.index])
        df = pd.concat([df, new])
    return df


class Feed:
    IDLE = 12 * 3600                                      # keep collecting live minutes for 12 hours after the page was last open

    def __init__(self):
        self.lock = threading.RLock()
        self.hist, self.busy, self.ready, self.tried, self.used, self.err = {}, {}, {}, {}, {}, {}
        self.ticks, self.tail, self.kind, self.off, self.aligned = {}, None, "", 0.0, False
        self.last = None                                  # (price, time received)
        self.moved = 0.0
        self.seen = 0.0
        self.threads = []

    # ---- history of every timeframe, refreshed in the background
    def _load(self, key):
        try:
            inst, tf = key
            r = _gold_history(tf) if inst == "XAU" else _other_history(inst, tf)
            with self.lock:
                self.hist[key] = (r[0], r[1], time.time())
                self.err.pop(key, None)
        except Exception as e:
            self.err[key] = str(e)[:150]
        finally:
            with self.lock:
                self.busy.pop(key, None)
                self.ready[key].set()

    def _start(self, key):
        with self.lock:
            now = time.time()
            if now - self.busy.get(key, 0) < 60:          # already downloading (a hung download is given up after 60s)
                return self.ready[key]
            self.busy[key] = self.tried[key] = now
            ev = self.ready[key] = threading.Event()
        threading.Thread(target=self._load, args=(key,), daemon=True).start()
        return ev

    def _wake(self):
        with self.lock:
            self.seen = time.time()
            if any(t.is_alive() for t in self.threads):
                return
            self.threads = [threading.Thread(target=f, daemon=True) for f in (self._run_hist, self._run_tail, self._run_ticks)]
            for t in self.threads:
                t.start()
        for tf in TF_SEC:
            self.used[("XAU", tf)] = time.time()
            self._start(("XAU", tf))
        for k in (("DXY", "1D"), ("DXY", "4h"), ("DXY", "1h"), ("DXY", "15m"), ("XAG", "1D"), ("XAG", "4h"), ("XAG", "1h"), ("XAG", "15m")):
            self.used[k] = time.time()
            self._start(k)

    def _alive(self):
        return time.time() - self.seen < self.IDLE

    def _run_hist(self):
        while self._alive():
            now = time.time()
            for key, u in list(self.used.items()):
                every = HIST_EVERY[key[1]] if key[0] == "XAU" else max(60, HIST_EVERY[key[1]])
                if now - u < 300 and now - self.tried.get(key, 0) >= every:
                    self._start(key)
            time.sleep(1)

    # ---- last minutes: candles of the source in use + live quotes for what it has not published yet
    @staticmethod
    def _kind(src):
        return src.split()[0]                             # Dukascopy / PAXG / Gold (futures)

    def _run_tail(self):
        while self._alive():
            h = self.hist.get(("XAU", "1m"))
            kind = self._kind(h[1]) if h else ""
            if kind and (kind == "PAXG" or market_open(datetime.now(NY))):
                try:
                    d = _dukascopy("1m_tail") if kind == "Dukascopy" else _kraken("1m") if kind == "PAXG" else h[0]
                    if len(d):
                        with self.lock:
                            if kind != self.kind:
                                self.kind, self.off, self.aligned = kind, 0.0, False
                            self.tail = d.iloc[-240:]
                            self._align()
                    self.err.pop("tail", None)
                except Exception as e:
                    self.err["tail"] = str(e)[:150]
            time.sleep(10)

    def _align(self):
        """Two brokers quote a few cents apart: shift the live quotes to the price of the candles."""
        done = {int(t.timestamp()): c for t, c in self.tail["close"].iloc[:-1].items()}
        same = [done[k] - v[3] for k, v in self.ticks.items() if k in done and v[4]]
        if len(same) >= 3 and abs(np.median(same)) < (5 if self.kind == "Dukascopy" else 150):   # futures trade above spot
            self.off, self.aligned = float(np.median(same[-30:])), True

    def on_quote(self, bid, ts, now):
        """Returns True when the quote is live and was used."""
        if not market_open(datetime.fromtimestamp(now, UTC)) or (ts and now - ts > 60):
            return False
        old = self.last[0] if self.last else None
        if bid != old:
            if old and abs(bid / old - 1) > 0.02 and now - self.last[1] < 60:
                return False                              # a broken quote
            self.moved = now
        elif now - self.moved > 180:                      # price frozen: holiday, do not draw empty candles
            return False
        with self.lock:
            k = int(now // 60) * 60
            b = self.ticks.get(k)
            if b is None:                                 # last field: the whole minute was seen, so its close is real
                self.ticks[k] = [bid, bid, bid, bid, True]
                for o in [x for x in self.ticks if x < k - 4 * 3600]:
                    del self.ticks[o]
            else:
                b[1], b[2], b[3] = max(b[1], bid), min(b[2], bid), bid
            self.last = (bid, now)
        return True

    def _run_ticks(self):
        while self._alive():
            t = time.time()
            try:
                bid, ts = _spot_quote()
                self.on_quote(bid, ts, t)
                self.err.pop("spot", None)
                wait = 1.0
            except Exception as e:
                self.err["spot"] = str(e)[:150]
                wait = 5.0
            if not market_open(datetime.now(NY)):
                wait = 30.0
            time.sleep(max(0.2, wait - (time.time() - t)))

    def minutes(self):
        with self.lock:
            rows = {}
            for k, b in (self.ticks.items() if self.aligned or self.kind == "Dukascopy" else ()):
                rows[k] = [x + self.off for x in b[:4]]
            if self.tail is not None:
                last = int(self.tail.index[-1].timestamp())
                for t, o, h, l, c in zip(self.tail.index, *(self.tail[x].to_numpy() for x in ("open", "high", "low", "close"))):
                    k = int(t.timestamp())
                    if k == last and k in rows:           # Dukascopy's candle still forming: keep the newest close
                        r = rows[k]
                        rows[k] = [o, max(h, r[1]), min(l, r[2]), r[3]]
                    else:
                        rows[k] = [o, h, l, c]
        return _minutes(rows) if rows else None

    # ---- what the page reads
    def get(self, inst, tf, live=True):
        key = (inst, tf)
        self._wake()
        self.used[key] = time.time()
        h = self.hist.get(key)
        if h is None or time.time() - h[2] > 600:         # first time, or the page was closed for a while
            self._start(key).wait(45 if h is None else 15)
            h = self.hist.get(key)
            if h is None:
                raise RuntimeError(self.err.get(key, "still loading"))
        df, src, at = h
        if live and inst == "XAU" and self._kind(src) == self.kind:
            return add_live(df.copy(), tf, self.minutes(), at), src
        return df.copy(), src

    def missing(self):
        """Minutes between the published candles and now that no live quote covered (app just started or was asleep)."""
        with self.lock:
            if self.tail is None or not len(self.tail):
                return 0
            a, b = int(self.tail.index[-1].timestamp()) + 60, int(time.time() // 60) * 60
            return sum(k not in self.ticks and market_open(datetime.fromtimestamp(k, UTC)) for k in range(max(a, b - 7200), b, 60))

    def status(self):
        """(is live, text) for the line above the chart"""
        now = time.time()
        if self.last and now - self.last[1] < 15:
            if self.kind != "PAXG" and self.missing() > 2:
                return False, "Price is live, last minutes still filling (up to 20 minutes). Do not use entries yet"
            if self.aligned or self.kind == "Dukascopy":
                return True, "LIVE"
            if self.kind == "PAXG":
                return True, "LIVE (PAXG)"
            return False, "Connecting live price, ready in about 20 minutes"
        if not market_open(datetime.now(NY)):
            return False, "Market closed"
        if self.last and now - self.moved > 180 and "spot" not in self.err:
            return False, "Market closed / no new price"
        return False, "Live quote not connected, candles from history"


feed = Feed if st is None else st.cache_resource(show_spinner=False)(Feed)
if st is None:
    _FEED = Feed()
    feed = lambda: _FEED                                  # noqa: E731


def gold(tf, live=True):
    """Gold candles of any timeframe, with the running candle live."""
    if tf in ("2h", "3h"):
        df, src = gold("1h", live)
        return _resample(df, tf), src
    if tf == "1M":
        df, src = gold("1W", live)
        try:
            return _resample(df, "MS"), src
        except Exception:
            return _resample(df, "M"), src
    return feed().get("XAU", tf, live)


def other(inst, tf):
    base = {"2h": "1h", "3h": "1h"}.get(tf, tf)
    df, src = feed().get(inst, base)
    return (_resample(df, tf) if base != tf else df), src


@cache(900)
def calendar():
    """Forex Factory weekly calendar (free JSON)."""
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers=UA, timeout=15)
        df = pd.DataFrame(r.json())
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(NY)
        return df
    except Exception:
        return None


# ================================================================ BASIC TOOLS
def swings(df, n=2):
    h, l = df["high"].values, df["low"].values
    sh, sl = [], []
    for i in range(n, len(df) - n):
        if h[i] == h[i - n:i + n + 1].max():
            sh.append(i)
        if l[i] == l[i - n:i + n + 1].min():
            sl.append(i)
    return sh, sl


def atr(df, n=14):
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return float(tr.rolling(n, min_periods=1).mean().iloc[-1])


def williams_r(df, n=10):
    """10 period Williams %R (ICT sentiment): -80..-100 = most bearish, 0..-20 = most bullish."""
    hh = df["high"].rolling(n).max()
    ll = df["low"].rolling(n).min()
    return -100 * (hh - df["close"]) / (hh - ll).replace(0, np.nan)


def bias(df):
    """Order flow from market structure only: higher highs + higher lows = bullish, lower highs + lower lows =
    bearish; a close through the last swing high / low (break in structure) overrides."""
    if df is None or len(df) < 12:
        return 0, "—"
    sh, sl = swings(df, 2)
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    s = 0
    if len(sh) > 1:
        s += 1 if h[sh[-1]] > h[sh[-2]] else -1
    if len(sl) > 1:
        s += 1 if l[sl[-1]] > l[sl[-2]] else -1
    if sh and c[-1] > h[sh[-1]]:
        s = 2
    elif sl and c[-1] < l[sl[-1]]:
        s = -2
    return s, ("Bullish" if s > 0 else "Bearish" if s < 0 else "Neutral")


def dealing_range(df):
    """Range between the last swing high and swing low (fib 0-100). 50% = equilibrium."""
    sh, sl = swings(df, 2)
    if not sh or not sl:
        hi, lo = df["high"].tail(40).max(), df["low"].tail(40).min()
    else:
        a = min(sh[-1], sl[-1])
        hi, lo = df["high"].values[a:].max(), df["low"].values[a:].min()
    eq = (hi + lo) / 2
    p = df["close"].iloc[-1]
    pos = (p - lo) / (hi - lo) * 100 if hi > lo else 50
    return {"hi": float(hi), "lo": float(lo), "eq": float(eq), "pos": float(pos),
            "zone": "Premium" if p > eq else "Discount"}


# ================================================================ PD ARRAY MATRIX
def pd_arrays(df, tf, look=150):
    """All PD arrays of the matrix: old high/low, rejection block, order block, FVG, liquidity void,
    breaker, mitigation block. side 'bear' = premium (sell) array, 'bull' = discount (buy) array."""
    out = []
    if df is None or len(df) < 10:
        return out
    d = df.tail(look).reset_index()
    tcol = d.columns[0]
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    n = len(d)
    a = atr(df)
    sh, sl = swings(d, 2)

    def add(kind, side, lo, hi, i, extra=None):
        out.append({"tf": tf, "kind": kind, "side": side, "lo": float(lo), "hi": float(hi), "time": d[tcol].iloc[i],
                    "i": i, **(extra or {})})

    # old highs / lows that are still untaken (liquidity) + rejection blocks (wicks of those swings)
    for i in sh:
        if h[i + 1:].max(initial=-np.inf) < h[i]:
            add("Old High", "bear", h[i], h[i], i)
            top = max(o[i], c[i])
            if h[i] - top > 0.3 * (h[i] - l[i]):
                add("Rejection Block", "bear", top, h[i], i)
    for i in sl:
        if l[i + 1:].min(initial=np.inf) > l[i]:
            add("Old Low", "bull", l[i], l[i], i)
            bot = min(o[i], c[i])
            if bot - l[i] > 0.3 * (h[i] - l[i]):
                add("Rejection Block", "bull", l[i], bot, i)

    # fair value gaps + order blocks (last opposite candle before the displacement) + breakers
    for i in range(2, n):
        if l[i] > h[i - 2]:                                   # bullish FVG
            lo_, hi_ = h[i - 2], l[i]
            if l[i + 1:].min(initial=np.inf) > lo_:
                add("Fair Value Gap", "bull", lo_, hi_, i - 1)
            for j in range(i - 2, max(i - 7, -1), -1):
                if c[j] < o[j]:
                    broken = (c[j + 1:] < l[j]).any()
                    if not broken:
                        add("Order Block", "bull", l[j], h[j], j, {"open": o[j], "mt": (o[j] + c[j]) / 2})
                    elif h[j + 1:].max(initial=-np.inf) > 0 and (c[-1] < l[j]):
                        add("Breaker", "bear", l[j], h[j], j)        # failed bullish OB -> bearish breaker
                    break
        elif h[i] < l[i - 2]:                                 # bearish FVG
            lo_, hi_ = h[i], l[i - 2]
            if h[i + 1:].max(initial=-np.inf) < hi_:
                add("Fair Value Gap", "bear", lo_, hi_, i - 1)
            for j in range(i - 2, max(i - 7, -1), -1):
                if c[j] > o[j]:
                    broken = (c[j + 1:] > h[j]).any()
                    if not broken:
                        add("Order Block", "bear", l[j], h[j], j, {"open": o[j], "mt": (o[j] + c[j]) / 2})
                    elif c[-1] > h[j]:
                        add("Breaker", "bull", l[j], h[j], j)        # failed bearish OB -> bullish breaker
                    break

    # liquidity voids: one-sided large candles not yet traded back through
    for i in range(1, n):
        rng = h[i] - l[i]
        if rng > 2 * a and abs(c[i] - o[i]) > 0.7 * rng:
            if c[i] > o[i] and l[i + 1:].min(initial=np.inf) > o[i]:
                add("Liquidity Void", "bull", o[i], c[i], i)
            elif c[i] < o[i] and h[i + 1:].max(initial=-np.inf) < o[i]:
                add("Liquidity Void", "bear", c[i], o[i], i)

    # mitigation blocks: failure swing (lower high / higher low) then break of the swing between
    for k in range(1, len(sh)):
        A, C = sh[k - 1], sh[k]
        if h[C] < h[A]:
            mids = [s for s in sl if A < s < C]
            if mids and (c[C:] < l[mids[-1]]).any() and h[C + 1:].max(initial=-np.inf) < h[C]:
                add("Mitigation Block", "bear", min(o[C], c[C]), h[C], C)
    for k in range(1, len(sl)):
        A, C = sl[k - 1], sl[k]
        if l[C] > l[A]:
            mids = [s for s in sh if A < s < C]
            if mids and (c[C:] > h[mids[-1]]).any() and l[C + 1:].min(initial=np.inf) > l[C]:
                add("Mitigation Block", "bull", l[C], max(o[C], c[C]), C)
    seen, uniq = set(), []
    for x in out:
        key = (x["kind"], x["side"], round(x["lo"], 2), round(x["hi"], 2))
        if key not in seen:
            seen.add(key)
            uniq.append(x)
    return uniq


def liquidity_pools(df, tf, tol_pips=15):
    """Equal highs (buy-side liquidity) and equal lows (sell-side liquidity) still untaken."""
    out = []
    if df is None or len(df) < 10:
        return out
    sh, sl = swings(df, 2)
    h, l = df["high"].values, df["low"].values
    tol = tol_pips * PIP
    for arr, idx, side, name in ((h, sh, "bear", "Equal Highs · buy stops"), (l, sl, "bull", "Equal Lows · sell stops")):
        for a_, b_ in zip(idx, idx[1:]):
            if abs(arr[a_] - arr[b_]) <= tol:
                lvl = max(arr[a_], arr[b_]) if side == "bear" else min(arr[a_], arr[b_])
                after = arr[b_ + 1:]
                taken = (after > lvl).any() if side == "bear" else (after < lvl).any()
                if not taken:
                    out.append({"tf": tf, "kind": name, "side": side, "lo": float(lvl), "hi": float(lvl),
                                "time": df.index[b_], "i": b_})
    return out


TF_RANK = {"1M": 0, "1W": 1, "1D": 2, "4h": 3, "1h": 4, "15m": 5}


def matrix(arrays, price, per_tf=3):
    """Split into premium (above price) and discount (below price): nearest few per timeframe, higher timeframes first."""
    def pick(lst, key):
        res = []
        for t in sorted(set(x["tf"] for x in lst), key=lambda t: TF_RANK.get(t, 9)):
            res += sorted([x for x in lst if x["tf"] == t], key=key)[:per_tf]
        return res
    prem = pick([x for x in arrays if x["lo"] > price], lambda x: x["lo"])
    disc = pick([x for x in arrays if x["hi"] < price], lambda x: -x["hi"])
    inside = [x for x in arrays if x["lo"] <= price <= x["hi"]]
    return prem, disc, inside


def nearest(lst, price, above, n):
    if above:
        return sorted([x for x in lst if x["lo"] > price], key=lambda x: x["lo"])[:n]
    return sorted([x for x in lst if x["hi"] < price], key=lambda x: -x["hi"])[:n]


def dedupe_levels(lst, tol=0.5):
    """Same liquidity level seen on several timeframes -> keep the highest timeframe."""
    out = []
    for x in sorted(lst, key=lambda x: TF_RANK.get(x["tf"], 9)):
        if not any(abs(x["lo"] - y["lo"]) <= tol for y in out):
            out.append(x)
    return out


def last_traded(arrays, df):
    """Which side of the matrix was traded to most recently -> the opposite side is sought next."""
    best, side = None, None
    for x in arrays:
        hit = df[(df["high"] >= x["lo"]) & (df["low"] <= x["hi"])]
        hit = hit[hit.index > x["time"]]
        if len(hit) and (best is None or hit.index[-1] > best):
            best, side = hit.index[-1], x
    return side, best


# ================================================================ BIAS / MWD
def mwd_text(m, w, d):
    s = lambda v: "Bullish" if v > 0 else "Bearish" if v < 0 else "Neutral"
    if m < 0 and w < 0 and d < 0:
        return "Bearish MWD: sell Daily + 4H bearish premium arrays."
    if m < 0 and w < 0 and d > 0:
        return "Bearish MWD sequential (M- W- D+): sell Daily premium arrays nested in Weekly premium arrays; sell 4H premium arrays at Daily / nested in Weekly."
    if m < 0 and w > 0 and d > 0:
        return "Bearish MWD sequential (M- W+ D+): sell Daily premium arrays nested in Monthly premium arrays; sell 4H premium arrays at Weekly / nested in Monthly."
    if m > 0 and w > 0 and d > 0:
        return "Bullish MWD: buy Daily + 4H bullish discount arrays."
    if m > 0 and w > 0 and d < 0:
        return "Bullish MWD sequential (M+ W+ D-): buy Daily discount arrays nested in Weekly discount arrays; buy 4H discount arrays at Daily / nested in Weekly."
    if m > 0 and w < 0 and d < 0:
        return "Bullish MWD sequential (M+ W- D-): buy Daily discount arrays nested in Monthly discount arrays; buy 4H discount arrays at Weekly / nested in Monthly."
    return f"Mixed MWD (M {s(m)}, W {s(w)}, D {s(d)}): no clean sequential – wait for alignment."


def breaker_warning(df, name):
    """'Avoid selling premium arrays if it just posted a lower low and rejected - as a bullish breaker' (and mirror)."""
    if df is None or len(df) < 3:
        return None
    p, c = df.iloc[-3], df.iloc[-2]          # last two completed bars
    if c["low"] < p["low"] and c["close"] > p["low"]:
        return f"{name} just posted a lower low and rejected (bullish breaker) → AVOID selling {name} premium arrays"
    if c["high"] > p["high"] and c["close"] < p["high"]:
        return f"{name} just posted a higher high and rejected (bearish breaker) → AVOID buying {name} discount arrays"
    return None


# ================================================================ TIME / DAILY RANGE
def tday(ts):
    """IPDA trading day: a new day starts 18:00 New York (Sunday evening belongs to Monday)."""
    return (ts + timedelta(hours=6)).date()


def day_levels(m15, h1):
    """Daily range framework levels for the current (or last) trading day."""
    td = pd.Series([tday(t) for t in m15.index], index=m15.index)
    today = td.iloc[-1]
    days = sorted(set(td))
    prev = days[-2] if len(days) > 1 else today
    t0 = datetime(today.year, today.month, today.day, tzinfo=NY)
    p0 = datetime(prev.year, prev.month, prev.day, tzinfo=NY)
    eve = t0 - timedelta(days=1) if today.weekday() != 0 else t0 - timedelta(days=1)  # Sunday evening for Monday
    cur = m15[td == today]
    prv = m15[td == prev]
    L = {"today": today, "prev": prev, "cur": cur}
    L["price"] = float(m15["close"].iloc[-1])
    # IPDA true day open = midnight New York
    mid = m15[(m15.index >= t0) & (m15.index < t0 + timedelta(minutes=15))]
    L["tdo"] = float(mid["open"].iloc[0]) if len(mid) else None
    # 0 GMT open (Asian open scalp)
    g0 = datetime(today.year, today.month, today.day, tzinfo=UTC)
    g = m15[(m15.index >= g0 - timedelta(days=1)) & (m15.index < g0 - timedelta(days=1) + timedelta(minutes=15))]
    g = g if len(g) else m15[(m15.index >= g0) & (m15.index < g0 + timedelta(minutes=15))]
    L["gmt0"] = float(g["open"].iloc[0]) if len(g) else None
    # Sunday open of this week
    wk = [d for d in days if d.isocalendar()[1] == today.isocalendar()[1] and d.year == today.year]
    w_bars = m15[td.isin(wk)]
    L["week"] = w_bars
    L["sunday_open"] = float(w_bars["open"].iloc[0]) if len(w_bars) else None
    # Asian range 20:00 -> 00:00 New York
    a = m15[(m15.index >= eve.replace(hour=20)) & (m15.index < t0)]
    L["asia_hi"], L["asia_lo"] = (float(a["high"].max()), float(a["low"].min())) if len(a) else (None, None)
    # CBDR 14:00 -> 20:00 previous day
    cb = m15[(m15.index >= eve.replace(hour=14)) & (m15.index < eve.replace(hour=20))]
    L["cbdr_hi"], L["cbdr_lo"] = (float(cb["high"].max()), float(cb["low"].min())) if len(cb) else (None, None)
    # previous day high / low and previous day New York session high / low (07:00-16:00)
    L["pdh"], L["pdl"] = (float(prv["high"].max()), float(prv["low"].min())) if len(prv) else (None, None)
    L["pdc"] = float(prv["close"].iloc[-1]) if len(prv) else None
    pny = prv[(prv.index >= p0.replace(hour=7)) & (prv.index < p0.replace(hour=16))]
    L["pny_hi"], L["pny_lo"] = (float(pny["high"].max()), float(pny["low"].min())) if len(pny) else (None, None)
    # today's high / low and when
    L["hod"], L["lod"] = float(cur["high"].max()), float(cur["low"].min())
    L["hod_t"], L["lod_t"] = cur["high"].idxmax(), cur["low"].idxmin()
    # London (02:00-05:00) and New York (07:00-10:00) killzone highs / lows today
    for k, (s, e) in {"lon": (2, 5), "ny": (7, 10)}.items():
        z = cur[(cur.index >= t0.replace(hour=s)) & (cur.index < t0.replace(hour=e))]
        L[k + "_hi"], L[k + "_lo"] = (float(z["high"].max()), float(z["low"].min())) if len(z) else (None, None)
    # 5 day ADR from completed trading days (1h data)
    hd = pd.Series([tday(t) for t in h1.index], index=h1.index)
    dr = h1.groupby(hd.values).agg(high=("high", "max"), low=("low", "min"))
    dr = dr[dr.index < today]
    L["adr"] = float((dr["high"] - dr["low"]).tail(5).mean()) if len(dr) else None
    if L["adr"]:
        L["adr_hi"] = L["lod"] + L["adr"]
        L["adr_lo"] = L["hod"] - L["adr"]
        L["adr_used"] = (L["hod"] - L["lod"]) / L["adr"] * 100
    # intra-week high / low before today
    before = w_bars[td.loc[w_bars.index] < today] if len(w_bars) else w_bars
    L["iw_hi"] = float(before["high"].max()) if len(before) else None
    L["iw_lo"] = float(before["low"].min()) if len(before) else None
    L["now"] = m15.index[-1]
    return L


def session_now(t=None):
    t = t or datetime.now(NY)
    h = t.hour + t.minute / 60
    if 20 <= h or h < 0.0001:
        return "Asian Range (20:00-00:00)"
    if 2 <= h < 5:
        return "London Killzone (02:00-05:00)"
    if 7 <= h < 10:
        return "New York Killzone (07:00-10:00)"
    if 10 <= h < 12:
        return "London Close (10:00-12:00)"
    if 14 <= h < 20:
        return "CBDR (14:00-20:00)"
    return "Between killzones"


# ================================================================ WEEKLY PROFILES
def week_table(L):
    w = L["week"]
    if not len(w):
        return [], None, None
    td = [tday(t) for t in w.index]
    g = w.groupby(td).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    rows = []
    for d, r in g.iterrows():
        rows.append({"day": DAYS[d.weekday()] if d.weekday() < 5 else str(d), "date": d, **r.to_dict()})
    hi_day = max(rows, key=lambda x: x["high"])["day"]
    lo_day = min(rows, key=lambda x: x["low"])["day"]
    return rows, hi_day, lo_day


def weekly_profile(L, wbias, prem, disc, d_arrays):
    """Which weekly range profile is forming + what to expect today and next days."""
    rows, hi_day, lo_day = week_table(L)
    today = DAYS[L["today"].weekday()] if L["today"].weekday() < 5 else "Weekend"
    notes = []
    sun = L["sunday_open"]
    p = L["price"]
    if sun:
        if wbias > 0:
            notes.append(f"Sunday open filter (bullish week): Sunday open {sun:,.2f}. "
                         + ("Price traded below it early in the week ✔. " if any(r["low"] < sun for r in rows[:2]) else "")
                         + ("Price ABOVE Sunday open → look to BUY day trades" if p > sun else "Price below Sunday open → wait")
                         + " until a HTF PD array is traded to.")
        elif wbias < 0:
            notes.append(f"Sunday open filter (bearish week): Sunday open {sun:,.2f}. "
                         + ("Price BELOW Sunday open → look to SELL day trades" if p < sun else "Price above Sunday open → wait")
                         + " until a HTF PD array is traded to.")
    mon_wed = [r for r in rows if r["day"] in ("Monday", "Tuesday", "Wednesday")]
    rng_mw = (max(r["high"] for r in mon_wed) - min(r["low"] for r in mon_wed)) if mon_wed else 0
    consolid = bool(L["adr"]) and len(mon_wed) == 3 and rng_mw < 1.5 * L["adr"]
    profile = "Not clear yet"
    expect = {}
    if wbias < 0:
        if hi_day == "Tuesday" and today in ("Wednesday", "Thursday", "Friday"):
            profile = "Classic Tuesday High of Week (bearish) – in play"
        elif today in ("Monday", "Tuesday"):
            profile = "Classic Tuesday High of Week (bearish) – anticipated"
        if consolid and today in ("Thursday", "Friday"):
            profile = "Consolidation Thursday Reversal (bearish) – watch run of intra-week HIGH"
        expect = {
            "Monday": "Hovers BELOW a HTF premium array (manipulation). Do not chase.",
            "Tuesday": "London or New York drive HIGHER into the HTF premium array = High of Week. Sell there.",
            "Wednesday": "Decline from Tuesday high toward discount arrays.",
            "Thursday": "Decline continues into the discount array / low of week. If Mon-Wed consolidated: run of intra-week high on news ~14:00 NY (turtle soup) then reversal lower.",
            "Friday": "Small bounce off the low – take profits.",
        }
    elif wbias > 0:
        if lo_day == "Wednesday" and today in ("Thursday", "Friday"):
            profile = "Wednesday Low of Week (bullish) – in play"
        elif today in ("Monday", "Tuesday", "Wednesday"):
            profile = "Wednesday Low of Week (bullish) – anticipated (Mon/Tue can be down days)"
        if consolid and today in ("Thursday", "Friday"):
            profile = "Consolidation Thursday Reversal (bullish) – watch run of intra-week LOW"
        if len(mon_wed) >= 2 and mon_wed[0]["close"] > mon_wed[0]["open"] and consolid and today in ("Wednesday", "Thursday", "Friday"):
            profile = "Consolidation Midweek Rally (bullish) – expansion above intra-week high on news"
        expect = {
            "Monday": "Hovers ABOVE a HTF discount array. Market rallies first (impulse swing).",
            "Tuesday": "Still hovering above the discount array / retracement begins.",
            "Wednesday": "London or New York drop INTO the HTF discount array = Low of Week (killzone). Buy there.",
            "Thursday": "Expansion higher. If Mon-Wed consolidated: run of intra-week low on FOMC/NFP ~14:00 NY (turtle soup long) then rally.",
            "Friday": "Expansion to higher highs / premium array + fib 1.27 or 1.68.",
        }
    # midweek rally fib projection: Monday low (swing) to Tuesday high (fulcrum)
    fib = None
    if len(rows) >= 2:
        lo0, hi0 = rows[0]["low"], max(r["high"] for r in rows[:2])
        rng = hi0 - lo0
        fib = {"1.27": hi0 + 0.27 * rng, "1.68": hi0 + 0.68 * rng, "base": lo0, "fulcrum": hi0}
    return {"rows": rows, "hi_day": hi_day, "lo_day": lo_day, "today": today, "profile": profile,
            "expect": expect, "notes": notes, "consolid": consolid, "fib": fib}


# ================================================================ ENTRY ENGINE (Sentiment Effect)
def touched(df, arrs):
    return [x for x in arrs if ((df["high"] >= x["lo"]) & (df["low"] <= x["hi"])).any()]


def entry_plan(L, m15, dbias, h4bias, d_arr, h4_arr, a15, h1_arr, dr_d, brk, weekday, season=None, w_arr=None):
    """Long / short day-trade checklist exactly as the slides describe."""
    plans = []
    cur = L["cur"]
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    after = cur[cur.index >= t0]
    wr = williams_r(m15)
    p = L["price"]
    adr = L.get("adr") or 0
    htf = d_arr + h4_arr
    for side in ("BUY", "SELL"):
        bull = side == "BUY"
        chk = []
        dir_ok = (dbias > 0 or h4bias > 0) if bull else (dbias < 0 or h4bias < 0)
        chk.append(("Daily or 4H direction " + ("bullish" if bull else "bearish") + " (highest importance)", dir_ok, True))
        in_play = [x for x in htf if x["side"] == ("bull" if bull else "bear")]
        recent = touched(cur, in_play)
        zone_ok = bool(recent) or (dr_d["zone"] == ("Discount" if bull else "Premium"))
        chk.append((("Daily / min 4H DISCOUNT array in play" if bull else "Daily / min 4H PREMIUM array in play"), zone_ok, True))
        opp = sorted([x for x in htf if (x["lo"] > p if bull else x["hi"] < p)],
                     key=lambda x: (x["lo"] - p) if bull else (p - x["hi"]))
        room = (opp[0]["lo"] - p) if (opp and bull) else ((p - opp[0]["hi"]) if opp else 0)
        chk.append((f"Sufficient room to opposing D/4H array ({room / PIP:,.0f} pips)", room >= 0.5 * adr if adr else room > 0, True))
        if L["tdo"] is not None and L["asia_lo"] is not None and len(after):
            if bull:
                raid = after["low"].min() < min(L["tdo"], L["asia_lo"])
            else:
                raid = after["high"].max() > max(L["tdo"], L["asia_hi"])
        else:
            raid = False
        chk.append(("Price " + ("DECLINED under the Opening Price (00:00) AND the Asian Range LOW" if bull
                                else "RALLIED above the Opening Price (00:00) AND the Asian Range HIGH"), raid, True))
        ext_t = (after["low"].idxmin() if bull else after["high"].idxmax()) if len(after) else None
        ext = (after["low"].min() if bull else after["high"].max()) if len(after) else None
        arr15 = [x for x in a15 if x["side"] == ("bull" if bull else "bear")]
        hit15 = [x for x in arr15 if ext is not None and x["lo"] <= ext <= x["hi"] + 3 * PIP and x["time"] < ext_t] if ext_t is not None else []
        chk.append(("Raid reached a logical 15m " + ("DISCOUNT" if bull else "PREMIUM") + " array"
                    + (f" ({hit15[0]['kind']})" if hit15 else ""), bool(hit15), True))
        wr_at = float(wr.loc[ext_t]) if ext_t is not None and ext_t in wr.index and not np.isnan(wr.loc[ext_t]) else None
        sent_ok = wr_at is not None and (wr_at <= -80 if bull else wr_at >= -20)
        chk.append((f"Short-term sentiment most {'BEARISH' if bull else 'BULLISH'} at the raid (W%R10 = "
                    + (f"{wr_at:.0f})" if wr_at is not None else "n/a)"), sent_ok, True))
        hover = 0
        if ext_t is not None:
            post = m15[m15.index > ext_t]
            band = 0.25 * (L["adr"] or atr(m15) * 4)
            hover = int(((post["low"] - ext).abs() < band).sum()) if bull else int(((ext - post["high"]).abs() < band).sum())
            left = (post["close"].iloc[-1] > ext + band) if (bull and len(post)) else ((post["close"].iloc[-1] < ext - band) if len(post) else False)
        else:
            left = False
        chk.append((f"Price left the array sharply (hovered {hover} bars – the longer, the lower the odds)", bool(left) and hover <= 6, False))
        kz = ext_t is not None and (2 <= ext_t.hour < 5 or 7 <= ext_t.hour < 10)
        chk.append(("Raid formed inside London (02-05) or New York (07-10) killzone", kz, False))
        # nested: the HTF array in play sits at / inside a higher timeframe array of the same side
        outer = [x for x in (w_arr or []) + d_arr if x["side"] == ("bull" if bull else "bear")]
        nested = any(o_["lo"] - 3 * PIP <= x["hi"] and x["lo"] <= o_["hi"] + 3 * PIP and o_["tf"] != x["tf"]
                     for x in recent for o_ in outer)
        chk.append(("4H/Daily array nested in a Daily/Weekly " + ("discount" if bull else "premium") + " array", nested, False))
        if season:
            sk = season.get("quarter")
            if sk in ("Bullish", "Bearish"):
                chk.append((f"Current / new quarter expected {sk} (your setting)", sk == ("Bullish" if bull else "Bearish"), False))
            sz = season.get("season")
            if sz in ("Bullish", "Bearish"):
                chk.append((f"Seasonal tendency {sz} (your setting · not required)", sz == ("Bullish" if bull else "Bearish"), False))
        if not bull:
            chk.append(("Ideal shorting day: Monday / Tuesday / Wednesday", weekday in (0, 1, 2), False))
        cb = (L["cbdr_hi"] - L["cbdr_lo"]) / PIP if L["cbdr_hi"] else None
        if not bull:
            chk.append((f"CBDR less than 40 pips ideally ({cb:,.0f} pips)" if cb else "CBDR n/a", bool(cb and cb < 40), False))
        warn = [b for b in brk if b and (("AVOID selling" in b) if not bull else ("AVOID buying" in b))]
        chk.append(("No breaker warning against this side" + (f": {warn[0]}" if warn else ""), not warn, True))
        req = all(ok for _, ok, r in chk if r)
        score = sum(ok for _, ok, _ in chk)
        sig = None
        if ext is not None:
            entry = (hit15[0]["hi"] if bull else hit15[0]["lo"]) if hit15 else p
            sl = ext - 3 * PIP if bull else ext + 3 * PIP
            risk = abs(entry - sl) or PIP
            tgts = []
            if adr:
                tgts.append(("5-day ADR " + ("high" if bull else "low"), L["lod"] + adr if bull else L["hod"] - adr))
            nxt = sorted([x for x in h1_arr + h4_arr if (x["lo"] > entry if bull else x["hi"] < entry) and x["side"] == ("bear" if bull else "bull")],
                         key=lambda x: (x["lo"] - entry) if bull else (entry - x["hi"]))
            if nxt:
                tgts.append((f"next {nxt[0]['tf']} {'premium' if bull else 'discount'} array ({nxt[0]['kind']})",
                             nxt[0]["lo"] if bull else nxt[0]["hi"]))
            if opp:
                tgts.append((f"opposing {opp[0]['tf']} {opp[0]['kind']}", opp[0]["lo"] if bull else opp[0]["hi"]))
            tgts = [t for t in tgts if (t[1] > entry if bull else t[1] < entry)]
            tgts = sorted(tgts, key=lambda t: t[1], reverse=not bull)[:3]
            sig = {"entry": entry, "sl": sl, "tps": tgts, "risk": risk, "time": ext_t,
                   "rr": (abs(tgts[-1][1] - entry) / risk) if tgts else None,
                   "adr_stop": (entry - adr if bull else entry + adr) if adr else None}
        # Optimal Trade Entry: 62% / 70.5% / 79% retracement of the swing that left the raid
        ote = None
        if ext_t is not None:
            post = m15[m15.index > ext_t]
            if len(post) >= 2:
                far = post["high"].max() if bull else post["low"].min()
                rng = (far - ext) if bull else (ext - far)
                if rng > 0.15 * (adr or atr(m15) * 4):
                    lv = lambda f: far - f * rng if bull else far + f * rng
                    ote = {"62": lv(0.62), "705": lv(0.705), "79": lv(0.79), "swing": far,
                           "now_in": (lv(0.79) <= p <= lv(0.62)) if bull else (lv(0.62) <= p <= lv(0.79))}
        if sig and ote:
            sig["ote"] = ote
        # state of this side: INVALID / FORMING / ALMOST / VALID / INVALIDATED
        failed = [txt for txt, ok, r in chk if r and not ok]
        if not dir_ok:
            state, msg = "INVALID", "Daily/4H order flow is not " + ("bullish" if bull else "bearish")
        elif warn:
            state, msg = "INVALID", warn[0]
        elif not raid:
            trig = (min(L["tdo"], L["asia_lo"]) if bull else max(L["tdo"], L["asia_hi"])) if (L["tdo"] and L["asia_lo"]) else None
            cand = sorted([x for x in arr15 if (x["hi"] < trig if bull else x["lo"] > trig)],
                          key=lambda x: -x["hi"] if bull else x["lo"])[:1] if trig else []
            state = "FORMING"
            msg = (f"{side} setup can form if price {'drops below' if bull else 'rallies above'} {trig:,.2f} "
                   f"({'opening price / Asian low' if bull else 'opening price / Asian high'})"
                   + (f" into the 15m {cand[0]['kind']} {cand[0]['lo']:,.2f}–{cand[0]['hi']:,.2f}" if cand else "")
                   + " with W%R " + ("below -80" if bull else "above -20") + ".") if trig else "Waiting for the opening price / Asian range."
        elif not req:
            state, msg = "ALMOST", "Raid done, missing: " + "; ".join(failed)
        else:
            state, msg = "VALID", "All required ICT conditions met"
            if sig and ((bull and m15["low"][m15.index > ext_t].min() < sig["sl"]) or
                        (not bull and m15["high"][m15.index > ext_t].max() > sig["sl"])):
                state, msg = "INVALIDATED", "Price traded through the stop – setup failed"
        grade = "A+" if req and score == len(chk) else "A" if req else "B" if score >= len(chk) - 3 else "—"
        plans.append({"side": side, "chk": chk, "valid": state == "VALID", "score": score, "n": len(chk), "sig": sig,
                      "grade": grade, "state": state, "msg": msg, "ote": ote})
    return plans


def swing_plan(bm, arr, L, h1):
    """ICT swing trading model (hold 1-2 days): MWD sequential decides the side, enter at a 4H (or Daily) PD array
    nested in a Daily/Weekly array of the same side, execute on the 1H, target the opposing PD array."""
    m, w, d = bm["1M"], bm["1W"], bm["1D"]
    p = L["price"]
    adr = L.get("adr") or atr(h1) * 6
    if m < 0 and (d < 0 or w < 0):
        side = "SELL"
    elif m > 0 and (d > 0 or w > 0):
        side = "BUY"
    elif w and d and (w > 0) == (d > 0):
        side = "BUY" if w > 0 else "SELL"
    else:
        return {"state": "INVALID", "side": None, "msg": "MWD not aligned – no holding trade (wait for Monthly/Weekly/Daily sequence)."}
    bull = side == "BUY"
    want = "bull" if bull else "bear"
    entry_arrs = [x for x in arr["4h"] + arr["1D"] if x["side"] == want and "Equal" not in x["kind"]]
    outer = [x for x in arr["1W"] + arr["1D"] if x["side"] == want]
    def is_nested(x):
        return any(o["tf"] != x["tf"] and o["lo"] - 3 * PIP <= x["hi"] and x["lo"] <= o["hi"] + 3 * PIP for o in outer)
    cands = [x for x in entry_arrs if is_nested(x)] or entry_arrs
    if bull:
        cands = sorted([x for x in cands if x["lo"] <= p + 0.1 * adr], key=lambda x: -x["hi"])
    else:
        cands = sorted([x for x in cands if x["hi"] >= p - 0.1 * adr], key=lambda x: x["lo"])
    if not cands:
        return {"state": "INVALID", "side": side, "msg": f"No 4H/Daily {'discount' if bull else 'premium'} array to {'buy' if bull else 'sell'} from right now."}
    z = cands[0]
    nest = is_nested(z)
    inside = z["lo"] - 0.1 * adr <= p <= z["hi"] + 0.1 * adr
    rec = h1.tail(12)
    h1s, _ = bias(h1.tail(80))
    confirm = (h1s > 0) if bull else (h1s < 0)
    reacted = ((rec["low"] <= z["hi"]).any() and p > z["hi"] - 0.2 * (z["hi"] - z["lo"] + PIP)) if bull else \
              ((rec["high"] >= z["lo"]).any() and p < z["lo"] + 0.2 * (z["hi"] - z["lo"] + PIP))
    sl = (z["lo"] - 0.1 * adr) if bull else (z["hi"] + 0.1 * adr)
    entry = z["mt"] if "mt" in z else (z["hi"] if bull else z["lo"])
    risk = abs(entry - sl) or PIP
    opp = sorted([x for x in arr["1D"] + arr["4h"] + arr["1W"] if x["side"] == ("bear" if bull else "bull") and
                  "Equal" not in x["kind"] and ((x["lo"] - entry) if bull else (entry - x["hi"])) >= risk],
                 key=lambda x: (x["lo"] - entry) if bull else (entry - x["hi"]))
    tps = [(f"opposing {o['tf']} {o['kind']}", o["lo"] if bull else o["hi"]) for o in opp[:3]]
    plan = {"side": side, "zone": z, "nested": nest, "entry": entry, "sl": sl, "tps": tps, "risk": risk,
            "rr": (abs(tps[-1][1] - entry) / risk) if tps else None}
    brk = breaker_warning(h1.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna(), "Daily")
    if brk and (("AVOID selling" in brk) if not bull else ("AVOID buying" in brk)):
        return {**plan, "state": "INVALID", "msg": brk}
    if inside and reacted and confirm:
        plan.update(state="VALID", msg=f"Price reacted at the {z['tf']} {z['kind']} and the 1H confirms – holding trade valid (1–2 days, to the opposing array).")
    elif inside:
        plan.update(state="ALMOST", msg=f"Price is AT the {z['tf']} {z['kind']} – wait for the 1H to turn {'bullish' if bull else 'bearish'} before entering.")
    else:
        plan.update(state="FORMING", msg=f"Holding {side} can form when price reaches the {z['tf']} {z['kind']} "
                                         f"{z['lo']:,.2f}–{z['hi']:,.2f}{' (nested in HTF array)' if nest else ''}.")
    return plan


def ny_expansion(L, m5):
    """20 Pips Per Day – Trading the New York Expansion (5m timing, target 20 pips fixed, stop 20 pips).
    BUY: London posted the daily low, 5-day ADR pending, NY (up to 10:00) probes a short-term low formed in the NY open.
    SELL: mirror with London daily high and a probe of a NY short-term high."""
    out = []
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    ny = m5[(m5.index >= t0.replace(hour=7)) & (m5.index < t0.replace(hour=10))]
    adr_pending = bool(L.get("adr")) and L["adr_used"] < 100
    for side in ("BUY", "SELL"):
        bull = side == "BUY"
        ext_t = L["lod_t"] if bull else L["hod_t"]
        london = ext_t is not None and 2 <= ext_t.hour < 7
        ok_pre = london and adr_pending
        why = ("London posted the daily " + ("low" if bull else "high")) if london else ("London has NOT posted the daily " + ("low" if bull else "high"))
        why += " · ADR pending" if adr_pending else " · ADR already reached"
        if not ok_pre:
            out.append({"side": side, "state": "INVALID", "msg": "NY expansion 20 pips: " + why})
            continue
        if len(ny) < 5:
            out.append({"side": side, "state": "FORMING", "msg": f"NY expansion {side} (07:00–10:00): {why}. Waiting for New York to "
                        + ("probe a short-term low." if bull else "probe a short-term high.")})
            continue
        sh, sl = swings(ny, 2)
        pts = sl if bull else sh
        sig = None
        for i in pts:
            lvl = ny["low"].iloc[i] if bull else ny["high"].iloc[i]
            after = ny.iloc[i + 3:]
            probe = after[after["low"] < lvl] if bull else after[after["high"] > lvl]
            if len(probe):
                k = probe.index[0]
                back = ny[ny.index >= k]
                cl = back[back["close"] > lvl] if bull else back[back["close"] < lvl]
                if len(cl):
                    e = float(cl["close"].iloc[0])
                    sig = {"entry": e, "sl": e - 20 * PIP if bull else e + 20 * PIP,
                           "tp": e + 20 * PIP if bull else e - 20 * PIP, "time": cl.index[0], "level": float(lvl)}
        if sig:
            out.append({"side": side, "state": "VALID", "sig": sig,
                        "msg": f"NY probed the short-term {'low' if bull else 'high'} {sig['level']:,.2f} and closed back – {side} 20 pips."})
        elif L["now"].hour >= 10:
            out.append({"side": side, "state": "INVALID", "msg": f"NY expansion {side}: no probe before 10:00 – window passed for today."})
        else:
            lvl = (ny["low"].iloc[pts[-1]] if bull else ny["high"].iloc[pts[-1]]) if pts else None
            out.append({"side": side, "state": "FORMING",
                        "msg": f"NY expansion {side}: {why}. Setup forms if NY probes the short-term "
                               + ("low" if bull else "high") + (f" {lvl:,.2f}" if lvl else "") + " (5m timing) before 10:00."})
    return out


# ================================================================ REVERSALS / CONSOLIDATION / SESSIONS
def near_array(level, arrays, side, tol):
    return [x for x in arrays if x["side"] == side and x["lo"] - tol <= level <= x["hi"] + tol]


def reversals(L, arrays, w1, d1):
    """The eight reversals that can be effectively traded. Raid + rejection + PD array confluence."""
    cur = L["cur"]
    p = L["price"]
    tol = 0.15 * (L["adr"] or 10)
    out = []

    def row(name, lvl, side):
        if lvl is None or not len(cur):
            out.append((name, None, "n/a", False))
            return
        raided = (cur["high"].max() > lvl) if side == "bear" else (cur["low"].min() < lvl)
        back = (p < lvl) if side == "bear" else (p > lvl)
        conf = near_array(lvl, arrays, side, tol)
        stt = ("RAIDED + back inside" if raided and back else "RAIDED, not back yet" if raided else "waiting")
        ok = raided and back and bool(conf)
        out.append((name, lvl, stt + (f" · confluence: {conf[0]['tf']} {conf[0]['kind']}" if conf else " · no PD array confluence"), ok))

    row("1. Previous Day's High – raid buy stops & reverse (SELL)", L["pdh"], "bear")
    row("2. Previous Day's Low – raid sell stops & reverse (BUY)", L["pdl"], "bull")
    row("3. Intra-Week High – raid buy stops & reverse (SELL)", L["iw_hi"], "bear")
    row("4. Intra-Week Low – raid sell stops & reverse (BUY)", L["iw_lo"], "bull")
    pw = w1.iloc[-2] if w1 is not None and len(w1) > 2 else None
    row("5. Intermediate Term High (previous week or older) – raid & reverse (SELL)", float(pw["high"]) if pw is not None else None, "bear")
    row("6. Intermediate Term Low (previous week or older) – raid & reverse (BUY)", float(pw["low"]) if pw is not None else None, "bull")
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    ny = cur[(cur.index >= t0.replace(hour=7)) & (cur.index < t0.replace(hour=10))]
    if len(ny) and L["lon_hi"]:
        if ny["high"].max() > L["lon_hi"] and p < L["lon_hi"]:
            out.append(("7. New York Session Reversal", L["lon_hi"], "NY raided the London high and reversed lower", True))
        elif ny["low"].min() < L["lon_lo"] and p > L["lon_lo"]:
            out.append(("7. New York Session Reversal", L["lon_lo"], "NY raided the London low and reversed higher", True))
        else:
            out.append(("7. New York Session Reversal", None, "no NY raid of London high/low yet", False))
    else:
        out.append(("7. New York Session Reversal", None, "waiting for 07:00-10:00", False))
    lc = cur[(cur.index >= t0.replace(hour=10)) & (cur.index < t0.replace(hour=12))]
    if len(lc) and len(cur[cur.index < t0.replace(hour=10)]):
        pre = cur[cur.index < t0.replace(hour=10)]
        up = pre["close"].iloc[-1] > pre["open"].iloc[0]
        rev = (lc["close"].iloc[-1] < lc["open"].iloc[0]) if up else (lc["close"].iloc[-1] > lc["open"].iloc[0])
        out.append(("8. London Close Reversal (10:00-12:00)", None,
                    ("day was UP, London close retracing lower" if up else "day was DOWN, London close retracing higher") if rev else "no London close retracement", rev))
    else:
        out.append(("8. London Close Reversal (10:00-12:00)", None, "waiting for 10:00-12:00", False))
    return out


def consolidation(d1, dbias, h4bias, p):
    """Trading in consolidations: smart money buys under old lows / sells above old highs, fades expansions from EQ."""
    look = d1.tail(20)
    hi, lo = float(look["high"].max()), float(look["low"].min())
    eq = (hi + lo) / 2
    trend = abs(look["close"].iloc[-1] - look["close"].iloc[0]) / (hi - lo) if hi > lo else 1
    is_range = trend < 0.35
    of = dbias + h4bias
    if of > 0:
        plan = f"Daily/4H bullish: smart money BUYS the expansion BELOW a short-term low under equilibrium {eq:,.2f} (retail sells that breakout)."
    elif of < 0:
        plan = f"Daily/4H bearish: smart money SELLS the expansion ABOVE a short-term high over equilibrium {eq:,.2f} (retail buys that breakout)."
    else:
        plan = "Daily/4H order flow mixed: fade moves beyond the old range extremes only."
    return {"hi": hi, "lo": lo, "eq": eq, "is_range": is_range, "plan": plan,
            "where": "above EQ (premium)" if p > eq else "below EQ (discount)"}


def session_playbook(L, dbias, h4bias, h1_arr, h4_arr, cal):
    """Bread & butter buy / sell scalps for the Asian, London and New York sessions + ADR rules."""
    bull = (dbias + h4bias) > 0
    bear = (dbias + h4bias) < 0
    now = L["now"]
    h = now.hour + now.minute / 60
    adr = L.get("adr")
    out = []
    # Asian open
    if bear and L["gmt0"]:
        out.append(("Asian Open scalp (bearish)",
                    f"Short at / just above the 0 GMT open {L['gmt0']:,.2f}. Target 15-20 pips "
                    f"({L['gmt0'] - 1.5:,.2f} – {L['gmt0'] - 2.0:,.2f}). FULL exit, no second leg, avoid greed."))
    else:
        out.append(("Asian Open scalp", "Only when the market is bearish: short at/above the 0 GMT open, 15-20 pips, full exit."))
    # London
    if bull:
        txt = ("Bullish order flow → expect London to form the LOW of the day. "
               f"After the 00:00 open ({L['tdo']:,.2f}) a protraction lower can be scalped long from the open or just above it before 01:00. " if L["tdo"] else "")
        txt += "London Judas swing LOWER is the easiest long. 05:00-07:00 retracement into a discount array = long scalp. "
        txt += "Missed Judas? A 5-minute retracement long to scalp the rest of London to 05:00."
    elif bear:
        txt = ("Bearish order flow → expect London to form the HIGH of the day. "
               f"After the 00:00 open ({L['tdo']:,.2f}) a protraction higher can be scalped short from the open or just below it before 01:00. " if L["tdo"] else "")
        txt += "London Judas swing HIGHER is the easiest short. 05:00-07:00 retracement into a premium array = short scalp. "
        txt += "Missed Judas? A 5-minute retracement short to scalp the rest of London to 05:00."
    else:
        txt = "Order flow mixed – no London scalp bias."
    out.append(("London session scalp", txt))
    # New York
    tgt_hi = L["lod"] + adr if adr else None
    tgt_lo = L["hod"] - adr if adr else None
    if bull:
        posted = L["lon_lo"] is not None and abs(L["lod"] - L["lon_lo"]) < 1e-9
        prem = sorted([x for x in h1_arr + h4_arr if x["side"] == "bear" and x["lo"] > L["price"]], key=lambda x: x["lo"])
        txt = ("London posted the daily LOW ✔ → expect NY open to continue HIGHER" if posted else
               "London has not posted the daily low yet – once it does, expect NY open to continue HIGHER") + \
              " unless a HTF premium array was hit intraday or ADR is reached. Buy discount arrays in the NY open killzone (07-10). " \
              "Use 08:20 CME open to fade the NY Judas swing. "
        if tgt_hi:
            txt += f"Targets: 5-day ADR high {tgt_hi:,.2f}"
        if prem:
            txt += f" and next {prem[0]['tf']} premium array {prem[0]['lo']:,.2f}"
        txt += ". If ADR high is hit before 10:00 → take 80% off, leave a small runner."
    elif bear:
        posted = L["lon_hi"] is not None and abs(L["hod"] - L["lon_hi"]) < 1e-9
        disc = sorted([x for x in h1_arr + h4_arr if x["side"] == "bull" and x["hi"] < L["price"]], key=lambda x: -x["hi"])
        txt = ("London posted the daily HIGH ✔ → expect NY open to continue LOWER" if posted else
               "London has not posted the daily high yet – once it does, expect NY open to continue LOWER") + \
              " unless a HTF discount array was hit intraday or ADR is reached. Sell premium arrays in the NY open killzone (07-10). " \
              "Use 08:20 CME open to fade the NY Judas swing. "
        if tgt_lo:
            txt += f"Targets: 5-day ADR low {tgt_lo:,.2f}"
        if disc:
            txt += f" and next {disc[0]['tf']} discount array {disc[0]['hi']:,.2f}"
        txt += ". If ADR low is hit before 10:00 → take 80% off, leave a small runner."
    else:
        txt = "Order flow mixed – no NY scalp bias."
    out.append(("New York session scalp", txt))
    # IPDA true day open reset
    if L["tdo"]:
        stop = f" Stop = 5-day ADR ({adr / PIP:,.0f} pips = ${adr:,.2f})." if adr else ""
        if bull:
            out.append(("IPDA True Day Open (0 GMT) reset", f"BUY at the 00:00 open {L['tdo']:,.2f}.{stop}"))
        elif bear:
            out.append(("IPDA True Day Open (0 GMT) reset", f"SELL at the 00:00 open + 20 pips = {L['tdo'] + 20 * PIP:,.2f}.{stop}"))
    # ADR rules
    if adr:
        used = L["adr_used"]
        ny_open = datetime(L["today"].year, L["today"].month, L["today"].day, 8, 20, tzinfo=NY)
        txt = f"5-day ADR {adr:,.2f} ({adr / PIP:,.0f} pips). Today used {used:.0f}%. ADR does NOT have to fill. "
        hi_news = False
        if cal is not None and len(cal):
            later = cal[(cal["date"] > now) & (cal["date"].dt.date == now.date()) & (cal["impact"] == "High") & (cal["country"] == "USD")]
            hi_news = len(later) > 0
        if used >= 100 and now <= ny_open:
            txt += "ADR filled at/before NY open → " + ("high-impact news later today → ADR likely to be EXCEEDED." if hi_news else "watch for capitulation only on news.")
        elif used < 100 and h >= 10:
            txt += "ADR not filled at NY open – a fill during London close (10-12) is ideal."
        if adr < 60 * PIP:
            txt += " ADR under 60 pips: a large impulse swing can make the day 2× ADR."
        txt += (" In some conditions the day only runs ½ ADR; it can run 2× ADR when a long-term trend starts an"
                " intermediate swing, or when an intermediate swing completes at a HTF array on high-impact news (capitulation).")
        out.append(("Average Daily Range", txt))
    return out


def day_template(L, dbias, h4bias):
    """Up close (bullish) / down close (bearish) day: open near low, London first leg, NY continuation, high 10-12."""
    bull = (dbias + h4bias) >= 0
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    steps = []
    if L["tdo"]:
        near = abs(L["tdo"] - (L["lod"] if bull else L["hod"])) <= 0.25 * (L["adr"] or 10)
        steps.append((f"Open {L['tdo']:,.2f} at/near the {'LOW' if bull else 'HIGH'} of the day (small move beyond the open allowed)", near))
    if L["lon_hi"]:
        leg = (L["lon_hi"] > L["tdo"]) if (bull and L["tdo"]) else ((L["lon_lo"] < L["tdo"]) if L["tdo"] else False)
        steps.append((f"London open posts the initial leg {'higher' if bull else 'lower'}", leg))
    if L["ny_hi"]:
        cont = (L["ny_hi"] > L["lon_hi"]) if bull else (L["ny_lo"] < L["lon_lo"])
        steps.append((f"New York open continues {'higher' if bull else 'lower'} to 10:00", cont))
    ext_t = L["hod_t"] if bull else L["lod_t"]
    steps.append((f"{'High' if bull else 'Low'} of day forms 10:00-12:00 at 5-day ADR projection",
                  10 <= ext_t.hour < 12 if ext_t is not None else False))
    if L["now"].hour >= 12:
        off = (L["price"] < L["hod"]) if bull else (L["price"] > L["lod"])
        steps.append((f"Retrace and close off the {'high' if bull else 'low'}", off))
    return ("Up Close / Bullish Day" if bull else "Down Close / Bearish Day"), steps


# ================================================================ EXTRA (v2): IPDA four numbers + 08:20 CME rule
PIV_ORDER = ["PDH", "R3", "M5", "R2", "M4", "R1", "M3", "Central Pivot", "M2", "S1", "M1", "S2", "M0", "S3", "PDL"]


def pivots(L):
    """ICT 'Filling The Numbers' slide: previous day high/low, central pivot, R1-R3, S1-S3 and the M midpoints.
    Classic floor pivots from the previous trading day's high, low and close."""
    H, Lo, C = L.get("pdh"), L.get("pdl"), L.get("pdc")
    if H is None or Lo is None or C is None:
        return None
    P = (H + Lo + C) / 3
    R1, S1 = 2 * P - Lo, 2 * P - H
    R2, S2 = P + (H - Lo), P - (H - Lo)
    R3, S3 = H + 2 * (P - Lo), Lo - 2 * (H - P)
    return {"PDH": H, "R3": R3, "M5": (R2 + R3) / 2, "R2": R2, "M4": (R1 + R2) / 2, "R1": R1, "M3": (P + R1) / 2,
            "Central Pivot": P, "M2": (P + S1) / 2, "S1": S1, "M1": (S1 + S2) / 2, "S2": S2, "M0": (S2 + S3) / 2,
            "S3": S3, "PDL": Lo}


def pivots_filled(piv, L):
    """Which of the numbers today's range has already traded to."""
    cur = L["cur"]
    if piv is None or not len(cur):
        return {}
    hi, lo = float(cur["high"].max()), float(cur["low"].min())
    return {k: (lo <= v <= hi) for k, v in piv.items()}


def cme_rule(m1, L):
    """EXTRA rule (not in the ICT slides, popular variation of the 08:20 CME open / NY Judas swing fade):
    mark the 08:20 NY 1-minute candle open. Bearish: price runs ABOVE it after 08:20 (Judas), then in the
    NY AM silver bullet (10:00-11:00 NY) a 1m candle CLOSES BELOW it -> SELL. Bullish: mirror -> BUY."""
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    t820 = t0.replace(hour=8, minute=20)
    bar = m1[(m1.index >= t820) & (m1.index < t820 + timedelta(minutes=1))]
    if not len(bar):
        return {"level": None, "state": "WAITING", "msg": "Waiting for the 08:20 NY CME open candle (5:20 pm Dubai)."}
    lvl = float(bar["open"].iloc[0])
    judas = m1[(m1.index > t820) & (m1.index < t0.replace(hour=10))]
    sb = m1[(m1.index >= t0.replace(hour=10)) & (m1.index < t0.replace(hour=11))]
    up = len(judas) and judas["high"].max() > lvl
    dn = len(judas) and judas["low"].min() < lvl
    sig = None
    for t, r in sb.iterrows():
        if up and r["close"] < lvl:
            sig = {"side": "SELL", "time": t, "price": float(r["close"]), "sl": float(judas["high"].max())}
            break
        if dn and r["close"] > lvl:
            sig = {"side": "BUY", "time": t, "price": float(r["close"]), "sl": float(judas["low"].min())}
            break
    if sig:
        return {"level": lvl, "state": "SIGNAL", "sig": sig,
                "msg": f"{sig['side']}: 1m candle closed {'below' if sig['side'] == 'SELL' else 'above'} the 08:20 level "
                       f"{lvl:,.2f} at {sig['time'].strftime('%H:%M')} NY. Wait for the FVG retrace, stop beyond "
                       f"{sig['sl']:,.2f}. Check it agrees with your HTF bias."}
    now = L["now"]
    if now >= t0.replace(hour=11):
        return {"level": lvl, "state": "NONE", "msg": f"08:20 level {lvl:,.2f}: no 1m close through it in the 10-11 silver bullet today."}
    side = ("Price ran ABOVE it (bearish Judas) → SELL if a 1m candle closes back below it in 10:00-11:00 NY. " if up else "") + \
           ("Price ran BELOW it (bullish Judas) → BUY if a 1m candle closes back above it in 10:00-11:00 NY." if dn else "")
    return {"level": lvl, "state": "FORMING", "msg": f"08:20 CME level {lvl:,.2f}. " + (side or "No Judas move away from it yet.")}


# ================================================================ HOLDING TRADES (v3): both sides, discount <-> premium
HOLD_MAX_H = 48                  # a holding trade is kept 2 trading days at most
HOLD_MIN_RR = 1.5
HOLD_ORDER = {"VALID": 0, "ALMOST": 1, "FORMING": 2, "FAR": 3, "SKIP": 4, "AVOID": 5}


def travel_stats(h1, dist, bull, horizon=HOLD_MAX_H):
    """From the loaded 1H history: how often did price travel `dist` in this direction within `horizon` hours,
    and the median hours it took when it did. A plain base rate, not a win rate."""
    c, x = h1["close"].values, (h1["high"] if bull else h1["low"]).values
    n = len(c) - horizon
    if n < 50 or dist <= 0:
        return None, None
    w = np.lib.stride_tricks.sliding_window_view(x[1:], horizon)[:n]
    hit = (w >= c[:n, None] + dist) if bull else (w <= c[:n, None] - dist)
    ok = hit.any(axis=1)
    return float(ok.mean() * 100), (float(np.median(hit[ok].argmax(axis=1) + 1)) if ok.any() else None)


def hold_range(h1, days=5):
    """High / low / equilibrium of the last 5 trading days: below 50% = discount, above = premium."""
    td = np.array([tday(t) for t in h1.index])
    r = h1[np.isin(td, sorted(set(td))[-days:])]
    hi, lo = float(r["high"].max()), float(r["low"].min())
    return {"hi": hi, "lo": lo, "eq": (hi + lo) / 2}


def next_pool(h1, bull, ref):
    """Nearest 1H swing low below (BUY) / swing high above (SELL) whose stops are still untaken."""
    d = h1.tail(160)
    sh, sl = swings(d, 2)
    h, l = d["high"].values, d["low"].values
    if bull:
        v = [l[k] for k in sl if l[k] < ref and l[k + 1:].min(initial=np.inf) > l[k]]
        return float(max(v)) if v else None
    v = [h[k] for k in sh if h[k] > ref and h[k + 1:].max(initial=-np.inf) < h[k]]
    return float(min(v)) if v else None


def hold_trigger(h1, bull, rg, arrs, adr):
    """Discount / premium PD array touched -> 1H structure shift -> fair value gap, on completed 1H candles of the last
    36 hours. A liquidity sweep is a bonus for holding trades, not a requirement."""
    d = h1.iloc[:-1].tail(160)
    o_, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    n = len(d)
    if n < 60:
        return None
    s = n - 36
    i = s + int(l[s:].argmin() if bull else h[s:].argmax())
    ext = float(l[i] if bull else h[i])
    if (ext > rg["eq"]) if bull else (ext < rg["eq"]):
        return None                                                   # extreme is not in discount / premium
    sh, sl = swings(d, 2)
    pools = [k for k in (sl if bull else sh) if k <= i - 3 and
             ((l[k] > ext and l[k + 1:i].min(initial=np.inf) >= l[k]) if bull else
              (h[k] < ext and h[k + 1:i].max(initial=-np.inf) <= h[k]))]
    swept = (float(l[pools[-1]]) if bull else float(h[pools[-1]])) if pools else None
    zone = [x for x in arrs if x["time"] < d.index[i] and x["lo"] - 0.1 * adr <= ext <= x["hi"] + 0.1 * adr]
    if not zone and swept is None:
        return None                                                   # neither a PD array nor liquidity was reached
    t = {"ext": ext, "time": d.index[i], "swept": swept, "zone": zone[0] if zone else None,
         "shift": None, "fvg": None}
    ref = [k for k in (sh if bull else sl) if k < i]
    if ref:
        lvl = h[ref[-1]] if bull else l[ref[-1]]
        brk_ = [k for k in range(i + 1, n) if (c[k] > lvl if bull else c[k] < lvl)]
        if brk_:
            t["shift"], t["shift_lvl"] = d.index[brk_[0]], float(lvl)
            for k in range(n - 1, i + 1, -1):                         # latest gap left by the move, not closed through
                if bull and l[k] > h[k - 2] and c[k:].min() > h[k - 2]:
                    t["fvg"] = (float(h[k - 2]), float(l[k]))
                    break
                if not bull and h[k] < l[k - 2] and c[k:].max() < l[k - 2]:
                    t["fvg"] = (float(h[k]), float(l[k - 2]))
                    break
    return t


def holding_plans(bm, arr, L, h1, brk, dxy=0):
    """BUY from discount up to premium and SELL from premium down to discount, both searched every refresh.
    Monthly/Weekly/Daily/4H direction only labels a side with or against the trend, it no longer hides one."""
    p = L["price"]
    adr = L.get("adr") or atr(h1) * 6
    rg = hold_range(h1)
    score = sum(np.sign(bm.get(t, 0)) for t in ("1W", "1D", "4h"))
    out = []
    for side in ("BUY", "SELL"):
        bull = side == "BUY"
        want, other_ = ("bull", "bear") if bull else ("bear", "bull")
        half = "discount" if bull else "premium"
        ent = lambda x: x["mt"] if "mt" in x else (x["hi"] if bull else x["lo"])
        big = [x for t in ("1W", "1D", "4h", "1h") for x in arr[t] if x["side"] == want and x["hi"] > x["lo"]]
        small = [x for x in arr["15m"] if x["hi"] > x["lo"] and any(b["lo"] <= x["hi"] and x["lo"] <= b["hi"] for b in big)]
        # small timeframe entries count only when nested in a bigger array of the same side
        pool = [x for x in arr["1W"] + arr["1D"] + arr["4h"] + arr["1h"] + small
                if x["side"] == want and x["hi"] - x["lo"] <= 0.75 * adr and (ent(x) < rg["eq"] if bull else ent(x) > rg["eq"])]
        edge = rg["lo"] if bull else rg["hi"]
        pool.append({"tf": "1D", "kind": "5-day Low (sell stops)" if bull else "5-day High (buy stops)", "side": want,
                     "lo": edge, "hi": edge, "time": h1.index[0]})
        opp = [(f"{x['tf']} {x['kind']}", x["lo"] if bull else x["hi"]) for t in ("1W", "1D", "4h", "1h") for x in arr[t]
               if x["side"] == other_ and ((x["lo"] > rg["eq"]) if bull else (x["hi"] < rg["eq"]))]
        opp.append(("5-day high" if bull else "5-day low", rg["hi"] if bull else rg["lo"]))

        def build(entry, sl):
            risk = max(abs(entry - sl), PIP)
            d_ = lambda v: (v - entry) if bull else (entry - v)
            far = sorted([t for t in opp if d_(t[1]) >= HOLD_MIN_RR * risk], key=lambda t: d_(t[1]))
            if not far:
                return {"entry": entry, "sl": sl, "risk": risk, "tps": [], "rr": None, "pct": None, "times": []}
            main_, tps = far[0], []
            if risk <= d_(rg["eq"]) < d_(main_[1]) - PIP:
                tps.append(("equilibrium 50%", rg["eq"]))                       # shortest hold
            tps.append((f"{'premium' if bull else 'discount'} · {main_[0]}", main_[1]))
            pct = travel_stats(h1, d_(main_[1]), bull)[0]
            for n_, v in reversed(far[1:]):                                   # longest hold: farthest big array still realistic
                if n_[:2] in ("1W", "1D", "4h", "5-") and d_(v) > 1.3 * d_(main_[1]) and (travel_stats(h1, d_(v), bull)[0] or 0) >= 25:
                    tps.append((f"{'premium' if bull else 'discount'} · {n_}", v))
                    break
            return {"entry": entry, "sl": sl, "risk": risk, "tps": tps, "rr": d_(main_[1]) / risk, "pct": pct,
                    "times": [travel_stats(h1, d_(v), bull)[1] for _, v in tps]}

        def zone_levels(z):
            flat = z["lo"] == z["hi"]
            e = ent(z)
            b = (0.25 if flat else 0.1) * adr
            return e, (z["lo"] - b if bull else z["hi"] + b)

        trend = "with" if (score > 0) == bull and score else "against" if score else "mixed"
        warn = next((b for b in brk if b and ("AVOID buying" if bull else "AVOID selling") in b), None)
        trig = hold_trigger(h1, bull, rg, [x for x in pool if x["lo"] != x["hi"]], adr)
        plan = None
        if trig and trig["shift"] is not None:
            sl = trig["ext"] - 0.1 * adr if bull else trig["ext"] + 0.1 * adr
            alive = p > sl if bull else p < sl
            gap = trig["fvg"]
            entry = (gap[1] if bull else gap[0]) if gap else p
            b = build(entry, sl)
            done = b["tps"] and ((p >= b["tps"][0][1]) if bull else (p <= b["tps"][0][1]))
            if alive and b["rr"] and not done and ((entry < rg["eq"]) if bull else (entry > rg["eq"])):
                z = {"tf": "1h", "kind": "Fair Value Gap", "lo": gap[0], "hi": gap[1]} if gap else (trig["zone"] or {"tf": "1h", "kind": "sweep", "lo": trig["ext"], "hi": trig["ext"]})
                away = (p - entry) if bull else (entry - p)
                base = f"{half.capitalize()} {trig['zone']['tf'] + ' ' + trig['zone']['kind'] if trig['zone'] else 'liquidity'} reached, 1H structure shifted {'up' if bull else 'down'}"
                if gap and away <= 0.1 * adr:
                    stt, msg = "VALID", f"{base}, and price is back at the 1H fair value gap. You decide the entry."
                elif gap:
                    stt, msg = "ALMOST", f"{base}. Wait for price to retrace to {entry:,.2f}, do not chase."
                else:
                    stt, msg = "ALMOST", f"{base}. No fair value gap yet, wait for one."
                plan = {**b, "zone": z, "state": stt, "msg": msg, "swept": trig["swept"], "shift": True}
        if plan is None:
            ahead = [x for x in pool if ((x["lo"] <= p) if bull else (x["hi"] >= p))]
            cands = []
            for z in ahead:
                e, sl = zone_levels(z)
                if (p <= sl) if bull else (p >= sl):
                    continue
                cands.append((max(0.0, (p - z["hi"]) if bull else (z["lo"] - p)), z, build(e, sl)))
            good = sorted([x for x in cands if x[2]["rr"]], key=lambda x: x[0])
            if not good:
                out.append({"side": side, "state": "SKIP", "trend": trend, "warn": warn, "range": rg, "tps": [],
                            "msg": f"No {half} zone gives at least 1:{HOLD_MIN_RR} to the other side of the 5-day range."})
                continue
            dist, z, b = good[0]
            zt = f"{z['tf']} {z['kind']} " + (f"{z['lo']:,.2f}" if z["lo"] == z["hi"] else f"{z['lo']:,.2f}–{z['hi']:,.2f}")
            if dist > adr:
                stt, msg = "FAR", f"Nearest usable {half} zone is {zt}, more than one average day away. Not a trade for today."
            elif dist > 0:
                stt, msg = "FORMING", f"Wait for price to reach {half} at {zt} ({dist:,.2f} away), then {"take the hold there" if trend == "with" else "a 1H shift"}."
            else:
                now_ = build(p, zone_levels(z)[1])
                if trend == "with" and z["lo"] <= p <= z["hi"] and now_["rr"] and ((p < rg["eq"]) if bull else (p > rg["eq"])):
                    b, stt = now_, "VALID"
                    msg = f"Price is inside the {half} {zt} and the higher-timeframe bias agrees. You decide the entry."
                else:
                    stt, msg = "ALMOST", f"Price is at {half} {zt}, but the bias is not with it. Wait for a 1H shift {'up' if bull else 'down'}."
            plan = {**b, "zone": z, "state": stt, "msg": msg, "swept": trig["swept"] if trig else None, "shift": False}
        if warn:
            plan["state"], plan["msg"] = "AVOID", warn
        elif plan["pct"] is not None and plan["pct"] < 10:
            plan["state"], plan["msg"] = "FAR", (f"Target is too far for {HOLD_MAX_H} hours: gold moved that far only "
                                                 f"{plan['pct']:.0f}% of the time recently.")
        plan["pool"] = None if plan["swept"] else next_pool(h1, bull, min(p, plan["entry"]) if bull else max(p, plan["entry"]))
        plan["dxy"] = "" if not dxy else "agrees" if (dxy < 0) == bull else "disagrees"
        out.append({"side": side, "trend": trend, "warn": warn, "range": rg, **plan})
    rank = {"with": 0, "mixed": 1, "against": 2}
    return sorted(out, key=lambda x: (HOLD_ORDER[x["state"]], not x.get("swept"), rank[x["trend"]]))   # swept side first


def hold_time(h):
    return f"{h:.0f} hour{'s' if round(h) != 1 else ''}" if h < 20 else "1 day" if h < 32 else "2 days"


def hold_card(pl, best):
    bull = pl["side"] == "BUY"
    path = "discount → premium" if bull else "premium → discount"
    col = {"VALID": "up", "ALMOST": "gd", "FORMING": "gd"}.get(pl["state"], "mu")
    r = (f"<div class='{'sig' if best else 'card'}' style='margin-top:5px'><div style='font-weight:800' class='{'up' if bull else 'dn'}'>"
         f"{'🟢' if bull else '🔴'} HOLD {pl['side']} · {path} <span class='{col}'>[{pl['state']}]</span></div><div>{pl['msg']}</div>")
    if pl["tps"] and pl.get("rr") and pl["state"] in ("VALID", "ALMOST", "FORMING"):
        r += f"<div>Entry: <b>{pl['entry']:,.2f}</b> · Stop: <b>{pl['sl']:,.2f}</b> <span class='mu'>({pl['risk'] / PIP:,.0f} pips)</span></div>"
        r += "".join(f"<div>TP{i + 1}: <b>{v:,.2f}</b> <b class='gd'>{abs(v - pl['entry']) / PIP:,.0f} pips</b> <span class='mu'>· 1:{abs(v - pl['entry']) / pl['risk']:.1f} · {n_}{' · hold ~' + hold_time(pl['times'][i]) if pl['times'][i] else ''}</span></div>"
                     for i, (n_, v) in enumerate(pl["tps"]))
        if pl["pct"] is not None:
            r += (f"<div class='mu'>Gold moved as far as the main target within {HOLD_MAX_H}h {pl['pct']:.0f}% of the time recently (not a win rate)</div>")
        if pl["swept"]:
            r += f"<div class='up'><b>💧 AFTER SWEEP</b> · liquidity at {pl['swept']:,.2f} already taken (stronger)</div>"
        else:
            r += "<div class='gd'><b>➡ WITHOUT SWEEP</b> · price can run from here without one (weaker)"
            if pl["pool"]:
                past = (pl["pool"] <= pl["sl"]) if bull else (pl["pool"] >= pl["sl"])
                r += (f". Stops still resting at {pl['pool']:,.2f}: price may take them first"
                      + (", which would also hit this stop" if past else ""))
            r += "</div>"
        r += (f"<div>✅ {'Discount' if bull else 'Premium'} zone · {'✅' if pl['trend'] == 'with' else '▫️'} HTF bias · "
              f"{'✅' if pl['shift'] else '▫️'} 1H shift · {'✅' if pl['swept'] else '▫️'} sweep</div>")
    note = {"with": "With the Weekly/Daily/4H direction", "against": "AGAINST the Weekly/Daily/4H direction: riskier, TP1 first",
            "mixed": "Weekly/Daily/4H direction is mixed"}[pl["trend"]]
    if pl.get("dxy"):
        note += f" · dollar {pl['dxy']}"
    return r + f"<div class='mu'>{note}</div></div>"


# ================================================================ GRADE B ENTRIES: sweep -> structure shift -> FVG -> retrace
B_MAX_AGE = {"15m": 32, "5m": 36}      # bars since the shift; older setups are dropped


def b_levels(L):
    """Named liquidity: (name, level, side it is swept for, time from which the level is complete)."""
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    d0 = t0 - timedelta(hours=6)
    raw = [("previous day low", L["pdl"], True, d0), ("previous day high", L["pdh"], False, d0),
           ("intra-week low", L["iw_lo"], True, d0), ("intra-week high", L["iw_hi"], False, d0),
           ("Asian low", L["asia_lo"], True, t0), ("Asian high", L["asia_hi"], False, t0),
           ("London low", L["lon_lo"], True, t0 + timedelta(hours=5)),
           ("London high", L["lon_hi"], False, t0 + timedelta(hours=5))]
    return [x for x in raw if x[1] is not None]


def b_find(df, tf, bull, L, targets):
    """Most advanced (then most recent) setup of one side on one timeframe. Sweep, shift and gap use completed candles
    only; the live candle is used for the stop, the retracement and the target."""
    d = df.tail(260)
    if len(d) < 40:
        return None
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close"))
    if not bull:                                   # mirror prices so that one set of rules serves both sides
        o, h, l, c = -o, -l, -h, -c
    sg = 1 if bull else -1
    n, idx = len(d), list(d.index)
    m = n - 1                                      # bars 0..m-1 are completed
    age = B_MAX_AGE[tf]
    sh = [i for i in range(2, m - 2) if h[i] == h[i - 2:i + 3].max()]
    sl = [i for i in range(2, m - 2) if l[i] == l[i - 2:i + 3].min()]
    named = [(nm, sg * v, t) for nm, v, b, t in b_levels(L) if b == bull]
    p, best = c[-1], None
    for i in range(m - 1, max(m - 1 - age - 24, 12), -1):
        if l[i] > l[i - 3:].min():                 # the raid low must still hold, otherwise the stop is gone
            continue
        # 1. liquidity sweep: an untouched level is broken (at most 8 bars before the extreme) and reclaimed
        swept = None
        for nm, v, t in named:
            past = [k for k in range(n) if idx[k] >= t and k <= i and l[k] < v]
            if past and past[0] >= i - 8 and idx[0] <= t and l[i] == l[past[0]:i + 1].min():
                swept = (nm, v)
                break
        if swept is None:
            for k in reversed([k for k in sl if k + 2 < i]):
                past = [q for q in range(k + 1, i + 1) if l[q] < l[k]]
                if past and past[0] >= i - 8 and l[i] == l[past[0]:i + 1].min():
                    swept = (f"{tf} swing {'low' if bull else 'high'}", l[k])
                    break
        if swept is None or not (c[i:m] > swept[1]).any():
            continue
        x = {"tf": tf, "side": "BUY" if bull else "SELL", "stage": 1, "swept": swept[0], "swept_lvl": sg * swept[1],
             "time": idx[i], "state": "FORMING"}
        # 2. structure shift: a close through the last swing before the raid
        ref = [k for k in sh if k < i]
        if ref:
            x["need"] = sg * h[ref[-1]]
            brk_ = [k for k in range(i + 1, m) if c[k] > h[ref[-1]]]
            if brk_ and m - 1 - brk_[0] <= age:
                b = brk_[0]
                x.update(stage=2, shift=idx[b], shift_lvl=sg * h[ref[-1]])
                # 3. where to enter: the fair value gap left by the shift, otherwise the order block (last opposite candle)
                zones = [(h[g - 2], l[g], g, "FVG") for g in range(min(b + 2, m - 1), i + 1, -1)
                         if l[g] - h[g - 2] >= 3 * PIP and c[g:].min() > h[g - 2]][:1]
                if not zones:
                    zones = [(l[j], h[j], b, "Order Block") for j in range(b - 1, max(i - 4, 0), -1)
                             if c[j] < o[j] and h[j] < c[b] and c[b:].min() > l[j]][:1]
                for lo, hi, g, zn in zones:
                    entry, stop = hi, l[i] - 3 * PIP
                    risk = entry - stop
                    tg = sorted([(sg * v, nm) for nm, v in targets if sg * v >= entry + risk])
                    if not tg:
                        x["why"] = "no liquidity target at 1R or more"
                        break
                    tp = tg[0]
                    # 4. retracement into the gap
                    back = [k for k in range(g + 1, n) if l[k] <= entry]
                    if h[g:].max() >= tp[0]:
                        x["why"] = "the target was already reached – setup finished"
                        break
                    st_ = "WAIT" if not back else "ENTRY" if p <= entry + 0.25 * risk else "RUNNING"
                    x.update(stage=3, state=st_, zone=zn, fvg=tuple(sorted((sg * lo, sg * hi))), entry=sg * entry, sl=sg * stop,
                             tp=sg * tp[0], tp_name=tp[1], rr=(tp[0] - entry) / risk)
                    break
        if best is None or x["stage"] > best["stage"]:
            best = x
        if best["stage"] == 3:
            break
    return best


def b_setups(L, m15, m5, arr, plans, bmap, brk):
    """Grade B: the entry model alone (sweep, 15m/5m shift, FVG, retrace) without needing the higher timeframes.
    Nothing here changes the full checklist (grade A)."""
    out = []
    for pl in plans:
        bull = pl["side"] == "BUY"
        if pl["state"] == "VALID":                 # the full setup is already shown
            continue
        want = "bear" if bull else "bull"
        tg = [(nm, v) for nm, v, b, _ in b_levels(L) if b != bull]
        if L.get("adr"):
            tg.append(("5-day ADR " + ("high" if bull else "low"), L["adr_hi"] if bull else L["adr_lo"]))
        tg += [(f"{x['tf']} {x['kind']}", x["lo"] if bull else x["hi"]) for t in ("15m", "1h", "4h", "1D") for x in arr[t]
               if x["side"] == want]
        found = [x for x in (b_find(m15, "15m", bull, L, tg), b_find(m5, "5m", bull, L, tg)) if x]
        if not found:
            out.append({"side": pl["side"], "stage": 0, "state": "NONE"})
            continue
        rank = {"ENTRY": 0, "WAIT": 1, "RUNNING": 2, "FORMING": 3}
        x = min(found, key=lambda x: (rank[x["state"]], -x["stage"]))
        s = 1 if bull else -1
        warn = [f"{nm} is {'bearish' if bull else 'bullish'}" for nm, t in (("Daily", "1D"), ("4H", "4h")) if bmap[t] * s < 0]
        warn += [w for w in brk if w and ("AVOID buying" if bull else "AVOID selling") in w]
        x["warn"] = warn
        out.append(x)
    return out


def b_card(x):
    bull = x["side"] == "BUY"
    cl, hl = ("up", "low") if bull else ("dn", "high")
    if x["stage"] < 3:
        if x["stage"] == 0:
            t = f"no {hl} swept yet"
        elif x["stage"] == 1:
            t = f"✅ {x['tf']} swept the {x['swept']} {x['swept_lvl']:,.2f} · waiting for the {x['tf']} structure shift"
            t += f" (close {'above' if bull else 'below'} {x['need']:,.2f})" if x.get("need") else ""
        else:
            t = f"✅ sweep ✅ {x['tf']} shift · " + (x.get("why") or "no open FVG or order block to enter from")
        return f"<div style='margin-top:4px'><b class='{cl}'>{x['side']}</b> <span class='mu'>{t}</span></div>"
    head = {"ENTRY": "PRICE IS AT THE ENTRY", "WAIT": f"WAIT for the pullback to {x['entry']:,.2f}",
            "RUNNING": "ALREADY MOVED · do not chase"}[x["state"]]
    return (f"<div class='sig' style='margin-top:6px;border-style:dashed'>"
            f"<div style='font-size:14px;font-weight:800' class='{cl}'>{'🟢' if bull else '🔴'} {x['side']} XAUUSD · {x['tf']} · Tier B</div>"
            f"<div class='gd'><b>{head}</b></div>"
            f"<div class='mu'>Shift {x['shift'].strftime('%a %d %b %H:%M')} ET (New York)</div>"
            f"<div>✅ Swept the {x['swept']} {x['swept_lvl']:,.2f}</div><div>✅ {x['tf']} shift through {x['shift_lvl']:,.2f}</div>"
            f"<div>✅ {x['zone']} {x['fvg'][0]:,.2f} – {x['fvg'][1]:,.2f}</div>"
            f"<div>Entry: <b>{x['entry']:,.2f}</b> · Stop loss: <b>{x['sl']:,.2f}</b></div>"
            f"<div>TP1 only: <b>{x['tp']:,.2f}</b> <span class='mu'>· 1:{x['rr']:.1f} · {x['tp_name']}</span></div>"
            + "".join(f"<div class='dn'>⚠ {w}</div>" for w in x["warn"])
            + "<div class='mu' style='margin-top:4px'>RISKY · first target only. You take the decision.</div></div>")


# ================================================================ WIN / LOSS COUNTER (replays the dashboard's own entries)
REC_DAYS = 14                    # calendar days counted when the app starts (about 10 trading days)
REC_WARM = 8                     # extra days needed before the first counted candle
REC_GRADES = [("A", "Grade A · full checklist"), ("NY", "NY expansion · 20 pips"), ("B", "Grade B · risky")]


@cache(6 * 3600)
def gold_5m_long(src):
    """Longer 5m history from the same source as the dashboard. None if that source cannot give it."""
    try:
        TF["5m_long"] = ("5", "MINUTE", "5m", REC_DAYS + REC_WARM)
        if src.startswith("Dukascopy"):
            return _dukascopy("5m_long")
        if src.startswith("Gold futures"):
            return _yahoo("5m_long")
    except Exception as e:
        LAST_ERR["5m_long"] = str(e)[:150]
    return None


def _store():
    return {"lock": threading.Lock(), "by_src": {}}


rec_store = _store if st is None else st.cache_resource(show_spinner=False)(_store)


TF_LEN = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "1D": timedelta(days=1),
          "1W": timedelta(days=7), "1M": timedelta(days=31)}


def own_weeks(d1, month=False):
    """Weekly (or monthly) candles built from the daily ones, so they come from the same feed. Sunday belongs to the new week."""
    day = (d1.index + timedelta(hours=6)).tz_localize(None).normalize()      # 18:00 New York starts the next day
    day = day.where(day.weekday < 5, day + pd.to_timedelta(7 - day.weekday, unit="D"))
    key = day.to_period("M") if month else day - pd.to_timedelta(day.weekday, unit="D")
    g = d1.assign(t=d1.index).groupby(np.asarray(key))
    w = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), t=("t", "first"))
    return w.set_index("t").rename_axis(None)


def still_there(m15, h1, t, tf, v, up, end=None):
    """False once any candle after the level was made traded through it. The feed's 4h / daily candle that is still
    forming can be missing, so this is checked on the 1h and 15m candles."""
    for df in (h1, m15):
        z = df[df.index >= t + TF_LEN[tf]]
        z = z if end is None else z[z.index < end]
        if len(z) and (z["high"].max() > v if up else z["low"].min() < v):
            return False
    return True


def rec_frame(df, m5v, T, p, tf):
    """The chart as it looked at time T: completed candles plus the candle that was still forming."""
    k = df.index.searchsorted(T, side="right") - 1
    if k < 0:
        return df.iloc[:0]
    s = df.index[k]
    if T >= s + TF_LEN[tf]:                              # that candle is finished: the forming one comes from 5m
        k, s = k + 1, s + TF_LEN[tf]
    a = m5v.iloc[m5v.index.searchsorted(s):]
    s = a.index[0] if len(a) else T
    row = [a["open"].iloc[0], max(a["high"].max(), p), min(a["low"].min(), p), p] if len(a) else [p] * 4
    return pd.concat([df.iloc[max(0, k - 520):k], pd.DataFrame([row], columns=["open", "high", "low", "close"], index=[s])])


def rec_signals(S, T, m5, fr):
    """Entries that the Valid and Grade B boxes would have shown at time T, using only candles known at T."""
    v = m5.iloc[max(0, m5.index.searchsorted(T) - 2300):m5.index.searchsorted(T)]
    p = float(v["close"].iloc[-1])
    flat = pd.DataFrame([[p] * 4], columns=v.columns, index=[T])
    m5v = pd.concat([v, flat])
    m15 = rec_frame(fr["15m"], v, T, p, "15m")
    m15 = m15[m15.index >= T - timedelta(days=8)]
    h1 = rec_frame(fr["1h"], v, T, p, "1h")
    L = day_levels(m15, h1.tail(400))
    q = T.floor("15min")
    if S["memo"].get("q") != q:
        f = {"15m": m15, "1h": h1, **{t: rec_frame(fr[t], v, T, p, t) for t in ("4h", "1D", "1W")}}
        S["memo"] = {"q": q, "f": f, "arr": {t: pd_arrays(x, t) + liquidity_pools(x, t) for t, x in f.items()},
                     "bmap": {t: bias(f[t])[0] for t in ("1D", "4h")}, "dr": dealing_range(f["1D"]),
                     "brk": [breaker_warning(f["1D"], "Daily"), breaker_warning(f["1W"], "Weekly")]}
    M = S["memo"]
    arr, bm = M["arr"], M["bmap"]
    plans = entry_plan(L, m15, bm["1D"], bm["4h"], arr["1D"], arr["4h"], arr["15m"], arr["1h"], M["dr"], M["brk"],
                       L["today"].weekday(), None, arr["1W"])
    out = []
    for pl in plans:
        g = pl["sig"]
        if pl["state"] == "VALID" and g and g["tps"]:
            out.append(("A", pl["side"], f"{g['time']}", g["entry"], g["sl"], g["tps"][0][1]))
    for x in ny_expansion(L, m5v.tail(300)):
        if x["state"] == "VALID":
            g = x["sig"]
            out.append(("NY", x["side"], f"{g['time'].date()}", g["entry"], g["sl"], g["tp"]))
    for x in b_setups(L, m15, m5v.tail(300), arr, plans, bm, M["brk"]):
        if x["stage"] == 3 and x["state"] in ("WAIT", "ENTRY"):
            out.append(("B", x["side"], f"{x['tf']} {x['time']}", x["entry"], x["sl"], x["tp"]))
    return p, out


def rec_step(S, T, bar, p, sigs):
    """One 5m candle: first move the open trades, then read the new signals. Stop and target in one candle = loss."""
    hi, lo = float(bar["high"]), float(bar["low"])
    now = {(g, s): (k, e, sl, tp) for g, s, k, e, sl, tp in sigs}
    for key in list(S["act"]):
        t = S["act"][key]
        s = 1 if t["side"] == "BUY" else -1
        worst, top = (lo, hi) if s > 0 else (hi, lo)
        fresh = False
        if t["st"] == "WAIT":
            if (worst - t["entry"]) * s <= 0:
                t["st"], t["t_in"], fresh = "OPEN", T, True
            elif (top - t["tp"]) * s >= 0:
                S["used"].add(key + (t["key"],))         # went to the target without giving the entry
                del S["act"][key]
                continue
            elif key not in now or now[key][0] != t["key"]:
                del S["act"][key]                        # the setup left the dashboard before the entry
                continue
        if t["st"] == "OPEN":
            res = "LOSS" if (worst - t["sl"]) * s <= 0 else "WIN" if (top - t["tp"]) * s >= 0 and not fresh else None
            if res:
                t.update(st=res, t_out=T, r=-1.0 if res == "LOSS" else abs(t["tp"] - t["entry"]) / abs(t["entry"] - t["sl"]))
                S["done"].append(t)
                del S["act"][key]
    for (g, side), (k, e, sl, tp) in now.items():
        key, s = (g, side), 1 if side == "BUY" else -1
        if key in S["act"] or key + (k,) in S["used"]:
            continue
        risk = (e - sl) * s
        if risk <= 0 or (tp - p) * s <= 0 or (p - sl) * s <= 0:
            continue
        t = {"grade": g, "side": side, "key": k, "sl": sl, "tp": tp, "entry": e, "st": "WAIT", "t_in": T}
        if (p - e) * s <= 0.25 * risk:                   # price is at the entry: take the worse of the two prices
            t.update(st="OPEN", entry=max(e, p) if s > 0 else min(e, p))
        S["act"][key] = t
        if t["st"] == "OPEN":
            S["used"].add(key + (k,))
    for key, t in S["act"].items():
        if t["st"] == "OPEN":
            S["used"].add(key + (t["key"],))


def record_update(src, budget=2.0):
    """Count new candles only, a few seconds per refresh, so the page never waits for it."""
    box = rec_store()
    if not box["lock"].acquire(blocking=False):
        return box["by_src"].get(src)
    try:
        m5n, s5 = gold("5m", False)          # counted on published candles only
        fr = {}
        fr["1h"], s1 = gold("1h", False)
        same = s5 == src and s1 == src
        for t, rule in (("4h", "4h"), ("1D", "1D")):
            fr[t], s_ = gold(t, False)
            if s_ != src:                                # that timeframe came from another feed: build it from 1h
                fr[t] = _resample(fr["1h"], rule)
        fr["1W"] = own_weeks(fr["1D"])
        S = box["by_src"].get(src)
        if not same:                                     # never mix prices of two feeds in one trade
            LAST_ERR["record"] = f"5m: {s5} · 1h: {s1} · 15m: {src}"
            return S
        if S is None or m5n.index[0] > S["m5"].index[-1]:
            long = gold_5m_long(src)
            base = m5n if long is None else long
            t0 = max(base.index[0] + timedelta(days=REC_WARM if long is not None else 1.6), base.index[-1] - timedelta(days=REC_DAYS))
            if S is None:
                S = {"m5": base, "next": t0, "since": t0, "act": {}, "used": set(), "done": [], "memo": {}, "pct": 0}
                box["by_src"][src] = S
            else:
                S["m5"] = pd.concat([S["m5"], base])
        m5 = pd.concat([S["m5"], m5n])
        m5 = m5[~m5.index.duplicated(keep="last")].sort_index()
        S["m5"] = m5 = m5[m5.index >= min(S["next"], m5.index[-1]) - timedelta(days=REC_WARM + 1)]
        fr["15m"] = _resample(m5, "15min")
        done = m5.index[:-1]                             # the last candle is still forming
        todo = done[done >= S["next"]]
        end, step = time.monotonic() + budget, timedelta(minutes=5)
        for n_, t in enumerate(todo):
            if time.monotonic() > end:
                break
            T = t + step
            S["next"] = T
            try:
                p, sigs = rec_signals(S, T, m5, fr)
            except Exception as e:
                LAST_ERR["record"] = str(e)[:150]
                p, sigs = float(m5["close"].loc[t]), []
            rec_step(S, T, m5.loc[t], p, sigs)
        left = int((done >= S["next"]).sum())
        S["pct"] = 100 if not left else min(99, int(100 * (S["next"] - S["since"]) / (done[-1] - S["since"] + step)))
        return S
    finally:
        box["lock"].release()


def record_card(S):
    head = "<div class='card'><div class='h'>🏆 Win / loss counter</div>"
    if not S:
        return head + f"<div class='mu'>Waiting for price history… {LAST_ERR.get('record', '')}</div></div>"

    def line(name, d, op, bold=False):
        w = sum(x["st"] == "WIN" for x in d)
        n = len(d)
        r = sum(x["r"] for x in d)
        b = "font-weight:800" if bold else ""
        return (f"<tr style='{b}'><td>{name}</td><td class='up' style='text-align:right'>{w}</td><td class='dn' style='text-align:right'>{n - w}</td>"
                f"<td style='text-align:right'>{f'{100 * w / n:.0f}%' if n else '—'}</td>"
                f"<td style='text-align:right' class='{'up' if r > 0 else 'dn' if r < 0 else 'mu'}'>{f'{r:+.1f}R' if n else '—'}</td>"
                f"<td style='text-align:right' class='mu'>{op}</td></tr>")
    act = [t for t in list(S["act"].values()) if t["st"] == "OPEN"]
    done = list(S["done"])
    rows = "".join(line(nm, [x for x in done if x["grade"] == g], sum(x["grade"] == g for x in act)) for g, nm in REC_GRADES)
    rows += line("Total", done, len(act), True)
    last = "".join(f"<tr><td>{'✅' if x['st'] == 'WIN' else '❌'} <b class='{'up' if x['side'] == 'BUY' else 'dn'}'>{x['side']}</b> {x['grade']}</td>"
                   f"<td class='mu'>{x['t_in'].strftime('%a %d %b %H:%M')}</td><td style='text-align:right'>{x['entry']:,.2f}</td>"
                   f"<td style='text-align:right' class='{'up' if x['r'] > 0 else 'dn'}'>{x['r']:+.1f}R</td></tr>"
                   for x in sorted(done, key=lambda x: x["t_out"])[-6:][::-1])
    prog = f"<div class='gd'>Still counting… {S['pct']}%</div>" if S["pct"] < 100 else ""
    return (head + prog + "<table class='t'><tr class='mu'><td></td><td style='text-align:right'>Win</td><td style='text-align:right'>Loss</td>"
            "<td style='text-align:right'>Win %</td><td style='text-align:right'>Net</td><td style='text-align:right'>Open</td></tr>" + rows + "</table>"
            + (f"<div class='h' style='margin-top:7px'>Last closed trades</div><table class='t'>{last}</table>" if last else "")
            + f"<div class='mu' style='margin-top:4px'>Since {S['since'].strftime('%a %d %b')} · win = TP1 before the stop · 1R = the amount risked · "
              "spread not included · rebuilt from past candles, not your own trades.</div></div>")


# ================================================================ LIQUIDITY TARGETS (buy stops above / sell stops below)
def reach_chance(h1, L, now, dists):
    """How often price travelled at least this far (up, down) from the same time of day until 17:00 New York on past days."""
    end = now.replace(hour=17, minute=0, second=0, microsecond=0)
    end = end if now < end else end + timedelta(days=1)
    hrs = max(1, int(np.ceil((end - now).total_seconds() / 3600)))
    c, h, l, hr = h1["close"].values, h1["high"].values, h1["low"].values, h1.index.hour
    dd = [tday(t) for t in h1.index]
    near = {(now.hour - 1 + k) % 24 for k in (-1, 0, 1)}       # start from closed hours around the current time
    ups, dns, days = [], [], set()
    for i in range(len(h1) - 1):
        if hr[i] not in near or dd[i] >= L["today"]:
            continue
        j = [k for k in range(i + 1, min(i + 1 + hrs, len(h1))) if h1.index[k] <= h1.index[i] + timedelta(hours=hrs)]
        if not j:
            continue
        ups.append(h[j].max() - c[i])
        dns.append(c[i] - l[j].min())
        days.add(dd[i])
    if len(days) < 10:
        return [None] * len(dists), len(days)
    return [100 * float(np.mean(np.array(ups if d > 0 else dns) >= abs(d))) for d in dists], len(days)


def prev_week(w1, L):
    """Last finished week: this week's candle may or may not be in the data yet."""
    w = w1[w1.index < L["week"].index[0] - timedelta(days=2)] if len(L["week"]) else w1.iloc[:-1]
    return w.iloc[-1] if len(w) else None


def liquidity_targets(L, arr, w1, m15, h1, bm, now):
    p, raw = L["price"], []
    cur = L["cur"]
    for nm, v, low, t in b_levels(L):
        z = cur[cur.index >= t]
        if len(z) and (z["low"].min() < v if low else z["high"].max() > v):
            continue                                          # stops already taken
        raw.append((v, nm[0].upper() + nm[1:], 0))
    wk = prev_week(w1, L)
    if wk is not None:
        for v, nm, up in ((float(wk["high"]), "Previous week high", True), (float(wk["low"]), "Previous week low", False)):
            if still_there(m15, h1, wk.name, "1W", v, up):
                raw.append((v, nm, 0))
    for t in ("1D", "4h", "1h", "15m"):
        for x in arr[t]:
            if ("Equal" in x["kind"] or x["kind"] in ("Old High", "Old Low")) and \
                    not still_there(m15, h1, x["time"], t, x["lo"], x["side"] == "bear"):
                continue
            if "Equal" in x["kind"]:
                raw.append((x["lo"], f"{t} equal {'highs' if x['side'] == 'bear' else 'lows'}", 1))
            elif x["kind"] in ("Old High", "Old Low") and t != "15m":
                raw.append((x["lo"], f"{t} {x['kind'].lower()}", 2))
    res = {}
    for up in (True, False):
        out = []
        for v, nm, rk in sorted([x for x in raw if (x[0] > p if up else x[0] < p)], key=lambda x: abs(x[0] - p)):
            if out and abs(v - out[-1]["lvl"]) <= 10 * PIP:   # same pool: keep the outer price and both names
                out[-1]["lvl"] = v
                out[-1]["names"].append((rk, nm))
            else:
                out.append({"lvl": v, "names": [(rk, nm)], "up": up})
        res[up] = out[:4]
    every = res[True] + res[False]
    pct, days = reach_chance(h1, L, now, [x["lvl"] - p for x in every])
    for x, c in zip(every, pct):
        x["pct"], x["pips"] = c, abs(x["lvl"] - p) / PIP
        x["name"] = " + ".join(list(dict.fromkeys(n_ for _, n_ in sorted(x["names"], key=lambda q: q[0])))[:2])
    d, f = np.sign(bm["1D"]), np.sign(bm["4h"])
    way = int(d) if d == f or f == 0 else int(f) if d == 0 else 0
    side = res[way > 0] if way else []
    return {"up": res[True], "dn": res[False], "way": way, "days": days, "target": side[0] if side else None,
            "bias": {k: "bullish" if bm[k] > 0 else "bearish" if bm[k] < 0 else "neutral" for k in ("1D", "4h")}}


def htf_pools(frames, p, m15, h1):
    """Bigger timeframe pools still untaken: buy stops above resistance / equal highs, sell stops below support / equal lows."""
    res = {}
    for up in (True, False):
        out = []
        for t in ("1M", "1W", "1D", "4h"):
            df = frames[t].tail(150)
            if len(df) < 10:
                continue
            sg = 1 if up else -1
            v = (df["high"] if up else -df["low"]).values.astype(float)     # mirrored, so one rule serves both sides
            sw, tol = swings(df, 2)[0 if up else 1], 0.15 * atr(df)
            for i in sw:
                if v[i] <= sg * p or v[i + 1:].max(initial=-np.inf) > v[i]:
                    continue                                                # below price or stops already taken
                if not still_there(m15, h1, df.index[i], t, sg * v[i], up):
                    continue
                hits = sum(v[i] - tol <= v[k] <= v[i] for k in sw)
                if not any(abs(sg * v[i] - x["lvl"]) <= max(tol, 10 * PIP) for x in out):
                    out.append({"tf": t, "lvl": sg * v[i], "hits": hits})
        res[up] = sorted(out, key=lambda x: abs(x["lvl"] - p))[:4]
    return res


def htf_html(pools, p):
    def row(x, up):
        side, eq = ("resistance", "equal highs") if up else ("support", "equal lows")
        nm = f"{x['tf']} {side} · <b class='gd'>{eq} ×{x['hits']}</b>" if x["hits"] > 1 else f"{x['tf']} {side} · old {'high' if up else 'low'}"
        return (f"<tr><td class='{'dn' if up else 'up'}'>{'Above' if up else 'Below'} <b>{x['lvl']:,.2f}</b></td><td>{nm}</td>"
                f"<td style='text-align:right' class='mu'>{abs(x['lvl'] - p) / PIP:,.0f}p</td></tr>")
    a = "".join(row(x, True) for x in pools[True][::-1]) or "<tr><td colspan=3 class='mu'>No untaken buy stops above</td></tr>"
    b = "".join(row(x, False) for x in pools[False]) or "<tr><td colspan=3 class='mu'>No untaken sell stops below</td></tr>"
    return ("<div class='h' style='margin-top:7px'>Bigger timeframes · stops above resistance, below support</div><table class='t'>"
            + a + "<tr><td class='gd' colspan=3><b>── price ──</b></td></tr>" + b + "</table>")


def swept_today(L, w1, frames, m15, h1):
    """Liquidity within one average day range of today's open that existed before it was traded to: taken or still there."""
    cur, d0 = L["cur"], datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY) - timedelta(hours=6)
    op, reach = float(cur["open"].iloc[0]), L.get("adr") or 0
    raw = [(v, nm[0].upper() + nm[1:], not low, t) for nm, v, low, t in b_levels(L)]
    wk = prev_week(w1, L)
    if wk is not None:
        before = L["week"][L["week"].index < d0]                # already taken earlier this week -> not today's liquidity
        if not len(before) or before["high"].max() <= wk["high"]:
            raw.append((float(wk["high"]), "Previous week high", True, d0))
        if not len(before) or before["low"].min() >= wk["low"]:
            raw.append((float(wk["low"]), "Previous week low", False, d0))
    for t, hrs in (("1D", 24), ("4h", 4), ("1h", 1)):
        f = frames[t][frames[t].index <= d0 - timedelta(hours=hrs)]
        for x in pd_arrays(f, t) + liquidity_pools(f, t):
            if x["kind"] in ("Old High", "Old Low") or "Equal" in x["kind"]:
                hi_ = x["side"] == "bear"
                if not still_there(m15, h1, x["time"], t, x["lo"], hi_, d0):
                    continue                                       # taken before today
                nm = f"{t} equal {'highs' if hi_ else 'lows'}" if "Equal" in x["kind"] else f"{t} {x['kind'].lower()}"
                raw.append((x["lo"], nm, hi_, d0))
    daily = {f"{a} {b}" for a in ("Previous day", "Asian", "London") for b in ("high", "low")}      # always count
    res = {}
    for up in (True, False):
        out = []
        for v, nm, _, t in sorted([x for x in raw if x[2] == up and (x[1] in daily or abs(x[0] - op) <= reach)], key=lambda x: x[0], reverse=not up):
            z = cur[cur.index >= t]
            hit = z[z["high"] > v] if up else z[z["low"] < v]
            when = hit.index[0] if len(hit) else None
            if out and abs(v - out[-1]["lvl"]) <= 10 * PIP and (when is None) == (out[-1]["when"] is None):
                out[-1].update(lvl=v, when=when)
                if len(out[-1]["names"]) < 2 and nm not in out[-1]["names"]:
                    out[-1]["names"].append(nm)
            else:
                out.append({"lvl": v, "names": [nm], "when": when})
        res[up] = out
    return res


def swept_html(q, sw, L):
    """Which side was hunted today, what is left, and what stays for the next trading day."""
    t = ""
    for up, nm, cl in ((True, "BUY STOPS above", "dn"), (False, "SELL STOPS below", "up")):
        a = sw[up]
        got = [x for x in a if x["when"] is not None]
        if not a:
            t += f"<div class='mu'>{nm}: none within today's normal range.</div>"
            continue
        if len(got) == len(a):
            other_ = (q["dn"] if up else q["up"])[:1]
            t += (f"<div class='gd'><b>✅ ALL {nm} SWEPT TODAY ({len(got)}/{len(a)})</b> – nothing left on this side within today's normal range."
                  + (f" Other side: {other_[0]['lvl']:,.2f}." if other_ else "") + "</div>")
        else:
            t += f"<div><b class='{cl}'>{nm}</b>: {len(got)} of {len(a)} swept today · {len(a) - len(got)} left</div>"
        if got:
            t += "<table class='t'>" + "".join(
                f"<tr><td>✅ {x['lvl']:,.2f}</td><td>{' + '.join(x['names'])}</td><td style='text-align:right' class='mu'>{x['when'].strftime('%H:%M')}</td></tr>"
                for x in got[-4:]) + "</table>"
    ups = sorted([(x["lvl"], x["name"]) for x in q["up"]] + [(L["hod"], "today's high")])
    dns = sorted([(x["lvl"], x["name"]) for x in q["dn"]] + [(L["lod"], "today's low")], reverse=True)
    ups, dns = [x for x in ups if x[0] >= L["hod"]], [x for x in dns if x[0] <= L["lod"]]
    ups, dns = [[x for i, x in enumerate(z) if not i or abs(x[0] - z[0][0]) > 10 * PIP] for z in (ups, dns)]
    w = q["way"]
    t += "<div class='h' style='margin-top:7px'>Next trading day · if not taken today</div>"
    for lst, up in ((ups, True), (dns, False)):
        mark = "🎯 with direction" if w and (w > 0) == up else "against direction" if w else "direction not clear"
        t += (f"<div><b class='{'dn' if up else 'up'}'>{'Above' if up else 'Below'} {lst[0][0]:,.2f}</b> {lst[0][1]}"
              + (f" → {lst[1][0]:,.2f}" if len(lst) > 1 else "") + f" <span class='{'gd' if mark[0] == '🎯' else 'mu'}'>· {mark}</span></div>")
    return t


def liquidity_card(q, sw=None, L=None, big=None):
    a, b = (q["up"] or [None])[0], (q["dn"] or [None])[0]

    def row(x):
        c = "dn" if x["up"] else "up"
        pc = x["pct"]
        tag = "—" if pc is None else f"{pc:.0f}%"
        word = "" if pc is None else "high" if pc >= 60 else "medium" if pc >= 35 else "low"
        star = "🎯 " if x is q["target"] else ""
        return (f"<tr><td class='{c}'>{star}{'Above' if x['up'] else 'Below'} <b>{x['lvl']:,.2f}</b></td><td>{x['name']}</td>"
                f"<td style='text-align:right' class='mu'>{x['pips']:,.0f}p</td>"
                f"<td style='text-align:right;white-space:nowrap'><b>{tag}</b> <span class='mu'>{word}</span></td></tr>")
    if a and b:
        near = (f"Closer liquidity: <b class='dn'>BUY STOPS above {a['lvl']:,.2f}</b>" if a["pips"] < b["pips"] else
                f"Closer liquidity: <b class='up'>SELL STOPS below {b['lvl']:,.2f}</b>")
        near += f" <span class='mu'>(up {a['pips']:,.0f}p · down {b['pips']:,.0f}p)</span>"
    else:
        near = "No untaken liquidity found " + ("above" if not a else "below")
    t = q["target"]
    if t:
        tgt = (f"🎯 Today's draw by direction: <b>{'buy stops above' if t['up'] else 'sell stops below'} {t['lvl']:,.2f}</b>"
               + (f" · {t['pct']:.0f}%" if t["pct"] is not None else ""))
    elif q["way"]:
        tgt = f"Direction is {'up' if q['way'] > 0 else 'down'}, but no untaken liquidity was found on that side."
    else:
        tgt = "Daily and 4H do not agree – no clear draw today, both sides can be taken."
    return ("<div class='card'><div class='h'>🧲 Liquidity targets · today</div>"
            f"<div>{near}</div><div class='gd' style='margin:3px 0'>{tgt}</div>"
            f"<div class='mu'>Daily {q['bias']['1D']} · 4H {q['bias']['4h']}</div>"
            "<table class='t'><tr class='mu'><td>Stops</td><td>What it is</td><td style='text-align:right'>Distance</td>"
            "<td style='text-align:right'>Reach today</td></tr>" + "".join(row(x) for x in q["up"][::-1])
            + f"<tr><td class='gd' colspan=4><b>── price ──</b></td></tr>" + "".join(row(x) for x in q["dn"]) + "</table>"
            + (htf_html(big, L["price"]) if big else "")
            + ("<div class='h' style='margin-top:7px'>Swept today</div>" + swept_html(q, sw, L) if sw else "")
            + f"<div class='mu' style='margin-top:4px'>% = how often gold moved that far from this time of day until 17:00 New York, "
            f"last {q['days']} trading days. Direction is not in the %. It is not a promise.</div></div>")


# ================================================================ UI
CSS = """
<style>
.stApp {background:#05070b;color:#e5e7eb;}
.block-container {padding:2.6rem 0.8rem 0.5rem 0.8rem;max-width:100%;}
header[data-testid="stHeader"] {background:#05070b;height:2.2rem;}
html, body, .stApp, p, label, .stMarkdown {font-size:13px !important;}
div[data-testid="stVerticalBlock"] {gap:0.4rem;}
.card {background:linear-gradient(180deg,#0d1118 0%,#090c12 100%);border:1px solid #1c2230;border-radius:10px;padding:9px 11px;margin-bottom:6px;}
.h {font-size:10px;letter-spacing:1.6px;color:#d4af37;font-weight:700;margin-bottom:5px;text-transform:uppercase;}
.up {color:#22c55e;} .dn {color:#ef4444;} .mu {color:#7b8494;} .gd {color:#d4af37;}
.pill {display:inline-block;padding:2px 8px;border-radius:999px;margin:2px 3px 2px 0;font-size:11px;border:1px solid #1f2633;background:#0b0f16;}
.pill.up {border-color:#14532d;background:#06140b;} .pill.dn {border-color:#5b1414;background:#160707;}
table.t {width:100%;border-collapse:collapse;font-size:12px;}
table.t td {padding:2px 4px;border-bottom:1px solid #121722;}
.prem {background:linear-gradient(90deg,#1a0808,#0d0606);border:1px solid #3b1212;border-radius:8px;padding:6px 8px;}
.disc {background:linear-gradient(90deg,#071a0e,#050d08);border:1px solid #123b1f;border-radius:8px;padding:6px 8px;}
.sig {border:1px solid #d4af37;border-radius:10px;padding:10px 12px;background:#0b0a05;}
</style>
"""


def retr(lo, hi, bull):
    """Retracement entry zone (62-79%) of a range: bullish measures low->high, bearish high->low."""
    if lo is None or hi is None:
        return None
    r = hi - lo
    a, b = (hi - 0.62 * r, hi - 0.79 * r) if bull else (lo + 0.62 * r, lo + 0.79 * r)
    return f"{a:,.2f} – {b:,.2f}"


def f2(x):
    return "—" if x is None else f"{x:,.2f}"


def arr_rows(lst, p, cls):
    if not lst:
        return "<div class='mu'>none found</div>"
    r = ""
    for x in lst:
        z = f"{x['lo']:,.2f}" if x["lo"] == x["hi"] else f"{x['lo']:,.2f} – {x['hi']:,.2f}"
        dist = (x["lo"] - p) if x["lo"] > p else (x["hi"] - p)
        extra = f" · open {x['open']:,.2f} · MT {x['mt']:,.2f}" if "mt" in x else ""
        r += (f"<tr><td><b>{x['tf']}</b></td><td>{'Bearish' if x['side'] == 'bear' else 'Bullish'} {x['kind']}{extra}</td>"
              f"<td style='text-align:right'>{z}</td><td style='text-align:right' class='{cls}'>{dist / PIP:+,.0f}p</td></tr>")
    return f"<table class='t'>{r}</table>"


def draw_chart(df, tf, L, prem, disc, show_n, opts, ote=None, piv=None, cme=None, bset=()):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.82, 0.18], vertical_spacing=0.02)
    fig.add_trace(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                 increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                                 increasing_fillcolor="#22c55e", decreasing_fillcolor="#ef4444", name="XAU/USD"), 1, 1)
    wr = williams_r(df)
    fig.add_trace(go.Scatter(x=df.index, y=wr, line=dict(color="#d4af37", width=1), name="W%R10"), 2, 1)
    for y, c in ((-20, "#ef4444"), (-80, "#22c55e")):
        fig.add_hline(y=y, line=dict(color=c, width=1, dash="dot"), row=2, col=1)
    x_end = df.index[-1] + (df.index[-1] - df.index[-2]) * 12

    def level(y, txt, color, dash="solid", w=1):
        if y is None:
            return
        fig.add_hline(y=y, line=dict(color=color, width=w, dash=dash), row=1, col=1,
                      annotation_text=f"{txt} {y:,.2f}", annotation_font_size=9, annotation_font_color=color,
                      annotation_position="right")

    if opts["levels"]:                      # kept minimal so the chart stays clean
        level(L["tdo"], "True Day Open", "#e5e7eb", "dash")
        level(L["pdh"], "PDH", "#f97316")
        level(L["pdl"], "PDL", "#38bdf8")
        if L.get("adr"):
            level(L["adr_hi"], "ADR high", "#d4af37", "dashdot")
            level(L["adr_lo"], "ADR low", "#d4af37", "dashdot")
    if opts.get("piv") and piv:
        for k_, v_ in piv.items():
            if k_ in ("PDH", "PDL") and opts["levels"]:
                continue
            col = "#22c55e" if k_ == "Central Pivot" else "#f87171" if k_.startswith("R") or k_ == "PDH" else \
                  "#4ade80" if k_.startswith("S") or k_ == "PDL" else "#64748b"
            level(v_, k_, col, "dot" if k_.startswith("M") else "dash")
    if opts.get("cme") and cme and cme.get("level"):
        level(cme["level"], "08:20 CME", "#a78bfa", "dash", 2)
        g_ = cme.get("sig")
        if g_ and df.index[0] <= g_["time"] <= df.index[-1]:
            fig.add_annotation(x=g_["time"], y=g_["price"], text=("▼ SELL" if g_["side"] == "SELL" else "▲ BUY"),
                               showarrow=True, arrowhead=2, font=dict(size=10, color="#a78bfa"),
                               arrowcolor="#a78bfa", row=1, col=1)
    if opts["asia"] and L["asia_hi"]:
        t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
        fig.add_shape(type="rect", x0=t0 - timedelta(hours=4), x1=t0, y0=L["asia_lo"], y1=L["asia_hi"],
                      fillcolor="rgba(56,189,248,0.12)", line=dict(color="#38bdf8", width=1), row=1, col=1)
        fig.add_annotation(x=t0 - timedelta(hours=4), y=L["asia_hi"], text="Asian Range", showarrow=False,
                           font=dict(size=9, color="#38bdf8"), xanchor="left", yanchor="bottom", row=1, col=1)
    if opts["kz"] and tf in ("1m", "5m", "15m", "30m", "1h"):
        for d in sorted(set(df.index.date))[-3:]:
            base = datetime(d.year, d.month, d.day, tzinfo=NY)
            for nm, a, b, col in (("London KZ", 2, 5, "rgba(212,175,55,0.07)"), ("NY KZ", 7, 10, "rgba(34,197,94,0.07)"),
                                  ("London Close", 10, 12, "rgba(239,68,68,0.06)"), ("CBDR", 14, 20, "rgba(148,163,184,0.05)")):
                x0, x1 = base + timedelta(hours=a), base + timedelta(hours=b)
                if x1 < df.index[0] or x0 > df.index[-1]:
                    continue
                fig.add_vrect(x0=x0, x1=x1, fillcolor=col, line_width=0, row=1, col=1,
                              annotation_text=nm, annotation_position="top left", annotation_font_size=8,
                              annotation_font_color="#6b7280")
            fig.add_vline(x=base + timedelta(hours=8, minutes=20), line=dict(color="#334155", width=1, dash="dot"), row=1, col=1)
    if opts["pd"]:
        for x in prem + disc:
            col = "rgba(239,68,68,0.16)" if x["side"] == "bear" else "rgba(34,197,94,0.16)"
            x0 = max(x["time"], df.index[0])
            if x["lo"] == x["hi"]:
                fig.add_shape(type="line", x0=x0, x1=x_end, y0=x["lo"], y1=x["lo"], row=1, col=1,
                              line=dict(color="#ef4444" if x["side"] == "bear" else "#22c55e", width=1, dash="dot"))
            else:
                fig.add_shape(type="rect", x0=x0, x1=x_end, y0=x["lo"], y1=x["hi"], fillcolor=col, line_width=0, row=1, col=1)
            fig.add_annotation(x=x_end, y=x["hi"], text=f"{x['tf']} {x['kind']}", showarrow=False, xanchor="right",
                               yanchor="bottom", font=dict(size=8, color="#cbd5e1"), row=1, col=1)
    if opts.get("ote") and ote:
        lo_, hi_ = sorted((ote["62"], ote["79"]))
        fig.add_shape(type="rect", x0=df.index[max(0, len(df) - 40)], x1=x_end, y0=lo_, y1=hi_,
                      fillcolor="rgba(212,175,55,0.14)", line=dict(color="#d4af37", width=1, dash="dot"), row=1, col=1)
        fig.add_annotation(x=x_end, y=hi_, text=f"OTE 62-79% · 70.5% {ote['705']:,.2f}", showarrow=False, xanchor="right",
                           yanchor="bottom", font=dict(size=9, color="#d4af37"), row=1, col=1)
    for x in (bset if opts.get("b") else ()):
        if x["state"] not in ("ENTRY", "WAIT"):
            continue
        cb_ = "#22c55e" if x["side"] == "BUY" else "#ef4444"
        xb = min(max(x["shift"], df.index[0]), df.index[-1])
        for y0_, y1_, fc in ((x["entry"], x["tp"], "rgba(34,197,94,0.13)"), (x["entry"], x["sl"], "rgba(239,68,68,0.13)")):
            fig.add_shape(type="rect", x0=xb, x1=x_end, y0=min(y0_, y1_), y1=max(y0_, y1_), fillcolor=fc, line_width=0, row=1, col=1)
        for nm, y_, c_ in ((f"B {x['side']} entry", x["entry"], cb_), ("B stop", x["sl"], "#ef4444"), ("B TP1", x["tp"], "#22c55e")):
            fig.add_shape(type="line", x0=xb, x1=x_end, y0=y_, y1=y_, line=dict(color=c_, width=2, dash="dash"), row=1, col=1)
            fig.add_annotation(x=xb, y=y_, text=f"{nm} {y_:,.2f}", showarrow=False, xanchor="right", yanchor="middle",
                               font=dict(size=10, color=c_), row=1, col=1)
    n = min(len(df), show_n)
    ys = df.iloc[-n:]
    pad = (ys["high"].max() - ys["low"].min()) * 0.12
    fig.update_layout(height=600, template="plotly_dark", paper_bgcolor="#05070b", plot_bgcolor="#05070b",
                      margin=dict(l=4, r=70, t=8, b=8), showlegend=False, dragmode="pan", uirevision=tf,
                      xaxis_rangeslider_visible=False)
    fig.update_xaxes(range=[df.index[-n], x_end], gridcolor="#0f141d")
    fig.update_yaxes(side="right", gridcolor="#0f141d")
    fig.update_yaxes(range=[ys["low"].min() - pad, ys["high"].max() + pad], row=1, col=1)
    fig.update_yaxes(range=[-105, 5], row=2, col=1)
    if tf not in ("1D", "1W", "1M"):
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "sun"])])
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})


def mini_chart(df, tf, show_n):
    n = min(len(df), max(60, show_n // 2))
    d = df.iloc[-n:]
    fig = go.Figure(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                   increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                                   increasing_fillcolor="#22c55e", decreasing_fillcolor="#ef4444"))
    fig.update_layout(height=230, template="plotly_dark", paper_bgcolor="#05070b", plot_bgcolor="#05070b",
                      margin=dict(l=2, r=50, t=4, b=4), showlegend=False, dragmode="pan", uirevision=tf,
                      xaxis_rangeslider_visible=False)
    fig.update_xaxes(gridcolor="#0f141d")
    fig.update_yaxes(side="right", gridcolor="#0f141d")
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True, "displaylogo": False})


BIAS_TFS = ["1M", "1W", "1D", "4h", "3h", "2h", "1h", "30m", "15m", "5m", "1m"]
MATRIX_TFS = ["1W", "1D", "4h", "1h", "15m"]

CLOCKS = """
<div id="clk" style="display:flex;gap:14px;justify-content:flex-end;font-family:monospace;font-size:13px;color:#7b8494"></div>
<script>
const Z=[["TOKYO","Asia/Tokyo",[9,18]],["LONDON","Europe/London",[8,17]],["NEW YORK","America/New_York",[8,17]]];
function t(){let h="";for(const [n,z,s] of Z){const d=new Date(new Date().toLocaleString("en-US",{timeZone:z}));
const on=d.getHours()>=s[0]&&d.getHours()<s[1]&&d.getDay()>0&&d.getDay()<6;
h+=`<div style="padding:4px 10px;border:1px solid ${on?'#d4af37':'#1c2230'};border-radius:8px;background:#0b0f16">
<div style="font-size:9px;letter-spacing:1.5px;color:${on?'#d4af37':'#6b7280'}">${n}${on?' ● OPEN':''}</div>
<div style="color:${on?'#f5f5f5':'#7b8494'};font-size:15px">${d.toTimeString().slice(0,8)}</div></div>`;}
document.getElementById("clk").innerHTML=h;}t();setInterval(t,1000);
</script>
"""

STATE_CLS = {"VALID": "up", "FORMING": "gd", "ALMOST": "gd", "INVALID": "dn", "INVALIDATED": "dn"}


def signal_card(pl):
    s = pl["sig"]
    bull = pl["side"] == "BUY"
    tps = ""
    for i, (n_, v) in enumerate(s["tps"]):
        rr = abs(v - s["entry"]) / s["risk"]
        tps += f"<div>TP{i + 1}: <b>{v:,.2f}</b> <span class='mu'>· 1:{rr:.1f} · {n_}</span></div>"
    ote = s.get("ote")
    o = (f"<div>OTE zone: <b>{ote['62']:,.2f} – {ote['79']:,.2f}</b> <span class='mu'>(70.5% = {ote['705']:,.2f})</span>"
         f"{' <span class=gd>← price is in OTE now</span>' if ote['now_in'] else ''}</div>") if ote else ""
    return (f"<div class='sig'><div style='font-size:15px;font-weight:800' class='{'up' if bull else 'dn'}'>"
            f"{'🟢' if bull else '🔴'} {pl['side']} XAUUSD · 15 Minutes · Tier {pl['grade']}</div>"
            f"<div class='mu'>{s['time'].strftime('%a %d %b %H:%M')} ET (New York)</div>"
            f"<div class='h' style='margin-top:5px'>Trade levels</div>"
            f"<div>Entry: <b>{s['entry']:,.2f}</b></div>{o}"
            f"<div>Stop loss: <b>{s['sl']:,.2f}</b> <span class='mu'>(beyond the raid)</span></div>"
            + (f"<div class='mu'>ICT 5-day ADR stop: {s['adr_stop']:,.2f}</div>" if s["adr_stop"] else "")
            + tps
            + (f"<div>Risk-to-reward: <b>1:{s['rr']:.1f}</b></div>" if s["rr"] else "")
            + "<div class='mu' style='margin-top:4px'>Live data · ICT multi-factor checklist · market structure. You take the decision.</div></div>")


def main():
    st.set_page_config(page_title="SAJID ICT LIVE", page_icon="🟡", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    import streamlit.components.v1 as components
    h1c, h2c = st.columns([5, 4])
    h1c.markdown("<div style='font-size:20px;font-weight:800;color:#d4af37;padding-top:6px'>SAJID ICT LIVE "
                 "<span class='mu' style='font-size:12px'>XAU/USD · ICT Monthly Mentorship model</span></div>",
                 unsafe_allow_html=True)
    with h2c:
        components.html(CLOCKS, height=58)
    c1, c2, c3 = st.columns([5, 5, 2])
    tfs = ["1m", "5m", "15m", "30m", "1h", "2h", "3h", "4h", "1D", "1W"]
    if hasattr(c1, "segmented_control"):
        tf = c1.segmented_control("Timeframe", tfs, default="15m", key="tf", label_visibility="collapsed") or "15m"
    else:
        tf = c1.radio("Timeframe", tfs, index=2, horizontal=True, key="tf", label_visibility="collapsed")
    k = c2.columns(8)
    opts = {"pd": k[0].checkbox("PD arrays", True), "levels": k[1].checkbox("Key levels", True),
            "asia": k[2].checkbox("Asia", True), "ote": k[3].checkbox("OTE", True), "kz": k[4].checkbox("Killzones", False),
            "piv": k[5].checkbox("Pivots", False), "cme": k[6].checkbox("8:20 1m", False),
            "b": k[7].checkbox("B setups", True)}
    show_n = c3.slider("Candles", 60, 600, 200, 20, label_visibility="collapsed")
    with st.expander("Your HTF notes (ICT: seasonal tendency, quarterly outlook, interest rates, COT – set by you)"):
        q1, q2 = st.columns(2)
        season = {"quarter": q1.selectbox("Current / new quarter expected", ["Not set", "Bullish", "Bearish"], key="q"),
                  "season": q2.selectbox("Seasonal tendency (not required)", ["Not set", "Bullish", "Bearish"], key="s")}

    @st.fragment(run_every=REFRESH_SEC)
    def live():
        try:
            m15, src = gold("15m")
            h1, _ = gold("1h")
            h4, _ = gold("4h")
            d1, _ = gold("1D")
            w1, _ = gold("1W")
            mo, _ = gold("1M")
        except Exception as e:
            st.error(f"Price data not available right now ({e}). Retrying…")
            return
        L = day_levels(m15, h1)
        p = L["price"]
        now = datetime.now(NY)

        # ---------------- bias on every timeframe
        bmap = {}
        for t in BIAS_TFS:
            try:
                bmap[t] = bias(gold(t)[0])[0]
            except Exception:
                bmap[t] = 0
        pills = "".join(
            f"<span class='pill {'up' if v > 0 else 'dn' if v < 0 else ''}'>{t} {'▲ Bull' if v > 0 else '▼ Bear' if v < 0 else '• Neutral'}</span>"
            for t, v in bmap.items())

        @st.fragment(run_every=CHART_SEC)
        def live_price():
            try:
                q = float(gold("1m")[0]["close"].iloc[-1]) 
            except Exception:
                q = p
            t_ = datetime.now(NY)
            st.markdown(f"<div class='card' style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap'>"
                        f"<span style='font-size:18px;font-weight:800'>{q:,.2f}</span><span>{pills}</span>"
                        f"<span class='mu'>NY {t_.strftime('%a %H:%M')} · <span class='gd'>{session_now(t_)}</span> · {src}</span></div>",
                        unsafe_allow_html=True)

        live_price()

        # ---------------- analysis
        frames = {"1M": mo, "1W": w1, "1D": d1, "4h": h4, "1h": h1, "15m": m15}
        arr = {t: pd_arrays(frames[t], t) + liquidity_pools(frames[t], t) for t in frames}
        mx = [x for t in MATRIX_TFS for x in arr[t]]
        htf = arr["1W"] + arr["1D"] + arr["4h"] + arr["1h"]
        prem, disc, inside = matrix(mx, p)
        dr = {t: dealing_range(frames[t]) for t in ("1M", "1W", "1D", "4h", "1h")}
        brk = [breaker_warning(d1, "Daily"), breaker_warning(w1, "Weekly")]
        plans = entry_plan(L, m15, bmap["1D"], bmap["4h"], arr["1D"], arr["4h"], arr["15m"], arr["1h"], dr["1D"], brk,
                           L["today"].weekday(), season, arr["1W"])
        cal = calendar()
        bset, b_err = [], ""
        try:
            bset = b_setups(L, m15, gold("5m")[0], arr, plans, bmap, brk)
        except Exception as e:
            b_err = str(e)[:60]

        # ---------------- chart (clean) + signal side panel
        left, right = st.columns([7, 4])
        with left:
            pool = mx if tf in ("1m", "5m", "15m") else htf
            pool = [x for x in pool if "Equal" not in x["kind"]]
            show_p = nearest(pool, p, True, 3)
            show_d = nearest(pool, p, False, 3)
            active = next((pl for pl in plans if pl["state"] in ("VALID", "ALMOST") and pl["ote"]), None)
            piv = pivots(L) if opts["piv"] else None
            cme = None
            if opts["cme"]:
                try:
                    cme = cme_rule(gold("1m")[0], L)
                except Exception as e:
                    cme = {"level": None, "state": "ERROR", "msg": f"1m data not available ({str(e)[:60]})"}

            @st.fragment(run_every=CHART_SEC)
            def live_chart():                                # only the candles, so they move without waiting for the analysis
                ch_df, c_src = gold(tf)
                on, txt = feed().status()
                st.markdown(f"<div class='mu'><b class='{'up' if on else 'gd'}'>● {txt}</b> · XAU/USD · {tf} · {c_src} · "
                            f"last candle {ch_df.index[-1].strftime('%a %H:%M')} ET · scroll to zoom, drag to move (zoom is kept on refresh)</div>",
                            unsafe_allow_html=True)
                draw_chart(ch_df, tf, L, show_p, show_d, show_n, opts, active["ote"] if active else None, piv, cme, bset)

            live_chart()
            o1, o2 = st.columns(2)
            for col, inst, nm in ((o1, "DXY", "US Dollar Index (DXY)"), (o2, "XAG", "Silver XAG/USD")):
                with col:
                    try:
                        odf, osrc = other(inst, tf if tf != "1W" else "1D")
                        ob = {t: bias(other(inst, t)[0])[0] for t in ("1D", "4h", "1h", "15m")}
                    except Exception as e:
                        st.markdown(f"<div class='card'><div class='h'>{nm}</div><div class='mu'>not available ({str(e)[:60]})</div></div>",
                                    unsafe_allow_html=True)
                        continue
                    pills_o = "".join(f"<span class='pill {'up' if v > 0 else 'dn' if v < 0 else ''}'>{t} {'▲' if v > 0 else '▼' if v < 0 else '•'}</span>"
                                      for t, v in ob.items())
                    if inst == "DXY":
                        dd = ob["1D"] + ob["4h"]
                        note = ("Dollar bearish → intermarket supports gold BUYS" if dd < 0 else
                                "Dollar bullish → intermarket supports gold SELLS" if dd > 0 else "Dollar mixed")
                    else:
                        sd = ob["1D"] + ob["4h"]
                        note = ("Silver bullish – same side as gold buys" if sd > 0 else
                                "Silver bearish – same side as gold sells" if sd < 0 else "Silver mixed")
                    st.markdown(f"<div class='card'><div class='h'>{nm} · {osrc}</div><div>{pills_o}</div>"
                                f"<div class='gd'>{note}</div></div>", unsafe_allow_html=True)
                    mini_chart(odf, tf, show_n)
        with right:
            try:
                nye = ny_expansion(L, gold("5m")[0])
            except Exception:
                nye = []
            nye_cards = ""
            for x in nye:
                if x["state"] == "VALID":
                    g = x["sig"]
                    bl = x["side"] == "BUY"
                    nye_cards += (f"<div class='sig' style='margin-top:6px'><div style='font-weight:800' class='{'up' if bl else 'dn'}'>"
                                  f"{'🟢' if bl else '🔴'} {x['side']} XAUUSD · NY Expansion · 5 Minutes</div>"
                                  f"<div class='mu'>{g['time'].strftime('%a %d %b %H:%M')} ET</div>"
                                  f"<div>Entry: <b>{g['entry']:,.2f}</b></div><div>Stop loss: <b>{g['sl']:,.2f}</b> <span class='mu'>(20 pips)</span></div>"
                                  f"<div>Target: <b>{g['tp']:,.2f}</b> <span class='mu'>(20 pips fixed · 1:1)</span></div></div>")
            alerts = [pl for pl in plans if pl["state"] in ("FORMING", "ALMOST")] + \
                     [{"side": x["side"], "state": "FORMING", "msg": x["msg"]} for x in nye if x["state"] == "FORMING"]
            st.markdown("<div class='card'><div class='h'>⏳ Setup alerts · forming</div>"
                        + ("".join(f"<div style='margin-bottom:4px'><b class='{'up' if pl['side'] == 'BUY' else 'dn'}'>{pl['side']}</b> "
                                   f"<span class='gd'>[{pl['state']}]</span> {pl['msg']}</div>" for pl in alerts)
                           or "<div class='mu'>No setup forming right now.</div>") + "</div>", unsafe_allow_html=True)
            if opts["cme"] and cme:
                cc = "up" if cme.get("sig", {}).get("side") == "BUY" else "dn" if cme.get("sig") else "gd"
                st.markdown(f"<div class='card'><div class='h'>🟣 08:20 CME · 1m close rule <span class='mu'>(extra – not in ICT slides)</span></div>"
                            f"<div><span class='{cc}'>[{cme['state']}]</span> {cme['msg']}</div></div>", unsafe_allow_html=True)
            if opts["piv"] and piv:
                fl = pivots_filled(piv, L)
                done = sum(fl.values())
                st.markdown("<div class='card'><div class='h'>IPDA fills four numbers daily · pivots</div>"
                            f"<div class='mu'>Traded to today: {done} of {len(piv)} levels</div><table class='t'>"
                            + "".join(f"<tr><td class='{'up' if k_ == 'Central Pivot' else ''}'>{'✅' if fl.get(k_) else '▫️'} {k_}</td>"
                                      f"<td style='text-align:right'>{piv[k_]:,.2f}</td>"
                                      f"<td style='text-align:right' class='mu'>{(piv[k_] - p) / PIP:+,.0f}p</td></tr>" for k_ in PIV_ORDER)
                            + "</table></div>", unsafe_allow_html=True)
            valid = [pl for pl in plans if pl["state"] == "VALID" and pl["sig"]]
            st.markdown("<div class='card'><div class='h'>✅ Valid entries</div>"
                        + ("".join(signal_card(pl) for pl in valid) + nye_cards or
                           "<div class='mu'>No validated setup – waiting for HTF direction, raid of the opening price / Asian range, 15m PD array and sentiment.</div>")
                        + "</div>", unsafe_allow_html=True)
            try:
                bs = "".join(b_card(x) for x in bset) if not b_err else f"<div class='mu'>Not available right now ({b_err})</div>"
            except Exception as e:
                bs = f"<div class='mu'>Not available right now ({str(e)[:60]})</div>"
            st.markdown("<div class='card'><div class='h'>⚠️ Grade B entries · risky</div>"
                        "<div class='mu'>Sweep + 15m/5m shift + FVG or order block. Higher timeframes may not agree.</div>"
                        + (bs or "<div class='mu'>Full setup is active – see Valid entries.</div>") + "</div>", unsafe_allow_html=True)
            try:
                lw = own_weeks(d1)
                lf = {**frames, "1W": lw, "1M": own_weeks(d1, True)}
                lq_card = liquidity_card(liquidity_targets(L, arr, lw, m15, h1, bmap, now), swept_today(L, lw, frames, m15, h1), L,
                                         htf_pools(lf, p, m15, h1))
            except Exception as e:
                lq_card = f"<div class='card'><div class='h'>🧲 Liquidity targets · today</div><div class='mu'>Not available right now ({str(e)[:60]})</div></div>"
            st.markdown(lq_card, unsafe_allow_html=True)
            rec_slot = st.empty()                        # filled last, so counting never delays the page
            bad = [pl for pl in plans if pl["state"] in ("INVALID", "INVALIDATED")] + [x for x in nye if x["state"] == "INVALID"]
            st.markdown("<div class='card'><div class='h'>⛔ Invalid entries</div>"
                        + ("".join(f"<div><b class='dn'>{pl['side']}</b> – {pl['msg']}</div>" for pl in bad)
                           or "<div class='mu'>None</div>") + "</div>", unsafe_allow_html=True)
            try:
                dxs = sum(np.sign(bias(other("DXY", t)[0])[0]) for t in ("1D", "4h"))
            except Exception:
                dxs = 0
            holds = holding_plans(bmap, arr, L, h1, brk, dxs)
            rg = holds[0]["range"]
            pos = (p - rg["lo"]) / (rg["hi"] - rg["lo"]) * 100 if rg["hi"] > rg["lo"] else 50
            live_ = [x for x in holds if x["state"] in ("VALID", "ALMOST", "FORMING")]
            st.markdown("<div class='card'><div class='h'>📅 Holding trades · BUY and SELL · hours to 2 days</div>"
                        f"<div class='mu'>5-day range {rg['lo']:,.2f} – {rg['hi']:,.2f} · price is in "
                        f"<b class='{'up' if pos < 50 else 'dn'}'>{'DISCOUNT' if pos < 50 else 'PREMIUM'}</b> ({pos:.0f}%)</div>"
                        + ("" if live_ else "<div class='gd'>No holding trade right now. Waiting is the right call.</div>")
                        + "".join(hold_card(x, bool(live_) and x is live_[0]) for x in holds) + "</div>", unsafe_allow_html=True)
            seq = " → ".join(f"<span class='{'up' if bmap[t] > 0 else 'dn' if bmap[t] < 0 else ''}'>{t}</span>" for t in ("1M", "1W", "1D", "4h"))
            st.markdown(f"<div class='card'><div class='h'>HTF sequence · MWD</div>"
                        f"<div>Search PD arrays {seq} → <b class='gd'>execute 1H / 15m</b></div>"
                        f"<div style='margin-top:4px'>{mwd_text(bmap['1M'], bmap['1W'], bmap['1D'])}</div>"
                        + "".join(f"<div class='dn' style='margin-top:3px'>⚠ {b}</div>" for b in brk if b) + "</div>",
                        unsafe_allow_html=True)
            lt, when = last_traded(htf, h1.tail(120))
            if lt:
                st.markdown(f"<div class='card'><div class='h'>Last PD array traded to</div>"
                            f"<div>{lt['tf']} {'Bearish' if lt['side'] == 'bear' else 'Bullish'} {lt['kind']} "
                            f"({lt['lo']:,.2f}) · {when.strftime('%a %H:%M')}</div>"
                            f"<div class='gd'>→ opposite spectrum sought next: "
                            f"{'DISCOUNT arrays below' if lt['side'] == 'bear' else 'PREMIUM arrays above'}</div></div>",
                            unsafe_allow_html=True)

        # ---------------- PD array matrix + HTF key levels
        m1, m2, m3 = st.columns(3)
        m1.markdown(f"<div class='prem'><div class='h' style='color:#ef4444'>Premium PD arrays · sell zones above</div>"
                    f"{arr_rows(prem, p, 'dn')}</div>", unsafe_allow_html=True)
        m2.markdown(f"<div class='disc'><div class='h' style='color:#22c55e'>Discount PD arrays · buy zones below</div>"
                    f"{arr_rows(disc, p, 'up')}</div>", unsafe_allow_html=True)
        poi = []
        if len(mo) > 2:
            poi += [("Previous month high", float(mo["high"].iloc[-2])), ("Previous month low", float(mo["low"].iloc[-2]))]
        if len(w1) > 2:
            poi += [("Previous week high", float(w1["high"].iloc[-2])), ("Previous week low", float(w1["low"].iloc[-2]))]
        poi += [("Previous day high", L["pdh"]), ("Previous day low", L["pdl"])]
        for t in ("1W", "1D", "4h"):
            up_ = [x for x in prem if x["tf"] == t][:1]
            dn_ = [x for x in disc if x["tf"] == t][:1]
            poi += [(f"{t} POI above · {x['kind']}", x["lo"]) for x in up_] + [(f"{t} POI below · {x['kind']}", x["hi"]) for x in dn_]
        for t in ("1W", "1D", "4h"):
            r = dr[t]
            poi.append((f"{t} equilibrium 50% ({r['zone']})", r["eq"]))
        poi = sorted([x for x in poi if x[1] is not None], key=lambda x: -x[1])
        rows = "".join(f"<tr><td class='{'dn' if v > p else 'up'}'>{n_}</td><td style='text-align:right'>{v:,.2f}</td>"
                       f"<td style='text-align:right' class='mu'>{(v - p) / PIP:+,.0f}p</td></tr>" for n_, v in poi)
        m3.markdown(f"<div class='card'><div class='h'>HTF key levels · points of interest</div><table class='t'>{rows}</table></div>",
                    unsafe_allow_html=True)
        if inside:
            st.markdown("<div class='card'><div class='h'>Price is trading inside</div>"
                        + ", ".join(f"{x['tf']} {'Bearish' if x['side'] == 'bear' else 'Bullish'} {x['kind']}" for x in inside)
                        + "</div>", unsafe_allow_html=True)

        # ---------------- entry checklists
        e1, e2 = st.columns(2)
        for col, pl in zip((e1, e2), plans):
            items = "".join(f"<div>{'✅' if ok else ('❌' if req else '▫️')} {txt}{' <span class=mu>(required)</span>' if req else ''}</div>"
                            for txt, ok, req in pl["chk"])
            ote = pl["ote"]
            o = (f"<div style='margin-top:4px'>Optimal Trade Entry (62–79%): <b>{ote['62']:,.2f} – {ote['79']:,.2f}</b>"
                 f"{' · <span class=gd>price in OTE</span>' if ote['now_in'] else ''}</div>") if ote else ""
            tg = ""
            if pl["sig"] and pl["sig"]["tps"]:
                tg = "<div style='margin-top:4px'>How far it can go: " + " → ".join(f"{v:,.2f} <span class='mu'>({n_})</span>" for n_, v in pl["sig"]["tps"]) + "</div>"
            col.markdown(f"<div class='card'><div class='h'>{pl['side']} checklist · {pl['score']}/{pl['n']} · "
                         f"<span class='{STATE_CLS[pl['state']]}'>{pl['state']}</span></div>{items}{o}{tg}</div>",
                         unsafe_allow_html=True)

        # ---------------- weekly profile + daily expectations
        wp = weekly_profile(L, bmap["1W"] or bmap["1D"], prem, disc, arr["1D"])
        wk_rows = "".join(f"<tr><td>{r['day']}</td><td>O {r['open']:,.2f}</td><td>H {r['high']:,.2f}</td><td>L {r['low']:,.2f}</td>"
                          f"<td>C {r['close']:,.2f}</td></tr>" for r in wp["rows"])
        exp = "".join(f"<tr><td style='white-space:nowrap'><b class='{'gd' if d == wp['today'] else ''}'>{d}{' ◀ today' if d == wp['today'] else ''}</b></td><td>{t}</td></tr>"
                      for d, t in wp["expect"].items())
        fib = wp["fib"]
        w1c, w2c = st.columns(2)
        w1c.markdown(f"<div class='card'><div class='h'>Weekly range profile</div>"
                     f"<div class='gd' style='font-size:14px;font-weight:700'>{wp['profile']}</div>"
                     f"<div class='mu'>High of week so far: {wp['hi_day']} · low of week so far: {wp['lo_day']} · "
                     f"Mon–Wed consolidation: {'yes' if wp['consolid'] else 'no'}</div>"
                     + "".join(f"<div style='margin-top:3px'>{n_}</div>" for n_ in wp["notes"])
                     + (f"<div style='margin-top:3px'>Midweek rally projection (fulcrum {fib['fulcrum']:,.2f}): 1.27 = {fib['1.27']:,.2f} · 1.68 = {fib['1.68']:,.2f}</div>"
                        if fib and (bmap["1W"] or bmap["1D"]) > 0 else "")
                     + f"<table class='t' style='margin-top:4px'>{wk_rows}</table></div>", unsafe_allow_html=True)
        w2c.markdown(f"<div class='card'><div class='h'>What to expect each day</div>"
                     f"<table class='t'>{exp or '<tr><td>Weekly bias neutral – wait for direction</td></tr>'}</table></div>",
                     unsafe_allow_html=True)

        # ---------------- day template + sessions
        name, steps = day_template(L, bmap["1D"], bmap["4h"])
        s1, s2 = st.columns(2)
        s1.markdown(f"<div class='card'><div class='h'>Today's candle · {name} (open · Judas · high/low · close)</div>"
                    + "".join(f"<div>{'✅' if ok else '▫️'} {t}</div>" for t, ok in steps) + "</div>", unsafe_allow_html=True)
        pb = session_playbook(L, bmap["1D"], bmap["4h"], arr["1h"], arr["4h"], cal)
        s2.markdown("<div class='card'><div class='h'>Session playbook · Asia · London · New York</div>"
                    + "".join(f"<div style='margin-bottom:4px'><b class='gd'>{a}:</b> {b}</div>" for a, b in pb) + "</div>",
                    unsafe_allow_html=True)

        # ---------------- reversals + consolidation
        rv = reversals(L, htf + arr["15m"], w1, d1)
        cs = consolidation(d1, bmap["1D"], bmap["4h"], p)
        r1, r2 = st.columns(2)
        r1.markdown("<div class='card'><div class='h'>Eight reversals that can be traded</div><table class='t'>"
                    + "".join(f"<tr><td>{'✅' if ok else '▫️'} {n_}</td><td style='text-align:right'>{f2(lv_)}</td></tr>"
                              f"<tr><td colspan=2 class='mu' style='padding-left:22px'>{s_}</td></tr>" for n_, lv_, s_, ok in rv)
                    + "</table><div class='mu'>Never trade a raid alone – PD array confluence is required.</div></div>",
                    unsafe_allow_html=True)
        r2.markdown(f"<div class='card'><div class='h'>Trading in consolidations</div>"
                    f"<div>20-day range {cs['lo']:,.2f} – {cs['hi']:,.2f} · equilibrium {cs['eq']:,.2f} · price {cs['where']}</div>"
                    f"<div>{'Market is RANGING (consolidation)' if cs['is_range'] else 'Market is trending (no clean consolidation)'}</div>"
                    f"<div style='margin-top:4px'>{cs['plan']}</div>"
                    f"<div class='mu' style='margin-top:4px'>Retail buys the previous low, sells the previous high and chases breakouts from EQ. "
                    f"Smart money buys under the old low, sells above the old high and fades expansions from EQ.</div></div>",
                    unsafe_allow_html=True)

        # ---------------- news / fundamentals + daily framework & liquidity
        n1, n2, n3 = st.columns(3)
        if cal is not None and len(cal):
            wk = cal[(cal["country"] == "USD") & (cal["impact"].isin(["High", "Medium"]))].sort_values("date")
            rows = ""
            for _, r in wk.iterrows():
                past = r["date"] < now
                rows += (f"<tr style='opacity:{0.45 if past else 1}'><td>{r['date'].strftime('%a %H:%M')}</td>"
                         f"<td class='{'dn' if r['impact'] == 'High' else 'gd'}'>{r['impact']}</td><td>{r['title']}</td>"
                         f"<td class='mu'>F {r.get('forecast', '') or '–'} · P {r.get('previous', '') or '–'}</td></tr>")
            n1.markdown(f"<div class='card'><div class='h'>📰 USD news this week · CPI · PPI · NFP · FOMC (NY time)</div>"
                        f"<table class='t'>{rows}</table></div>", unsafe_allow_html=True)
        else:
            n1.markdown("<div class='card'><div class='h'>📰 USD news</div><div class='mu'>Calendar feed not reachable right now.</div></div>",
                        unsafe_allow_html=True)
        lv = [("IPDA True Day Open (00:00)", L["tdo"]), ("0 GMT open", L["gmt0"]), ("Sunday open", L["sunday_open"]),
              ("Asian range high", L["asia_hi"]), ("Asian range low", L["asia_lo"]),
              ("CBDR high / low", None if not L["cbdr_hi"] else f"{L['cbdr_hi']:,.2f} / {L['cbdr_lo']:,.2f} ({(L['cbdr_hi'] - L['cbdr_lo']) / PIP:,.0f}p)"),
              ("Prev day NY session high", L["pny_hi"]), ("Prev day NY session low", L["pny_lo"]),
              (("Bullish: prev day LOW→HIGH retracement 62–79%" if (bmap["1D"] + bmap["4h"]) >= 0 else
                "Bearish: prev day HIGH→LOW retracement 62–79%"), retr(L["pdl"], L["pdh"], (bmap["1D"] + bmap["4h"]) >= 0)),
              (("Bullish: prev NY session LOW→HIGH retracement 62–79%" if (bmap["1D"] + bmap["4h"]) >= 0 else
                "Bearish: prev NY session HIGH→LOW retracement 62–79%"), retr(L["pny_lo"], L["pny_hi"], (bmap["1D"] + bmap["4h"]) >= 0)),
              ("Intra-week high", L["iw_hi"]), ("Intra-week low", L["iw_lo"]),
              ("5-day ADR", None if not L.get("adr") else f"${L['adr']:,.2f} ({L['adr'] / PIP:,.0f}p) · used {L['adr_used']:.0f}%"),
              ("ADR projected high / low", None if not L.get("adr") else f"{L['adr_hi']:,.2f} / {L['adr_lo']:,.2f}")]
        rows = "".join(f"<tr><td>{a}</td><td style='text-align:right'>{b if isinstance(b, str) else f2(b)}</td></tr>" for a, b in lv)
        n2.markdown(f"<div class='card'><div class='h'>Daily range framework (NY time)</div><table class='t'>{rows}</table></div>",
                    unsafe_allow_html=True)
        liq = [x for x in htf if "Equal" in x["kind"] or x["kind"] in ("Old High", "Old Low")]
        liq = dedupe_levels(liq)
        bsl = sorted([x for x in liq if x["side"] == "bear" and x["lo"] > p], key=lambda x: x["lo"])[:5]
        ssl = sorted([x for x in liq if x["side"] == "bull" and x["hi"] < p], key=lambda x: -x["hi"])[:5]
        lq = "".join(f"<tr><td class='dn'>Buy-side · {x['tf']} {x['kind']}</td><td style='text-align:right'>{x['lo']:,.2f}</td></tr>" for x in bsl)
        lq += "".join(f"<tr><td class='up'>Sell-side · {x['tf']} {x['kind']}</td><td style='text-align:right'>{x['hi']:,.2f}</td></tr>" for x in ssl)
        n3.markdown(f"<div class='card'><div class='h'>Liquidity · buy stops above · sell stops below</div><table class='t'>{lq}</table></div>",
                    unsafe_allow_html=True)

        with st.expander("ICT rule book used by this dashboard"):
            st.markdown(RULES)
        st.markdown(f"<div class='mu' style='text-align:center'>New York time · {now.strftime('%Y-%m-%d %H:%M:%S')} · "
                    f"gold pip = $0.10 · candles {CHART_SEC}s · analysis {REFRESH_SEC}s · SAJID ICT LIVE</div>", unsafe_allow_html=True)
        try:
            rec_card = record_card(record_update(src))
        except Exception as e:
            rec_card = f"<div class='card'><div class='h'>🏆 Win / loss counter</div><div class='mu'>Not available right now ({str(e)[:60]})</div></div>"
        rec_slot.markdown(rec_card, unsafe_allow_html=True)

    live()


RULES = """
**Bias** – Monthly, Weekly, Daily (MWD) and 4H decide direction. Highest importance: Daily or 4H order flow.
Sell premium arrays nested in higher-timeframe premium arrays; buy discount arrays nested in higher-timeframe discount arrays.
Avoid selling if Daily (or Weekly) just made a lower low and rejected (bullish breaker); mirror for buys.

**PD Array Matrix** – Premium: old high, rejection block, bearish OB, FVG, liquidity void, bearish breaker, bearish mitigation block.
Discount: the bullish mirror. The arrays traded to most recently point to the opposite spectrum next.

**HTF sequence** – Search arrays Monthly → Weekly → Daily → 4H, execute on 1H. Shorts from premium, scout the opposing discount array as target.

**Weekly profiles** – Classic Tuesday High of Week (bearish), Wednesday Low of Week (bullish), Consolidation Thursday Reversal (news ~14:00 NY, turtle soup),
Consolidation Midweek Rally (fib 1.27 / 1.68). Sunday opening price filter.

**Daily range** – Asian range 20:00–00:00 NY, IPDA true day open 00:00 NY, London killzone, 08:20 CME open, New York, London close, CBDR.

**Day-trade entries (Sentiment Effect)** – BUY: daily/4H discount array in play, room to the opposing premium array, price drops below the opening price
and the Asian range low into a 15m discount array, leaves fast, 10-period Williams %R most bearish. SELL: mirror. Shorts ideally Mon–Wed, CBDR < 40 pips.

**True day open reset** – Buy at 0 GMT open; sell at 0 GMT open + 20 pips; 5-day ADR as stop.

**Reversals** – PDH, PDL, intra-week high/low, intermediate-term high/low, NY session, London close. Raid + PD array confluence only.

**Consolidations** – Smart money buys under old lows, sells above old highs, fades expansions from equilibrium.

**Scalps** – Asian open (bearish, 15–20 pips, full exit), London (Judas swing, 05–07 retrace, 5m retrace until 05:00), New York (CME 08:20 Judas fade,
targets 5-day ADR + next 4H/1H array, 80% off if ADR before 10:00).

**20 pips per day – New York expansion** – up to 10:00 NY: BUY after NY probes a short-term low formed in the NY open while London
posted the daily low and the 5-day ADR is pending (SELL mirror). 5-minute timing, target 20 pips fixed, stop 20 pips ($2 / $2 on gold).

**Filling the numbers (Pivots toggle)** – the daily range seeks to trade to four levels each day: previous day high or low,
central pivot, R1–R3 / S1–S3 (resistance / support for staged orders) and the M0–M5 midpoints between them.

**08:20 1m close (extra toggle, not from the slides)** – mark the 08:20 CME open; after a Judas move away from it, a 1m close back
through it in the 10:00–11:00 silver bullet. Use only with HTF bias and PD array confluence.

**ADR** – does not have to fill; can be half or twice ADR; filled before NY open + high-impact news later = likely exceeded.
"""

if __name__ == "__main__" and st is not None:
    main()
