# GOLD LIQUIDITY MAP - one-file Streamlit dashboard for gold: draw on liquidity (DOL) and the ICT concept list.
# Entry rules and live price feed are the same as SAJID ICT LIVE. All times are New York time. Gold pip = $0.10.
import html
import os
import threading
import time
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
TF["1D_long"] = ("1", "DAY", "1d", 1200)                  # about 170 weeks, for the weekly candles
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


def _weeks(d1):
    """Weekly candles built from the daily ones: every week opens Sunday 18:00 New York and closes Friday 17:00."""
    day = (d1.index + timedelta(hours=6)).tz_localize(None).normalize()      # 18:00 New York starts the next day
    d1, day = d1[day.weekday != 5], day[day.weekday != 5]                    # no gold trading on Saturday
    day = day.where(day.weekday < 5, day + timedelta(days=1))                # Sunday belongs to the new week
    g = d1.groupby(np.asarray(day - pd.to_timedelta(day.weekday, unit="D")))
    w = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    w.index = (pd.DatetimeIndex(w.index) - timedelta(hours=6)).tz_localize(NY)
    return w


def _gold_history(tf):
    """Freshest gold price available: Dukascopy spot -> Kraken PAXG -> Yahoo futures (delayed)."""
    if tf == "1W":                                        # same source as the other timeframes, never a different one
        try:
            d = _dukascopy("1D_long")
            if len(d) > 200 and (datetime.now(UTC) - d.index[-1]).total_seconds() < 5 * 86400:
                return _weeks(d), "Dukascopy spot"
        except Exception as e:
            LAST_ERR["dukascopy 1W"] = str(e)[:150]
        d, src = _gold_history("1D")
        return _weeks(d), src
    if dk is not None:
        try:
            df = _dukascopy(tf)
            if len(df) > 20 and (datetime.now(UTC) - df.index[-1]).total_seconds() < 5 * 86400:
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
        self.fill, self.fill_at = {}, 0.0                 # minutes borrowed from PAXG until the real ones are published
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
                try:
                    if kind != "PAXG" and self.tail is not None and self.missing() and time.time() - self.fill_at > 20:
                        self.fill_at = time.time()
                        self.fill_gap(_kraken("1m"))
                except Exception as e:
                    self.err["fill"] = str(e)[:150]
            time.sleep(10)

    def fill_gap(self, px):
        """PAXG follows spot gold a few dollars apart: shift it to the published candles of the last hour."""
        with self.lock:
            j = self.tail["close"].iloc[-61:-1].to_frame("a").join(px["close"], how="inner")
            if len(j) < 15:
                return
            gap = (j["a"] - j["close"]).iloc[-30:]
            if abs(gap.median()) > 0.02 * j["a"].iloc[-1]:
                return
            z = px[px.index > self.tail.index[-1]].iloc[:-1]
            self.fill = {int(t.timestamp()): [float(x) + float(gap.median()) for x in v]
                         for t, v in zip(z.index, z[["open", "high", "low", "close"]].to_numpy())}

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
            if self.tail is not None and self.kind != "PAXG":
                end = int(self.tail.index[-1].timestamp())
                rows = {k: list(v) for k, v in self.fill.items() if k > end and market_open(datetime.fromtimestamp(k, UTC))}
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
                with self.lock:
                    b = int(now // 60) * 60
                    ok = self.fill and all(k in self.ticks or k in self.fill for k in range(int(self.tail.index[-1].timestamp()) + 60, b - 60, 60))
                if ok:
                    return True, "LIVE · the last few minutes are approximate (PAXG) for up to 20 minutes after the app opens"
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


TF_LEN = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "1D": timedelta(days=1),
          "1W": timedelta(days=7), "1M": timedelta(days=31)}


def still_there(m15, h1, t, tf, v, up, end=None):
    """False once any candle after the level was made traded through it. The feed's 4h / daily candle that is still
    forming can be missing, so this is checked on the 1h and 15m candles."""
    for df in (h1, m15):
        z = df[df.index >= t + TF_LEN[tf]]
        z = z if end is None else z[z.index < end]
        if len(z) and (z["high"].max() > v if up else z["low"].min() < v):
            return False
    return True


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


# ================================================================ CONCEPT ENGINE (completed candles only, so marks do not repaint)
def atr_s(d, n=14):
    pc = d["close"].shift()
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean().values


def ohlc(d):
    return tuple(d[k].values.astype(float) for k in ("open", "high", "low", "close"))


def mirror(o, h, l, c):
    return -o, -l, -h, -c


def fvgs(d):
    """Three-candle gaps. ce = consequent encroachment (50%). A gap is dropped once a candle closes through it."""
    o, h, l, c = ohlc(d)
    a, out = atr_s(d), []
    for i in range(2, len(d)):
        for bull, lo, hi in ((True, h[i - 2], l[i]), (False, h[i], l[i - 2])):
            if hi - lo < max(0.08 * a[i], PIP):
                continue
            z = slice(i + 1, None)
            if (c[z] < lo).any() if bull else (c[z] > hi).any():
                continue
            hit = np.where(l[z] <= hi if bull else h[z] >= lo)[0]
            ce = (lo + hi) / 2
            deep = (l[z] <= ce).any() if bull else (h[z] >= ce).any()
            out.append({"kind": "FVG", "bull": bull, "lo": lo, "hi": hi, "ce": ce, "i": i, "time": d.index[i - 1],
                        "tap": d.index[i + 1 + hit[-1]] if len(hit) else None,
                        "state": "CE reached" if deep else "tapped" if len(hit) else "open"})
    return out


def structure(d, n=2):
    """BOS = close through a swing with the trend, MSS = close through a swing against it.
    E = extreme the move started from, swept = that extreme first ran an older low / high, disp = displacement."""
    o, h, l, c = ohlc(d)
    a, ev, trend = atr_s(d), [], 0
    sh, sl = swings(d, n)
    for i in range(n * 2, len(d)):
        for bull in (True, False):
            H, Lw, C, O = (h, l, c, o) if bull else (-l, -h, -c, -o)
            top, bot = (sh, sl) if bull else (sl, sh)
            s = next((k for k in reversed(top) if k + n < i + 1 and k < i), None)
            if s is None or C[i] <= H[s] or (C[s + 1:i] > H[s]).any():
                continue
            E = s + int(np.argmin(Lw[s:i + 1]))
            P = next((k for k in reversed(bot) if k < s), None)
            body = max(C[E:i + 1] - O[E:i + 1])
            gap = any(Lw[g] - H[g - 2] > 0.08 * a[g] for g in range(max(E + 1, 2), i + 1))
            t = 1 if bull else -1
            ev.append({"i": i, "s": s, "E": E, "bull": bull, "kind": "MSS" if trend == -t else "BOS", "lvl": h[s] if bull else l[s],
                       "swept": P is not None and Lw[E] < Lw[P], "disp": bool(gap and body > 1.0 * a[i]),
                       "time": d.index[i], "from": d.index[s]})
            trend = t
    return ev


def blocks(d, ev, keep=14):
    """Order block: last opposite candle before the move that broke structure.
    Breaker: the old block at the broken swing, when liquidity was swept first. Mitigation block: the same without a sweep."""
    out = []
    for e in ev[-keep:]:
        o, h, l, c = ohlc(d) if e["bull"] else mirror(*ohlc(d))
        cand = []
        if e["disp"] or e["swept"]:
            j = next((k for k in range(min(e["E"] + 1, e["i"] - 1), max(e["E"] - 6, -1), -1) if c[k] < o[k]), None)
            if j is not None:
                cand.append(("Order Block", j))
        j = next((k for k in range(min(e["s"] + 1, e["E"]), max(e["s"] - 5, -1), -1) if c[k] > o[k]), None)
        if j is not None and e["E"] > e["s"]:
            cand.append(("Breaker" if e["swept"] else "Mitigation Block", j))
        for kind, j in cand:
            if (c[e["i"]:] < l[j]).any():                 # closed through: the zone failed
                continue
            lo, hi = sorted((l[j], h[j]) if e["bull"] else (-l[j], -h[j]))
            out.append({"kind": kind, "bull": e["bull"], "lo": float(lo), "hi": float(hi), "i": j, "e": e["i"], "E": e["E"],
                        "time": d.index[j]})
    seen, uniq = set(), []
    for x in reversed(out):
        k = (x["kind"], x["bull"], round(x["lo"], 2))
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    return uniq


def rejections(d):
    """Long wick at a swing that no candle has closed beyond the body of since."""
    o, h, l, c = ohlc(d)
    sh, sl = swings(d, 2)
    out = []
    for idx, bull in ((sh, False), (sl, True)):
        for i in idx[-15:]:
            rg = h[i] - l[i]
            lo, hi = (l[i], min(o[i], c[i])) if bull else (max(o[i], c[i]), h[i])
            if rg > 0 and hi - lo > 0.4 * rg and not ((c[i + 1:] < lo).any() if bull else (c[i + 1:] > hi).any()):
                out.append({"kind": "Rejection Block", "bull": bull, "lo": lo, "hi": hi, "i": i, "time": d.index[i]})
    return out


def voids(d):
    """Large one-sided candles whose range was not traded back through yet."""
    o, h, l, c = ohlc(d)
    a, out = atr_s(d), []
    for i in range(1, len(d)):
        if h[i] - l[i] > 2 * a[i - 1] and abs(c[i] - o[i]) > 0.7 * (h[i] - l[i]):
            bull = c[i] > o[i]
            if (l[i + 1:].min(initial=np.inf) > o[i]) if bull else (h[i + 1:].max(initial=-np.inf) < o[i]):
                out.append({"kind": "Liquidity Void", "bull": bull, "lo": min(o[i], c[i]), "hi": max(o[i], c[i]), "i": i, "time": d.index[i]})
    return out


def unicorns(gaps, blk):
    """Breaker that overlaps a fair value gap left by the same move."""
    out = []
    for b in blk:
        for g in gaps:
            if b["kind"] == "Breaker" and g["bull"] == b["bull"] and b["E"] <= g["i"] <= b["e"] + 2:
                lo, hi = max(b["lo"], g["lo"]), min(b["hi"], g["hi"])
                if hi > lo:
                    out.append({"kind": "Unicorn", "bull": b["bull"], "lo": lo, "hi": hi, "i": g["i"], "time": b["time"]})
    return out


def sweeps(d, L, look=60):
    """A high / low is run. back = closed back within 3 candles (stop hunt / turtle soup), otherwise price continued."""
    o, h, l, c = ohlc(d)
    n, out = len(d), []
    sh, sl = swings(d, 2)
    lv = [(f"swing {'low' if low else 'high'}", (l if low else h)[k], low, k + 3) for low, ix in ((True, sl), (False, sh)) for k in ix]
    lv += [(nm, v, low, int(d.index.searchsorted(t))) for nm, v, low, t in b_levels(L)]
    for nm, v, low, k0 in lv:
        hit = np.where(l[k0:] < v if low else h[k0:] > v)[0]
        if not len(hit) or k0 + hit[0] < n - look:
            continue
        i = k0 + int(hit[0])
        w = c[i:i + 4]
        back = bool((w > v).any() if low else (w < v).any())
        out.append({"name": nm, "lvl": float(v), "low": low, "i": i, "time": d.index[i], "back": back, "named": not nm.startswith("swing")})
    out.sort(key=lambda x: (x["i"], x["named"]))
    return out


def equals(d):
    """Untaken equal highs (EQH) / equal lows (EQL)."""
    o, h, l, c = ohlc(d)
    sh, sl = swings(d, 2)
    tol, out = max(0.12 * atr(d), 2 * PIP), []
    for idx, low in ((sh, False), (sl, True)):
        v = l if low else h
        for a_, b_ in zip(idx, idx[1:]):
            lvl = min(v[a_], v[b_]) if low else max(v[a_], v[b_])
            if abs(v[a_] - v[b_]) <= tol and b_ - a_ >= 3 and not ((l[b_ + 1:] < lvl).any() if low else (h[b_ + 1:] > lvl).any()):
                out.append({"low": low, "lvl": float(lvl), "time": d.index[a_], "time2": d.index[b_]})
    return out


def low_resistance(d, look=90):
    """Three or more untaken lows stepping up (or highs stepping down) close together: trendline liquidity."""
    o, h, l, c = ohlc(d)
    sh, sl = swings(d, 2)
    a, n, res = atr(d), len(d), {}
    for low, idx in ((True, sl), (False, sh)):
        v = l if low else -h
        run = []
        for k in reversed([k for k in idx if k >= n - look]):
            if v[k + 1:].min(initial=np.inf) <= v[k]:
                continue
            if run and v[run[-1]] - v[k] > 2.5 * a:
                break
            run.append(k)
        if len(run) >= 3:
            lv = [float(abs(v[k])) for k in run]
            res["down" if low else "up"] = {"n": len(run), "near": lv[0], "far": lv[-1], "t0": d.index[run[-1]], "t1": d.index[run[0]]}
    return res


def ote_leg(d, ev):
    """62 / 70.5 / 79% retracement of the last leg that broke structure."""
    if not ev:
        return None
    e = ev[-1]
    o, h, l, c = ohlc(d)
    if e["bull"]:
        a, b = l[e["E"]], h[e["E"]:].max()
        if l[e["E"] + 1:].min(initial=np.inf) < a:
            return None
    else:
        a, b = h[e["E"]], l[e["E"]:].min()
        if h[e["E"] + 1:].max(initial=-np.inf) > a:
            return None
    f = lambda q: b - q * (b - a)
    return {"bull": e["bull"], "62": f(.62), "705": f(.705), "79": f(.79), "a": a, "b": b, "time": d.index[e["E"]]}


def smt(g, o, inverse, fresh=25):
    """Gold against a related market at the last two swing highs / lows. One makes the new extreme, the other fails."""
    j = g[["high", "low"]].join(o[["high", "low"]], how="inner", rsuffix="_o").tail(160)
    if len(j) < 30:
        return []
    oh, ol = (-j["low_o"].values, -j["high_o"].values) if inverse else (j["high_o"].values, j["low_o"].values)
    sh, sl = swings(j, 2)
    out = []
    for idx, high in ((sh, True), (sl, False)):
        if len(idx) < 2 or idx[-1] < len(j) - fresh:
            continue
        a, b = idx[-2], idx[-1]
        gv, ov = (j["high"].values, oh) if high else (-j["low"].values, -ol)
        near = lambda k: ov[max(0, k - 2):k + 3].max()
        g_up, o_up = gv[b] > gv[a], near(b) > near(a)
        if g_up != o_up:
            out.append({"bull": not high, "gold_new": bool(g_up), "time": j.index[b], "lvl": float(abs(gv[b]))})
    return out


def po3(L, m15):
    """Power of 3 today: Asian range = accumulation, first run of one side = manipulation (Judas), then distribution."""
    hi, lo, op = L["asia_hi"], L["asia_lo"], L["tdo"]
    if hi is None or op is None:
        return {"phase": "Accumulation", "txt": "Asian range is forming (20:00-00:00).", "way": 0, "judas": None}
    t0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    z = L["cur"][L["cur"].index >= t0]
    first = None
    for t, r in z.iterrows():
        if r["high"] > hi or r["low"] < lo:
            first = (t, r["high"] - hi > lo - r["low"])
            break
    if first is None:
        return {"phase": "Accumulation", "txt": f"Price is still inside the Asian range {lo:,.2f} - {hi:,.2f}.", "way": 0, "judas": None}
    t, up = first
    after = z[z.index >= t]
    side, nm = ("above", "high") if up else ("below", "low")
    rec = after[after["close"] < op] if up else after[after["close"] > op]
    if not len(rec):
        return {"phase": "Manipulation", "txt": f"Ran {side} the Asian {nm} at {t.strftime('%H:%M')} and has not come back through the "
                f"midnight open {op:,.2f}. It is a Judas swing only if it does.", "way": 0, "judas": None}
    j = {"time": t, "up": up, "back": rec.index[0], "early": t.hour < 5 or 7 <= t.hour < 10}
    way = -1 if up else 1
    gone = (after[after.index >= rec.index[0]]["low"].min() < lo) if up else (after[after.index >= rec.index[0]]["high"].max() > hi)
    ok = (L["price"] < op) if up else (L["price"] > op)
    ph = "Distribution" if gone else "Manipulation done"
    if not ok:
        ph, way = "Mixed", 0
    return {"phase": ph, "way": way, "judas": j,
            "txt": f"False move {side} the Asian {nm} at {t.strftime('%H:%M')}, back through the midnight open at {rec.index[0].strftime('%H:%M')}"
                   + (f", now {'selling' if up else 'buying'}." if ok else ", but price returned again: both sides in play.")}


KZ = [("Asia", 20, 24), ("London", 2, 5), ("New York", 7, 10), ("London Close", 10, 12)]
SB = [("London", 3, 4), ("NY AM", 10, 11), ("NY PM", 14, 15)]
MACRO = [("London 1", 2 + 33 / 60, 3), ("London 2", 4 + 3 / 60, 4.5), ("NY 08:50", 8 + 50 / 60, 9 + 10 / 60),
         ("NY 09:50", 9 + 50 / 60, 10 + 10 / 60), ("NY 10:50", 10 + 50 / 60, 11 + 10 / 60), ("NY 11:50", 11 + 50 / 60, 12 + 10 / 60),
         ("NY 13:10", 13 + 10 / 60, 13 + 40 / 60), ("NY 15:15", 15.25, 15.75)]


def hm(x):
    m = int(round(x * 60))
    return f"{m // 60 % 24:02d}:{m % 60:02d}"


def in_window(t, wins):
    x = t.hour + t.minute / 60 + t.second / 3600
    return next((w for w in wins if w[1] - 1e-6 <= x < w[2] - 1e-6), None)


def window_text(now, wins):
    w = in_window(now, wins)
    if w and now.weekday() < 5:
        return f"<b class='gd'>● {w[0]} NOW</b> until {hm(w[2])}"
    for add in range(0, 5):                                   # next window on a trading day
        d = now + timedelta(days=add)
        x = now.hour + now.minute / 60 if add == 0 else -1
        for w in sorted(wins, key=lambda w: w[1]):
            if w[1] > x and (d.weekday() < 5 and not (d.weekday() == 4 and w[1] >= 17) or d.weekday() == 6 and w[1] >= 18):
                return f"next: {w[0]} {'today' if add == 0 else d.strftime('%a')} {hm(w[1])}-{hm(w[2])}"
    return "—"


def silver_bullet(m5, sw5, now):
    """Latest window of today: a sweep up to one hour before or inside it, then a gap formed inside it."""
    d = m5.iloc[:-1]
    d = d[d.index >= (now - timedelta(hours=16))]
    if len(d) < 10:
        return None
    gaps, res = fvgs(d), None
    for nm, a, b in SB:
        for g in gaps:
            t = g["time"]
            x = t.hour + t.minute / 60
            if t.date() == now.date() and a <= x < b:
                s = [w for w in sw5 if w["back"] and w["low"] == g["bull"] and t - timedelta(minutes=60) <= w["time"] <= t]
                if s:
                    res = {"win": nm, "bull": g["bull"], "lo": g["lo"], "hi": g["hi"], "time": t, "swept": s[-1]["name"], "state": g["state"]}
    return res


def maker_model(d, ev):
    """Rough reading of the 1h curve: a run of breaks one way, then a shift back. Target = where the first curve began."""
    if len(ev) < 3:
        return None
    runs = []
    for e in ev:
        if runs and runs[-1][0]["bull"] == e["bull"]:
            runs[-1].append(e)
        else:
            runs.append([e])
    last = runs[-1]
    nm = lambda bull: "MMBM (buy model)" if bull else "MMSM (sell model)"
    if len(runs) > 1 and len(runs[-2]) >= 2:
        prev, bull = runs[-2], last[0]["bull"]
        seg = d.iloc[prev[0]["s"]:prev[0]["i"] + 1]
        start = d.iloc[prev[0]["E"]]
        tgt = float(max(start["high"], seg["high"].max()) if bull else min(start["low"], seg["low"].min()))
        z = d.iloc[last[0]["i"]:]
        done = bool(z["high"].max() >= tgt if bull else z["low"].min() <= tgt)
        return {"name": nm(bull), "bull": bull, "tgt": tgt, "txt": (f"complete, {tgt:,.2f} was reached" if done else
                f"shifted {'up' if bull else 'down'} {last[0]['time'].strftime('%a %H:%M')}, second half of the curve, aims for {tgt:,.2f}")}
    if len(last) >= 2:
        return {"name": nm(not last[0]["bull"]), "bull": None, "tgt": None,
                "txt": f"first half only: {len(last)} breaks {'up' if last[0]['bull'] else 'down'}, no shift back yet"}
    return None


def analyse(df, L):
    d = df.iloc[:-1].tail(300)
    ev = structure(d)
    g = fvgs(d)
    b = blocks(d, ev)
    return {"d": d, "ev": ev, "fvg": g, "blk": b, "rej": rejections(d), "void": voids(d), "uni": unicorns(g, b), "sw": sweeps(d, L),
            "eq": equals(d), "lrl": low_resistance(d), "ote": ote_leg(d, ev), "atr": atr(d)}


# ================================================================ DRAW ON LIQUIDITY (DOL)
def find_dol(q, bm, a15):
    """The level price is most likely drawn to. Daily + 4H decide; when they disagree 1h, then 15m structure, marked weak."""
    way, weak, why = q["way"], False, "Daily and 4H direction"
    if not way:
        weak = True
        way, why = (int(np.sign(bm["1h"])), "1h direction only") if bm["1h"] else \
            ((1 if a15["ev"][-1]["bull"] else -1) if a15["ev"] else 0, "15m structure only")
    side = q["up"] if way > 0 else q["dn"] if way < 0 else []
    if not side:
        return None
    return {**side[0], "weak": weak, "why": why, "way": way, "next": side[1] if len(side) > 1 else None,
            "opp": ((q["dn"] if way > 0 else q["up"]) or [None])[0]}


def heading(m5):
    """Where the candles are going right now: the last 30 minutes on 5m against the normal 5m range."""
    d = m5.tail(80)
    if len(d) < 20:
        return 0
    mv = float(d["close"].iloc[-1] - d["close"].iloc[-7])
    return int(np.sign(mv)) if abs(mv) > 0.8 * atr(d) else 0


def heading_text(way, dol):
    s = {1: "▲ moving UP", -1: "▼ moving DOWN", 0: "• sideways"}[way]
    if dol and way:
        s += " toward the DOL" if way == dol["way"] else " · pulling back, away from the DOL"
    return s


# ================================================================ SETUPS: sweep -> MSS -> FVG / OB -> pullback (same rules as before), then scored
GRADES = ((9, "A+"), (7, "A"), (5, "B"), (0, "C"))


def make_setups(L, frames, an, arr, bm, dol, smts):
    res = []
    r4 = dealing_range(frames["4h"])
    for tf in ("15m", "5m"):
        A = an[tf]
        for bull in (True, False):
            want = "bear" if bull else "bull"
            tg = [(nm, v) for nm, v, b, _ in b_levels(L) if b != bull]
            if L.get("adr"):
                tg.append(("5-day ADR " + ("high" if bull else "low"), L["adr_hi"] if bull else L["adr_lo"]))
            tg += [(f"{x['tf']} {x['kind']}", x["lo"] if bull else x["hi"]) for t in ("15m", "1h", "4h", "1D") for x in arr[t] if x["side"] == want]
            if dol and (dol["way"] > 0) == bull:
                tg.append(("DOL · " + dol["name"], dol["lvl"]))
            x = b_find(frames[tf], tf, bull, L, tg)
            if not x:
                continue
            if x["stage"] < 3:
                res.append(x)
                continue
            s = 1 if bull else -1
            lo, hi = x["fvg"]
            x["ce"] = (lo + hi) / 2
            risk, ext = abs(x["entry"] - x["sl"]), x["sl"] + s * 3 * PIP
            tps = []
            for v, nm in sorted(((v, nm) for nm, v in tg if s * (v - x["entry"]) >= risk), key=lambda q: s * q[0]):
                if not tps or s * (v - tps[-1][0]) >= 0.5 * risk:
                    tps.append((v, nm, s * (v - x["entry"]) / risk))
            x["tps"] = tps[:3]
            d = frames[tf]
            z = d[d.index >= x["time"]]
            far = float(z["high"].max() if bull else z["low"].min())
            z1, z2 = sorted((far - .62 * (far - ext), far - .79 * (far - ext)))
            over = lambda y: y["bull"] == bull and y["lo"] <= hi and y["hi"] >= lo
            ev = next((e for e in A["ev"] if e["time"] == x["shift"] and e["bull"] == bull), None)
            tm = x["shift"]
            x["chk"] = [
                ("Daily direction agrees", bm["1D"] * s > 0), ("4H direction agrees", bm["4h"] * s > 0),
                ("DOL is on this side", bool(dol and dol["way"] == s)),
                ("Displacement on the shift", bool(ev and ev["disp"])),
                ("Entry in 4H " + ("discount" if bull else "premium"), (x["entry"] < r4["eq"]) == bull),
                ("Entry zone meets OTE 62-79%", z1 <= hi and z2 >= lo),
                ("Order block or breaker at the entry", x["zone"] == "Order Block" or any(over(b) for b in A["blk"])),
                ("Unicorn (breaker + FVG)", any(over(u) for u in A["uni"])),
                ("SMT divergence", any(m["bull"] == bull for m in smts)),
                ("Killzone / Silver Bullet / Macro time", bool(in_window(tm, KZ[1:3]) or in_window(tm, SB) or in_window(tm, MACRO))),
                ("A main level was swept (day, week, session)", not x["swept"].startswith(tf)),
                ("Low resistance toward the target", ("up" if bull else "down") in A["lrl"])]
            x["score"] = sum(ok for _, ok in x["chk"])
            x["grade"] = next(g for m, g in GRADES if x["score"] >= m)
            res.append(x)
    rank = {"ENTRY": 0, "WAIT": 1, "RUNNING": 2, "FORMING": 3}
    return sorted(res, key=lambda x: (rank[x["state"]], -x.get("score", 0), -x["stage"]))


def setup_card(x):
    bull = x["side"] == "BUY"
    cl = "up" if bull else "dn"
    if x["stage"] < 3:
        t = f"✅ {x['tf']} swept the {x['swept']} {x['swept_lvl']:,.2f}"
        if x["stage"] == 1:
            t += f" · waiting for MSS" + (f" (close {'above' if bull else 'below'} {x['need']:,.2f})" if x.get("need") else "")
        else:
            t += " ✅ MSS · " + (x.get("why") or "no open FVG or order block to enter from")
        return f"<div style='margin-top:4px'><b class='{cl}'>{x['side']}</b> <span class='mu'>{t}</span></div>"
    head = {"ENTRY": "PRICE IS AT THE ENTRY", "WAIT": f"WAIT for the pullback to {x['entry']:,.2f}", "RUNNING": "ALREADY MOVED · do not chase"}[x["state"]]
    against = [n for n, ok in x["chk"][:2] if not ok]
    return (f"<div class='sig' style='margin-top:6px'><div style='font-size:15px;font-weight:800' class='{cl}'>{'🟢' if bull else '🔴'} "
            f"{x['side']} XAUUSD · {x['tf']} · Tier {x['grade']} <span class='mu'>({x['score']}/{len(x['chk'])})</span></div>"
            f"<div class='gd'><b>{head}</b></div><div class='mu'>MSS {x['shift'].strftime('%a %d %b %H:%M')} ET (New York)</div>"
            f"<div>✅ Sweep: {x['swept']} {x['swept_lvl']:,.2f} ✅ MSS {x['shift_lvl']:,.2f} ✅ {x['zone']} {x['fvg'][0]:,.2f} – {x['fvg'][1]:,.2f}</div>"
            f"<div>Entry: <b>{x['entry']:,.2f}</b> <span class='mu'>· CE 50% {x['ce']:,.2f}</span></div><div>Stop loss: <b>{x['sl']:,.2f}</b></div>"
            + "".join(f"<div>TP{i + 1}: <b>{v:,.2f}</b> <span class='mu'>· 1:{r:.1f} · {nm}</span></div>" for i, (v, nm, r) in enumerate(x["tps"]))
            + ("<div class='dn'>⚠ Against the higher timeframe</div>" if len(against) == 2 else "")
            + "<details><summary class='mu'>Why this tier</summary>"
            + "".join(f"<div>{'✅' if ok else '▫️'} {n}</div>" for n, ok in x["chk"]) + "</details>"
            + "<div class='mu'>You take the decision.</div></div>")


# ================================================================ WICK GRADIENT LEVELS (confirmation only, never a signal by itself)
WICK_FIB = (0, .125, .25, .375, .5, .625, .75, .875, 1)       # 0 = tip of the wick, 1 = candle body, 0.5 = CE
WICK_TF = {"1W": 104, "1D": 120, "4h": 120}                   # how many closed candles back


def important_wicks(df, tf, now=None):
    """Wicks that ran an old swing high / low and closed back: at least half of the candle, not small against the ATR,
    and no candle has closed beyond the tip since."""
    now = now or datetime.now(NY)
    d = df[df.index + timedelta(seconds=TF_SEC[tf]) <= now].tail(WICK_TF[tf] + 60)
    if len(d) < 20:
        return []
    o, h, l, c = ohlc(d)
    pc = np.r_[c[0], c[:-1]]
    a = pd.Series(np.maximum(h, pc) - np.minimum(l, pc)).rolling(14, min_periods=5).mean().values
    sh, sl = swings(d, 2)
    out = []
    for i in range(max(6, len(d) - WICK_TF[tf]), len(d)):
        for bull in (False, True):
            tip, body = (l[i], min(o[i], c[i])) if bull else (h[i], max(o[i], c[i]))
            size = abs(tip - body)
            if size < .5 * (h[i] - l[i]) or not size >= .4 * a[i]:
                continue
            ran = [l[j] for j in sl if j + 2 < i and tip < l[j] <= body and l[j + 1:i].min() >= l[j]] if bull else \
                  [h[j] for j in sh if j + 2 < i and body <= h[j] < tip and h[j + 1:i].max() <= h[j]]
            after = c[i + 1:]
            if not ran or ((after < tip).any() if bull else (after > tip).any()):
                continue
            out.append({"tf": tf, "bull": bull, "time": d.index[i], "tip": float(tip), "body": float(body), "lo": float(min(tip, body)),
                        "hi": float(max(tip, body)), "ran": float(min(ran) if bull else max(ran)),
                        "lv": [(f, float(tip + f * (body - tip))) for f in WICK_FIB]})
    return out


def wick_gap(x, p):
    return max(x["lo"] - p, p - x["hi"], 0)


def wick_list(frames, p):
    """The nearest important wick of each timeframe on each side, the biggest timeframe first."""
    out = []
    for tf in WICK_TF:
        ws = [x for x in important_wicks(frames[tf], tf) if (p >= x["tip"] if x["bull"] else p <= x["tip"])]
        for bull in (False, True):
            out += sorted([x for x in ws if x["bull"] == bull], key=lambda x: wick_gap(x, p))[:1]
    return out


def wick_reaction(x, m15):
    """Deepest level reached by the last 4 closed 15m candles, if the last one closed back on the body side of it."""
    d = m15.iloc[-5:-1]
    far, last = (float(d["low"].min()), float(d["close"].iloc[-1])) if x["bull"] else (float(d["high"].max()), float(d["close"].iloc[-1]))
    for f, v in x["lv"]:                                       # from the tip to the body
        if (far <= v < last) if x["bull"] else (far >= v > last):
            return f, v
    return None


def wick_card(wicks, sets, m15, p):
    t = ""
    for x in wicks:
        cl, side = ("up", "BUY") if x["bull"] else ("dn", "SELL")
        gap, lv = wick_gap(x, p), dict(x["lv"])
        near = min(x["lv"], key=lambda q: abs(q[1] - p))
        t += (f"<div style='margin-top:6px'><b class='{cl}'>{x['tf']} {'discount' if x['bull'] else 'premium'} wick</b> "
              f"{x['lo']:,.2f} – {x['hi']:,.2f} <span class='mu'>· {x['time'].strftime('%d %b')} · ran {x['ran']:,.2f}</span>"
              f"<div>CE 0.5: <b>{lv[.5]:,.2f}</b> · 0.25: {lv[.25]:,.2f} · 0.75: {lv[.75]:,.2f}</div>")
        t += f"<div class='mu'>{gap / PIP:,.0f} pips away</div>" if gap else f"<div class='gd'>Price is inside · nearest {near[0]:g} at {near[1]:,.2f}</div>"
        r = wick_reaction(x, m15)
        if r:
            t += f"<div class='{cl}'>Reaction: 15m closed back {'above' if x['bull'] else 'below'} {r[0]:g} ({r[1]:,.2f})</div>"
        for y in sets:
            if y["stage"] == 3 and y["state"] in ("ENTRY", "WAIT") and y["side"] == side and x["lo"] <= y["entry"] <= x["hi"]:
                t += f"<div class='{cl}'>✅ Confirms the {y['tf']} {side} setup · entry {y['entry']:,.2f} is in this wick</div>"
        t += "</div>"
    return ("<div class='card'><div class='h'>📏 Wick levels · confirmation only</div>"
            + (t or "<div class='mu'>No important 4H, Daily or Weekly wick is open now.</div>") + "</div>")


# ================================================================ 15m CONFIRMATION: any liquidity taken -> 15m MSS
C_BARS = 32                                                   # 8 hours: how old a sweep that waits, or a shift, may be


def conf_levels(frames, L):
    """Every high / low that holds liquidity: (rank, name, level, is it a low, time from which it is complete)."""
    m15, out = frames["15m"], []
    d0 = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY)
    pw = prev_week(frames["1W"], L)
    mon = d0 - timedelta(days=L["today"].weekday()) - timedelta(hours=6)
    for nm, v, low, t in ([("Previous week high", pw["high"], False, mon), ("Previous week low", pw["low"], True, mon)] if pw is not None else []) + \
            [("Previous day high", L["pdh"], False, d0 - timedelta(hours=6)), ("Previous day low", L["pdl"], True, d0 - timedelta(hours=6)),
             ("Week high before today", L["iw_hi"], False, d0 - timedelta(hours=6)), ("Week low before today", L["iw_lo"], True, d0 - timedelta(hours=6))]:
        if v is not None:
            out.append((0, nm, float(v), low, t))
    for day, pre in ((L["today"], ""), (L["prev"], "Previous ")):
        if day.weekday() > 4:
            continue
        b = datetime(day.year, day.month, day.day, tzinfo=NY)
        for nm, s_, e_ in (("Asia", -4, 0), ("London", 2, 5), ("New York", 7, 10), ("London Close", 10, 12)):
            t0, t1 = b + timedelta(hours=s_), b + timedelta(hours=e_)
            z = m15[(m15.index >= t0) & (m15.index < t1)]
            if len(z) and m15.index[-1] >= t1:
                out += [(1, f"{pre}{nm} high", float(z["high"].max()), False, t1), (1, f"{pre}{nm} low", float(z["low"].min()), True, t1)]
    for r, tf in ((2, "4h"), (3, "3h"), (4, "1h"), (5, "15m")):
        d = (_resample(frames["1h"], "3h") if tf == "3h" else frames[tf]).iloc[:-1].tail(120)
        step = timedelta(hours=int(tf[0])) if tf != "15m" else timedelta(minutes=15)
        for ix, k_, low in zip(swings(d, 2), ("high", "low"), (False, True)):
            for i in ix:
                v = float(d[k_].iloc[i])
                old = d[k_].iloc[i + 1:][d.index[i + 1:] < m15.index[0]]          # taken before the 15m history starts
                if not ((old < v).any() if low else (old > v).any()):
                    out.append((r, f"{tf.upper() if tf != '15m' else 'Internal 15m'} swing {k_}", v, low, d.index[i + 2] + step))
    return out


def conf_group(hits):
    """Levels at the same price are one pool with several names, the most important name first."""
    out = []
    for x in sorted(hits, key=lambda x: (x["rank"], -x["k"])):
        g = next((y for y in out if y["low"] == x["low"] and abs(y["lvl"] - x["lvl"]) <= 2 * PIP), None)
        if g is None:
            out.append({**x, "names": [x["name"]]})
        elif x["name"] not in g["names"]:
            g["names"].append(x["name"])
    return out


def conf_find(frames, L):
    """The best BUY and SELL confirmation on closed 15m candles, and every level taken today."""
    d = frames["15m"]
    if datetime.now(NY) < d.index[-1] + timedelta(minutes=15):
        d = d.iloc[:-1]                                       # the running candle does not count yet
    live = frames["15m"].iloc[-1]
    n, idx = len(d), d.index
    o, h, l, c = ohlc(d)
    sh, sl = swings(d, 2)
    hits = []
    for r, nm, v, low, t in conf_levels(frames, L):
        k0 = int(idx.searchsorted(pd.Timestamp(t)))
        if t < idx[0]:
            k0 = 0
        w = np.where(l[k0:] < v if low else h[k0:] > v)[0]
        if len(w):
            k = k0 + int(w[0])
            cl = c[k:k + 9]
            hits.append({"rank": r, "name": nm, "lvl": v, "low": low, "k": k, "time": idx[k],
                         "back": bool((cl > v).any() if low else (cl < v).any())})
    today = [x for x in hits if tday(x["time"]) == L["today"]]
    res = []
    for bull in (True, False):
        H, Lw, C, O = (h, l, c, o) if bull else (-l, -h, -c, -o)
        sg, top = (1, sh) if bull else (-1, sl)
        liv = float(live["low"]) if bull else -float(live["high"])
        mine, best = [x for x in hits if x["low"] == bull], None
        for i in range(n - 1, max(n - 1 - 2 * C_BARS, 12), -1):
            if Lw[i] > min(Lw[i:].min(), liv):                # the raid was run again: this extreme is finished
                continue
            leg = [x for x in mine if i - 8 <= x["k"] <= i and Lw[i] == Lw[x["k"]:i + 1].min()]
            if not leg:
                continue
            ok = [x for x in leg if (C[x["k"]:] > sg * x["lvl"]).any()]
            x = {"side": "BUY" if bull else "SELL", "bull": bull, "stage": 0, "pools": conf_group(ok or leg), "ext": sg * Lw[i], "time": idx[i], "i": i}
            ref = next((k for k in reversed(top) if k < i), None)
            x["stage"] = 1 if ok else 0
            if ref is not None:
                x["need"], x["from"] = sg * H[ref], idx[ref]
                b = next((k for k in range(i + 1, n) if C[k] > H[ref]), None)
                if b is not None:                             # only two conditions: any liquidity taken + 15m MSS
                    x.update(stage=2, b=b, shift=idx[b])
                    g = [(H[q - 2], Lw[q]) for q in range(min(b + 2, n) - 1, i + 1, -1)
                         if Lw[q] - H[q - 2] >= 3 * PIP and C[q:].min() > H[q - 2]]
                    x["fvg"] = tuple(sorted((sg * g[0][0], sg * g[0][1]))) if g else None
            if n - 1 - x.get("b", i) > C_BARS:
                continue
            if best is None or (x["stage"], -x["pools"][0]["rank"]) > (best["stage"], -best["pools"][0]["rank"]):
                best = x
        if best:
            res.append(best)
    res.sort(key=lambda x: (-x["stage"], -x.get("b", x["i"])))
    if len(res) == 2 and res[0]["stage"] == res[1]["stage"] == 2:
        res[1]["old"] = True                                  # a newer shift the other way came after it
    return {"res": res, "today": sorted(conf_group(today), key=lambda x: (x["rank"], -x["k"]))}


def conf_card(q, bm):
    tm = lambda t: t.strftime("%a %H:%M")
    t = ""
    for x in q["res"]:
        cl, lo = ("up", "low") if x["bull"] else ("dn", "high")
        head = "older, the other side shifted after it" if x.get("old") else \
            {2: "✅ CONFIRMED · " + ("you can think about the entry" if market_open(datetime.now(UTC)) else "market is closed, old signal"), 1: "⏳ WAIT for the 15m MSS", 0: "⏳ WAIT · price is still beyond the level"}[x["stage"]]
        t += f"<div style='margin-top:7px{';opacity:.55' if x.get('old') else ''}'><b class='{cl}' style='font-size:14px'>{x['side']}</b> <b class='gd'>{head}</b>"
        for y in x["pools"][:3]:
            t += f"<div>✅ Took the <b>{' + '.join(y['names'][:3])}</b> {y['lvl']:,.2f} <span class='mu'>· {tm(y['time'])}</span></div>"
        if x["stage"] == 2:
            t += f"<div>✅ 15m MSS {x['need']:,.2f} <span class='mu'>· candle {tm(x['shift'])}</span></div>"
            t += (f"<div>Entry area: 15m FVG <b>{x['fvg'][0]:,.2f} – {x['fvg'][1]:,.2f}</b></div>" if x["fvg"] else
                  "<div class='mu'>No open 15m FVG from this move, so no clean entry area</div>")
            s_ = 1 if x["bull"] else -1
            ht = [k for k in ("1D", "4h") if bm[k] * s_ < 0]
            t += f"<div class='dn'>⚠ {' and '.join(ht)} direction is against it</div>" if ht else ""
        elif x.get("need"):
            t += f"<div>▫️ 15m MSS needs a close {'above' if x['bull'] else 'below'} <b>{x['need']:,.2f}</b></div>"
        t += f"<div class='mu'>Finished if price goes {'below' if x['bull'] else 'above'} the sweep {lo} {x['ext']:,.2f}</div></div>"
    main = [x for x in q["today"] if x["rank"] < 5][:8]
    tk = "".join(f"<tr><td class='{'up' if x['low'] else 'dn'}'>{' + '.join(x['names'][:2])}</td><td style='text-align:right'>{x['lvl']:,.2f}</td>"
                 f"<td class='mu'>{x['time'].strftime('%H:%M')} · {'closed back' if x['back'] else 'no close back'}</td></tr>" for x in main)
    return ("<div class='card' style='border-color:#d4af37'><div class='h'>🔔 15m confirmation · sweep → MSS</div>"
            + (t or "<div class='mu'>No fresh sweep. Wait until a high or low is taken.</div>")
            + "<div class='h' style='margin-top:9px'>Highs and lows taken today</div>"
            + (f"<table class='t'>{tk}</table>" if tk else "<div class='mu'>None yet, only small 15m swings at most.</div>")
            + "<div class='mu'>Closed 15m candles, New York time. You take the decision.</div></div>")


def conf_alert(q):
    """One line for the top of the page, right after the shift. Returns (text, key) or None."""
    x = next((x for x in q["res"] if x["stage"] == 2 and not x.get("old")), None)
    if x is None:
        return None
    y = x["pools"][0]
    return (f"{'🟢' if x['bull'] else '🔴'} {x['side']} confirmation: liquidity taken ({' + '.join(y['names'][:2])} {y['lvl']:,.2f}) and 15m MSS done at "
            f"{x['need']:,.2f}, candle {x['shift'].strftime('%a %H:%M')} ET. You can think about the entry.", f"{x['side']} {x['shift']}")


# ================================================================ OPENING LEVELS: new week opening gap, opening prices
def week_gaps(h1, keep=4):
    """New week opening gap (NWOG): the last price before Friday 17:00 to the first price from Sunday 18:00 New York. Newest first."""
    out, day = [], h1.index[-1].date()
    sun = day - timedelta(days=(day.weekday() + 1) % 7)
    for k in range(keep + 1):
        s_ = sun - timedelta(days=7 * k)
        t = datetime(s_.year, s_.month, s_.day, 18, tzinfo=NY)
        fri = t - timedelta(days=2, hours=1)
        a, b = h1[(h1.index < fri) & (h1.index >= fri - timedelta(days=3))], h1[(h1.index >= t) & (h1.index < t + timedelta(hours=30))]
        if len(a) and len(b):
            c, o = float(a["close"].iloc[-1]), float(b["open"].iloc[0])
            lo, hi = min(c, o), max(c, o)
            out.append({"time": b.index[0], "close": c, "open": o, "lo": lo, "hi": hi,
                        "lv": [(f, lo + f * (hi - lo)) for f in (0, .25, .5, .75, 1)]})
    return out[:keep]


def open_prices(L, m15, gaps):
    """Midnight and 08:30 New York open of today, and the open of this week."""
    b, out = datetime(L["today"].year, L["today"].month, L["today"].day, tzinfo=NY), []
    for nm, h_ in (("Midnight open", 0), ("08:30 open", 8.5)):
        t = b + timedelta(hours=h_)
        z = m15[(m15.index >= t) & (m15.index < t + timedelta(minutes=15))]
        if len(z):
            out.append((nm, float(z["open"].iloc[0]), z.index[0]))
    if gaps and gaps[0]["time"] >= b - timedelta(days=8):
        out.append(("Sunday open", gaps[0]["open"], gaps[0]["time"]))
    return out


# ================================================================ CONCEPT BOARD: every concept of the list and what it says now
def arrow(b):
    return f"<span class='{'up' if b else 'dn'}'>{'▲' if b else '▼'}</span>"


def zone_text(lst, p, n=2):
    lst = sorted(lst, key=lambda x: 0 if x["lo"] <= p <= x["hi"] else min(abs(x["lo"] - p), abs(x["hi"] - p)))[:n]
    r = []
    for x in lst:
        here = " <b class='gd'>price here</b>" if x["lo"] <= p <= x["hi"] else ""
        r.append(f"{arrow(x['bull'])} {x['lo']:,.2f} – {x['hi']:,.2f}{here}")
    return "<br>".join(r) or "none open"


def board(L, frames, an, q, dol, bm, smts, smt_note, sb, now):
    p, a15, a1 = L["price"], an["15m"], an["1h"]
    lv = lambda lst: "<br>".join(f"{x['lvl']:,.2f} <span class='mu'>{x['name']} · {x['pips']:,.0f}p</span>" for x in lst[:2]) or "none found"
    eq = [(t, x) for t in ("1h", "15m") for x in an[t]["eq"]]
    eqt = lambda low: ", ".join(f"{x['lvl']:,.2f} ({t})" for t, x in sorted([e for e in eq if e[1]["low"] == low], key=lambda e: abs(e[1]["lvl"] - p))[:2]) or "none"
    sw = [x for x in a15["sw"]][-3:][::-1]
    swt = "<br>".join(f"{x['time'].strftime('%a %H:%M')} {x['name']} {x['lvl']:,.2f} · {'swept, closed back' if x['back'] else 'broken, continued'}" for x in sw) or "none recently"
    taps = [g["tap"] for g in a1["fvg"] if g["tap"] is not None]
    ext = [x["time"] for x in a1["sw"] if x["back"]]
    r1 = dealing_range(frames["1h"])
    if ext and (not taps or ext[-1] >= max(taps)):
        flow = "External was taken last → internal (1h FVG) is next"
    elif taps:
        flow = "Internal (1h FVG) was tapped last → external is next"
    else:
        flow = "no clear step yet"
    lr = "<br>".join(f"{arrow(k == 'up')} {v['n']} untaken {'highs' if k == 'up' else 'lows'} {v['near']:,.2f} → {v['far']:,.2f}" for k, v in a15["lrl"].items()) or "none on 15m"
    dolt = (f"{arrow(dol['way'] > 0)} <b class='gd'>{dol['lvl']:,.2f}</b> {dol['name']}<br><span class='mu'>from {dol['why']}{' · weak' if dol['weak'] else ''}</span>") if dol else "no clear draw"

    def st_t(t):
        ev = an[t]["ev"]
        if not ev:
            return f"{t}: —"
        e = ev[-1]
        return f"{t}: {arrow(e['bull'])} {e['kind']} {e['lvl']:,.2f} <span class='mu'>{e['time'].strftime('%a %H:%M')}</span>"

    def ms(t):
        d = an[t]["d"]
        sh, sl = swings(d, 2)
        if len(sh) < 2 or len(sl) < 2:
            return f"{t}: —"
        h, l = d["high"].values, d["low"].values
        return f"{t}: {'HH' if h[sh[-1]] > h[sh[-2]] else 'LH'} · {'HL' if l[sl[-1]] > l[sl[-2]] else 'LL'}"

    dsp = [e for e in a15["ev"] if e["disp"]][-1:]
    ote = a15["ote"]
    r4 = dealing_range(frames["4h"])
    blk = lambda k: zone_text([b for b in a15["blk"] if b["kind"] == k], p)
    P = po3(L, frames["15m"])
    ju = P["judas"]
    turtle = [x for x in a15["sw"] if x["back"]][-1:]
    mm = maker_model(a1["d"], a1["ev"])
    smt_t = "<br>".join(f"{arrow(m['bull'])} {'bullish' if m['bull'] else 'bearish'} against {m['with']} · "
                        f"{'gold made the new extreme, ' + m['with'] + ' did not' if m['gold_new'] else m['with'] + ' made the new extreme, gold did not'} "
                        f"<span class='mu'>{m['time'].strftime('%a %H:%M')}</span>" for m in smts) or "no divergence now"
    if smt_note:
        smt_t += f"<br><span class='mu'>{smt_note}</span>"
    cards = [
        ("💧 Liquidity & sweeps", [
            ("BSL · buy stops above", lv(q["up"])), ("SSL · sell stops below", lv(q["dn"])),
            ("EQH / EQL", f"highs {eqt(False)}<br>lows {eqt(True)}"), ("Sweep / stop hunt (15m)", swt),
            ("IRL / ERL (1h)", f"external {r1['lo']:,.2f} / {r1['hi']:,.2f}<br>{flow}"),
            ("DOL · draw on liquidity", dolt), ("LRL · low resistance", lr)]),
        ("📈 Structure & delivery", [
            ("Market structure", "<br>".join(ms(t) for t in ("4h", "1h", "15m"))),
            ("BOS / MSS", "<br>".join(st_t(t) for t in ("4h", "1h", "15m", "5m"))),
            ("Displacement (15m)", f"{arrow(dsp[0]['bull'])} {dsp[0]['time'].strftime('%a %H:%M')} through {dsp[0]['lvl']:,.2f}" if dsp else "none recently"),
            ("FVG (15m)", zone_text(a15["fvg"], p)),
            ("CE · 50% of the FVG", ", ".join(f"{g['ce']:,.2f}" for g in sorted(a15["fvg"], key=lambda g: abs(g["ce"] - p))[:2]) or "none open"),
            ("Liquidity void (1h)", zone_text(a1["void"], p))]),
        ("🧱 PD arrays & entry zones (15m)", [
            ("Order block", blk("Order Block")), ("Breaker block", blk("Breaker")), ("Mitigation block", blk("Mitigation Block")),
            ("Rejection block", zone_text(a15["rej"], p)),
            ("Premium / discount (4h)", f"price is in <b>{r4['zone']}</b> at {r4['pos']:.0f}% · 50% = {r4['eq']:,.2f}"),
            ("OTE 62–79%", f"{arrow(ote['bull'])} {min(ote['62'], ote['79']):,.2f} – {max(ote['62'], ote['79']):,.2f} · 70.5% {ote['705']:,.2f}" if ote else "no active leg")]),
        ("🕐 Time & sessions (New York)", [
            ("Power of 3 (AMD)", f"<b class='gd'>{P['phase']}</b><br>{P['txt']}"),
            ("Judas swing", f"{'up' if ju['up'] else 'down'} at {ju['time'].strftime('%H:%M')}, back by {ju['back'].strftime('%H:%M')}" + ("" if ju["early"] else " (outside London / New York open)") if ju else "not confirmed today"),
            ("Killzones", window_text(now, KZ)),
            ("Silver Bullet", window_text(now, SB) + (f"<br>{arrow(sb['bull'])} {sb['win']} {sb['time'].strftime('%H:%M')}: swept {sb['swept']}, FVG {sb['lo']:,.2f} – {sb['hi']:,.2f} ({sb['state']})" if sb else "")),
            ("Macros", window_text(now, MACRO))]),
        ("✅ Setups & confirmation", [
            ("Turtle soup (15m)", f"{arrow(turtle[0]['low'])} {turtle[0]['name']} {turtle[0]['lvl']:,.2f} · {turtle[0]['time'].strftime('%a %H:%M')}" if turtle else "none recently"),
            ("SMT divergence (15m)", smt_t),
            ("Unicorn (15m / 5m)", "<br>".join(f"{t}: {zone_text(an[t]['uni'], p, 1)}" for t in ("15m", "5m") if an[t]["uni"]) or "none open"),
            ("MMBM / MMSM (1h, rough)", f"{mm['name']}: {mm['txt']}" if mm else "no clear curve")])]
    return [f"<div class='card'><div class='h'>{h}</div><table class='t'>" + "".join(
        f"<tr><td style='width:36%;vertical-align:top' class='mu'>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</table></div>" for h, rows in cards]


# ================================================================ CHART
def draw_chart(df, tf, L, A, dol, way, show_n, opts, sets, wicks=(), conf=None, gaps=(), opens=(), rng4=None):
    fig = go.Figure(go.Candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                   increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                                   increasing_fillcolor="#22c55e", decreasing_fillcolor="#ef4444", name="XAU/USD"))
    n = min(len(df), show_n)
    ys = df.iloc[-n:]
    p, t_first, t_last = float(df["close"].iloc[-1]), ys.index[0], df.index[-1]
    step = timedelta(seconds=TF_SEC.get(tf, 3600 * int(tf[0]) if tf in ("2h", "3h") else 900))
    x_end = t_last + step * max(14, n // 7)
    sat = any(t.weekday() == 5 for t in ys.index)
    if tf not in ("1D", "1W") and not sat and x_end.weekday() in (5, 6) and t_last.weekday() < 5:
        x_end += timedelta(days=2)                             # do not end the page inside the hidden weekend
    clip = lambda t: min(max(t, t_first), t_last)
    lo_v, hi_v = float(ys["low"].min()), float(ys["high"].max())
    rng = max(hi_v - lo_v, 1e-6)
    y0, y1 = lo_v - .08 * rng, hi_v + .08 * rng

    def line(a, b, y, col, w=1, dash="solid"):
        fig.add_shape(type="line", x0=a, x1=b, y0=y, y1=y, line=dict(color=col, width=w, dash=dash))

    def box(x, col, border=None):
        fig.add_shape(type="rect", x0=clip(x["time"]), x1=x_end, y0=x["lo"], y1=x["hi"], fillcolor=col,
                      line=dict(color=border or col, width=1 if border else 0))

    def text(x, y, s, col, xa="left", ya="bottom", size=9, **k):
        fig.add_annotation(x=x, y=y, text=s, showarrow=False, xanchor=xa, yanchor=ya, font=dict(size=size, color=col), **k)

    close_ = lambda lst, m: sorted([x for x in lst if x["hi"] >= y0 and x["lo"] <= y1],
                                   key=lambda x: 0 if x["lo"] <= p <= x["hi"] else min(abs(x["lo"] - p), abs(x["hi"] - p)))[:m]
    if opts["time"] and tf in ("1m", "5m", "15m", "30m", "1h"):
        for d in sorted(set(ys.index.date))[-3:]:
            base = datetime(d.year, d.month, d.day, tzinfo=NY)
            for nm, a, b, col in [(x + " KZ" if x != "London Close" else x, a, b, "rgba(212,175,55,0.06)") for x, a, b in KZ] + \
                                 [("SB", a, b, "rgba(167,139,250,0.13)") for _, a, b in SB] + \
                                 ([("Macro", a, b, "rgba(56,189,248,0.12)") for _, a, b in MACRO] if tf in ("1m", "5m", "15m") else []):
                s_, e_ = base + timedelta(hours=a), base + timedelta(hours=b)
                if e_ < t_first or s_ > t_last or s_.weekday() == 5:
                    continue
                fig.add_shape(type="rect", x0=max(s_, t_first), x1=e_, y0=0, y1=1, yref="paper", fillcolor=col, line_width=0, layer="below")
                if nm:
                    yy, cc = {"SB": (0.03, "#a78bfa"), "Macro": (0.0, "#38bdf8")}.get(nm, (1.0, "#8b8f98"))
                    text(max(s_, t_first), yy, nm, cc, ya="bottom" if yy < 1 else "top", size=8, yref="paper")
    if opts["fvg"]:
        for g in close_(A["fvg"], 5):
            c = "34,197,94" if g["bull"] else "239,68,68"
            box(g, f"rgba({c},0.15)")
            line(clip(g["time"]), x_end, g["ce"], f"rgba({c},0.7)", 1, "dot")
            text(clip(g["time"]), g["hi"], "FVG · CE", f"rgb({c})", size=8)
    if opts["blk"]:
        cols = {"Order Block": ("56,189,248", "OB"), "Breaker": ("217,70,239", "Breaker"), "Mitigation Block": ("250,204,21", "Mitigation"),
                "Rejection Block": ("148,163,184", "Rejection")}
        for x in close_(A["blk"], 4) + close_(A["rej"], 1) + close_(A["uni"], 1):
            c, nm = cols.get(x["kind"], ("212,175,55", "🦄 Unicorn"))
            box(x, f"rgba({c},0.08)", f"rgba({c},0.7)")
            text(x_end, x["lo"], f"{'▲' if x['bull'] else '▼'} {nm}", f"rgb({c})", "right", size=8)
    if opts["ms"]:
        for e in A["ev"][-7:]:
            if e["time"] < t_first:
                continue
            c = "#22c55e" if e["bull"] else "#ef4444"
            line(clip(e["from"]), e["time"], e["lvl"], c, 1.5 if e["kind"] == "MSS" else 1, "solid" if e["kind"] == "MSS" else "dash")
            text(e["time"], e["lvl"], e["kind"], c, "right", "bottom" if e["bull"] else "top", 10 if e["kind"] == "MSS" else 8)
    if opts["liq"]:
        for x in [x for x in A["sw"] if x["back"] and x["time"] >= t_first][-5:]:
            fig.add_annotation(x=x["time"], y=x["lvl"], text="sweep", showarrow=True, arrowhead=2, arrowcolor="#d4af37", ax=0,
                               ay=26 if x["low"] else -26, font=dict(size=9, color="#d4af37"))
        for x in sorted(A["eq"], key=lambda x: abs(x["lvl"] - p))[:4]:
            if y0 <= x["lvl"] <= y1:
                c = "#22c55e" if x["low"] else "#ef4444"
                line(clip(x["time"]), x_end, x["lvl"], c, 1, "dot")
                text(clip(x["time2"]), x["lvl"], "EQL $$$" if x["low"] else "EQH $$$", c, ya="top" if x["low"] else "bottom")
        for v, nm, c in ((L["pdh"], "PDH · BSL", "#f97316"), (L["pdl"], "PDL · SSL", "#38bdf8")):
            if v is not None and y0 <= v <= y1:
                line(t_first, x_end, v, c)
                text(t_first, v, f"{nm} {v:,.2f}", c)
        for m in L.get("smt", []):
            if t_first <= m["time"] <= t_last and y0 <= m["lvl"] <= y1:
                fig.add_annotation(x=m["time"], y=m["lvl"], text=f"SMT {'▲' if m['bull'] else '▼'} {m['with']}", showarrow=True, arrowhead=2, arrowcolor="#e879f9",
                                   ax=0, ay=44 if m["bull"] else -44, font=dict(size=10, color="#e879f9"))
    o = A["ote"]
    if opts["ote"] and o:
        a, b = sorted((o["62"], o["79"]))
        if b >= y0 and a <= y1:
            box({"time": o["time"], "lo": a, "hi": b}, "rgba(212,175,55,0.10)", "rgba(212,175,55,0.6)")
            text(clip(o["time"]), b, "OTE 62-79%", "#d4af37")
    if opts.get("wick"):                                       # one wick above and one below at most, so the chart stays clean
        for bull in (False, True):
            ws = [x for x in wicks if x["bull"] == bull]
            for x in ws:                                       # just outside the page: make room for it
                if x["lo"] > y1 and x["hi"] - y1 < .4 * rng:
                    y1 = x["hi"] + .04 * rng
                elif x["hi"] < y0 and y0 - x["lo"] < .4 * rng:
                    y0 = x["lo"] - .04 * rng
            seen = [x for x in ws if x["hi"] >= y0 and x["lo"] <= y1]
            nm = "discount wick" if bull else "premium wick"
            if not seen:
                for x in sorted(ws, key=lambda x: wick_gap(x, p))[:1]:
                    text(t_first, .01 if bull else .95, f"{'▼' if bull else '▲'} {x['tf']} {nm} {x['lo']:,.2f} – {x['hi']:,.2f} · off the chart",
                         "#f87171", yref="paper")
                continue
            x = min(seen, key=lambda x: (wick_gap(x, p) > 0, list(WICK_TF).index(x["tf"])))
            gap_px = 600 * (x["hi"] - x["lo"]) / 8 / (y1 - y0)
            each = 1 if gap_px >= 11 else 2 if gap_px >= 5.5 else 4 if gap_px >= 2.8 else 8
            for i, (f, v) in enumerate(x["lv"]):
                if not y0 <= v <= y1:
                    continue
                c = "#ef4444" if i % 4 == 0 else "#3b82f6"
                line(clip(x["time"]), x_end, v, c, 1.6 if i % 4 == 0 else 1)
                if i % each == 0:
                    text(x_end, v, f"{f:g}{' CE' if i == 4 else ''} · {v:,.2f}" + (f" · {x['tf']} {nm}" if i in (0, 4) else ""), c, "right", "middle",
                         bgcolor="rgba(5,7,11,0.75)")
    edge = {True: 0, False: 0}

    def off(up, s, col):                                       # the level is outside the page: only name it at the edge
        edge[up] += 1
        text(t_first, .95 - .035 * edge[up] if up else .01 + .035 * edge[up], f"{'▲' if up else '▼'} {s} · off the chart", col, yref="paper")

    if opts.get("nwog") and gaps:
        big = [x for x in gaps if x["hi"] - x["lo"] >= 5 * PIP]   # this week's gap, and the nearest one of the 3 weeks before
        now_ = [x for x in big if x is gaps[0]]
        old_ = [x for x in big if x is not gaps[0] and not any(x["lo"] <= y["hi"] and x["hi"] >= y["lo"] for y in now_)]     # never two on top of each other
        for x in now_ + sorted(old_, key=lambda x: wick_gap(x, p))[:1]:
            nm = "NWOG" + ("" if x is gaps[0] else f" {x['time'].strftime('%d %b')}")
            if x["lo"] > y1 and x["hi"] - y1 < .3 * rng:
                y1 = x["hi"] + .04 * rng
            elif x["hi"] < y0 and y0 - x["lo"] < .3 * rng:
                y0 = x["lo"] - .04 * rng
            if x["lo"] > y1 or x["hi"] < y0:
                off(x["lo"] > y1, f"{nm} {x['lo']:,.2f} – {x['hi']:,.2f}", "#22d3ee")
                continue
            box(x, "rgba(34,211,238,0.10)")
            px = 600 * (x["hi"] - x["lo"]) / 4 / (y1 - y0)
            for f, v in x["lv"]:
                if y0 <= v <= y1:
                    line(clip(x["time"]), x_end, v, "#22d3ee", 1.6 if f == .5 else 1, "solid" if f in (0, .5, 1) else "dot")
                    if f == .5 or px >= 11 or (px >= 5.5 and f in (0, 1)):
                        text(clip(x["time"]), v, f"{nm} CE {v:,.2f}" if f == .5 else f"{f:g} · {v:,.2f}", "#22d3ee", ya="middle", bgcolor="rgba(5,7,11,0.75)")
    if opts.get("opens"):
        for nm, v, t in opens:
            if y0 <= v <= y1:
                line(clip(t), x_end, v, "#e5e7eb", 1.2, "dash")
                text(x_end, v, f"{nm} {v:,.2f}", "#e5e7eb", "right")
            else:
                off(v > y1, f"{nm} {v:,.2f}", "#cbd5e1")
    if opts.get("eq50") and rng4:
        for nm, v, c in (("4H range high", rng4["hi"], "#ef4444"), ("50% · premium above, discount below", rng4["eq"], "#fb923c"),
                         ("4H range low", rng4["lo"], "#22c55e")):
            if y0 <= v <= y1:
                line(t_first, x_end, v, c, 2 if v == rng4["eq"] else 1, "dashdot")
                text(t_first + (x_end - t_first) * .3, v, f"{nm} {v:,.2f}", c, size=10)
            else:
                off(v > y1, f"{nm} {v:,.2f}", c)
    if opts.get("conf") and conf and tf in ("1m", "5m", "15m", "30m", "1h"):
        for x in [x for x in conf["res"] if x["stage"] and not x.get("old")][:1]:       # the newest one only
            c, y = "#22c55e" if x["bull"] else "#ef4444", x["pools"][0]
            va = "top" if x["bull"] else "bottom"
            if x["time"] >= t_first:
                line(clip(y["time"] - step * 6), clip(x["time"] + step * 6), y["lvl"], "#d4af37", 2)
                text(clip(x["time"]), x["ext"], f"✓ took {y['names'][0]}", "#d4af37", "center", va, 10)
            if x["stage"] == 2 and x["shift"] >= t_first:
                line(clip(x["from"]), clip(x["shift"]), x["need"], c, 2)
                text(clip(x["shift"]), x["need"], f"<b>✓ 15m MSS · {x['side']} confirmed</b>", c, "right", "bottom" if x["bull"] else "top", 11)
    if opts["set"]:
        for x in [x for x in sets if x["state"] in ("ENTRY", "WAIT")][:1]:
            a = clip(x["shift"])
            tp = x["tps"][0][0]
            for u, v, c in ((x["entry"], tp, "rgba(34,197,94,0.14)"), (x["entry"], x["sl"], "rgba(239,68,68,0.14)")):
                fig.add_shape(type="rect", x0=a, x1=x_end, y0=min(u, v), y1=max(u, v), fillcolor=c, line_width=0)
            for nm, v, c in ((f"{x['side']} entry · {x['grade']}", x["entry"], "#e5e7eb"), ("Stop", x["sl"], "#ef4444"), ("TP1", tp, "#22c55e")):
                line(a, x_end, v, c, 2, "dash")
                text(a, v, f"{nm} {v:,.2f}", c, "right", "middle", 10)
            y0, y1 = min(y0, x["sl"], tp), max(y1, x["sl"], tp)

    # ---- DOL: the thick gold target line and the arrow from the running candle to it
    if opts["dol"] and dol:
        up, col = dol["way"] > 0, "#facc15"
        far = (dol["lvl"] - y1 if up else y0 - dol["lvl"]) > 0.9 * rng      # too far: do not flatten the candles
        if not far:
            y0, y1 = min(y0, dol["lvl"] - .10 * rng), max(y1, dol["lvl"] + .10 * rng)
            line(t_first, x_end, dol["lvl"], col, 3, "dash" if dol["weak"] else "solid")
        at = (y1 - .04 * rng if up else y0 + .04 * rng) if far else dol["lvl"]
        fig.add_annotation(x=x_end, y=at, text=f"<b>🎯 DOL {'▲' if up else '▼'} {dol['lvl']:,.2f}</b> · {dol['name']}" + (" · off the chart" if far else "")
                           + (" · weak" if dol["weak"] else ""), showarrow=False, xanchor="right", yanchor="top" if far and up else "bottom",
                           bgcolor="rgba(5,7,11,0.85)", bordercolor=col, borderwidth=1, borderpad=3, font=dict(size=12, color=col))
        fig.add_annotation(x=t_last + step * max(5, n // 18), y=at, ax=t_last, ay=p, xref="x", yref="y", axref="x", ayref="y", text="",
                           showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=2.5, arrowcolor=col)
        w = {1: "▲ now moving up", -1: "▼ now moving down", 0: "• now sideways"}[way]
        text(t_last + step, p, w, "#22c55e" if way > 0 else "#ef4444" if way < 0 else "#cbd5e1", ya="top" if up else "bottom", size=11)
    fig.update_layout(height=640, template="plotly_dark", paper_bgcolor="#05070b", plot_bgcolor="#05070b", margin=dict(l=4, r=60, t=8, b=8),
                      showlegend=False, dragmode="pan", uirevision=tf, xaxis_rangeslider_visible=False)
    fig.update_xaxes(range=[t_first, x_end], gridcolor="#0f141d")
    fig.update_yaxes(side="right", gridcolor="#0f141d", range=[y0, y1], tickformat=",.2f")
    if tf not in ("1D", "1W") and not sat:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "sun"])])
    return fig


# ================================================================ SIDE PANELS: main US news, weekly profile, weekly win / loss
CAL_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"


@cache(1800)
def _calendar():
    r = requests.get(CAL_URL, headers=UA, timeout=10)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(NY)
    return df[df["country"] == "USD"].sort_values("date")


def _keep():
    return {"cal": None, "bad": 0.0, "lock": threading.Lock(), "weeks": {}, "run": False, "pct": 0, "src": "", "err": "", "tried": 0.0}


side_store = _keep if st is None else st.cache_resource(show_spinner=False)(_keep)
if st is None:
    _KEEP = _keep()
    side_store = lambda: _KEEP                            # noqa: E731


def calendar():
    """Forex Factory calendar of the week (free). When the site does not answer, the last good copy stays."""
    box = side_store()
    if time.time() - box["bad"] > 300:                    # after a failure wait 5 minutes, the site blocks frequent calls
        try:
            box["cal"] = _calendar()
        except Exception as e:
            box["bad"], LAST_ERR["calendar"] = time.time(), str(e)[:150]
    return box["cal"]


def news_card(cal, now):
    head = "<div class='card'><div class='h'>📰 Main US news · New York time</div>"
    if cal is None:
        return head + "<div class='mu'>Calendar not reachable right now. Check the news yourself before a trade.</div></div>"

    def table(d):
        t = ""
        for _, r in d.iterrows():
            vals = [f"{k} {html.escape(str(r[c]))}" for k, c in (("F", "forecast"), ("P", "previous")) if c in r and pd.notna(r[c]) and str(r[c]).strip()]
            t += (f"<tr style='opacity:{.45 if r['date'] < now else 1}'><td style='white-space:nowrap'>{r['date'].strftime('%a %H:%M')}</td>"
                  f"<td>{html.escape(str(r['title']))}</td><td class='mu' style='text-align:right'>{' · '.join(vals)}</td></tr>")
        return f"<table class='t'>{t}</table>"
    hi, md = cal[cal["impact"] == "High"], cal[cal["impact"] == "Medium"]
    nxt = hi[hi["date"] >= now]
    t = ""
    near = hi[(hi["date"] >= now - timedelta(minutes=15)) & (hi["date"] <= now + timedelta(minutes=30))]
    if len(near):
        t += f"<div class='dn'><b>⚠ {html.escape(str(near.iloc[0]['title']))} at {near.iloc[0]['date'].strftime('%H:%M')} · high impact, be careful</b></div>"
    elif len(nxt):
        t += f"<div>Next: <b class='gd'>{html.escape(str(nxt.iloc[0]['title']))}</b> · {nxt.iloc[0]['date'].strftime('%a %H:%M')}</div>"
    t += table(hi) if len(hi) else "<div class='mu'>No high impact US news in this week's calendar.</div>"
    if len(md):
        t += f"<details><summary class='mu'>Medium impact ({len(md)})</summary>{table(md)}</details>"
    return head + t + "<div class='mu'>F = forecast · P = previous · Forex Factory</div></div>"


def weekly_profile(L, m15, bm, now):
    """Which weekly profile of the ICT notes fits this week so far. Direction: Weekly structure, Daily when Weekly is neutral."""
    today = L["today"]
    mon = today - timedelta(days=today.weekday())
    dd = np.array([tday(t) for t in m15.index])
    w = m15[(dd >= mon) & (dd <= today)]
    g = w.groupby(dd[(dd >= mon) & (dd <= today)]).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    rows = [(d.weekday(), r) for d, r in g.iterrows() if d.weekday() < 5]
    if not rows:
        return None
    wd = rows[-1][0]
    fri = mon + timedelta(days=4)
    over = now >= datetime(fri.year, fri.month, fri.day, 17, tzinfo=NY)       # also when a holiday closed the market earlier
    hi_d, lo_d = max(rows, key=lambda x: x[1]["high"])[0], min(rows, key=lambda x: x[1]["low"])[0]
    way = int(np.sign(bm["1W"])) or int(np.sign(bm["1D"]))
    out = {"rows": rows, "wd": wd, "over": over, "hi": hi_d, "lo": lo_d, "way": way, "mon": mon, "open": float(rows[0][1]["open"]),
           "split": bm["1W"] * bm["1D"] < 0, "name": "", "state": "", "next": ""}
    if not way:
        out["name"], out["state"] = "No profile", "Weekly and Daily are both neutral"
        return out
    up = way > 0
    ext, side, opp = ("low", "buy", "discount") if up else ("high", "sell", "premium")
    key = lo_d if up else hi_d                            # the day that made the extreme the week should start from
    early = [r for d, r in rows if d <= 2]
    top, bot = max((r["high"] for r in early), default=0), min((r["low"] for r in early), default=0)
    late = [r for d, r in rows if d >= 3]
    flat = bool(L.get("adr")) and wd >= 3 and len(early) == 3 and top - bot < 1.5 * L["adr"]
    ran = bool(late) and (min(r["low"] for r in late) < bot if up else max(r["high"] for r in late) > top)
    away = bool(late) and (max(r["high"] for r in late) > top if up else min(r["low"] for r in late) < bot)
    if flat and ran:
        out["name"] = "Consolidation Thursday Reversal"
        out["state"] = f"Mon-Wed range, then its {ext} was run on {DAYS[key]}"
    elif flat and away:
        out["name"] = "Consolidation Midweek " + ("Rally" if up else "Decline")
        out["state"] = f"Mon-Wed range, then price left it {'above' if up else 'below'}"
    elif flat:
        out["name"] = "Consolidation Mon-Wed"
        out["state"] = f"watch for a run of the {ext} {bot if up else top:,.2f} around 14:00 on news, then a reversal"
    elif wd <= 1:
        out["name"] = f"Tuesday or Wednesday {ext} of week"
        out["state"] = "expected, not formed yet"
    elif key == 1 or (key == 2 and (wd > 2 or over)):
        out["name"] = f"{DAYS[key]} {ext} of week"
        out["state"] = "held until the close" if over else "in play while that " + ext + " holds"
    elif key == 2:
        out["name"] = f"Wednesday {ext} of week"
        out["state"] = "may be forming today"
    else:
        out["name"] = "No profile fits"
        out["state"] = f"the {ext} of the week was made on {DAYS[key]}"
    plan = {0: f"Do not chase. Price often hovers before it reaches a {opp} array.",
            1: f"London or New York can drive into the {opp} array and make the {ext} of the week.",
            2: f"If Tuesday did not make the {ext}, London or New York can make it today in the {opp} array.",
            3: f"{'Rally' if up else 'Decline'} continues, or after a Mon-Wed range a run of the {ext} near 14:00 and a reversal.",
            4: "Last part of the move, take profits. No new week-long ideas."}
    out["next"] = ("Monday: " + plan[0]) if over else f"{DAYS[wd]}: {plan[wd]} Side of the week: {side}."
    return out


def profile_card(x):
    head = "<div class='card'><div class='h'>📅 Weekly profile</div>"
    if x is None:
        return head + "<div class='mu'>Waiting for this week's candles.</div></div>"
    cl, nm = ("up", "▲ Bullish") if x["way"] > 0 else ("dn", "▼ Bearish") if x["way"] < 0 else ("mu", "• Neutral")
    t = "".join(f"<tr><td>{DAYS[d][:3]}</td><td class='{'up' if r['close'] >= r['open'] else 'dn'}'>{'▲' if r['close'] >= r['open'] else '▼'}</td>"
                f"<td style='text-align:right'>{'<b class=gd>' if d == x['hi'] else ''}{r['high']:,.2f}{'</b>' if d == x['hi'] else ''}</td>"
                f"<td style='text-align:right'>{'<b class=gd>' if d == x['lo'] else ''}{r['low']:,.2f}{'</b>' if d == x['lo'] else ''}</td></tr>" for d, r in x["rows"])
    return (head + f"<div class='mu'>Week of {x['mon'].strftime('%d %b')}{' · finished' if x['over'] else ''} · <b class='{cl}'>{nm}</b></div>"
            f"<div><b class='gd'>{x['name']}</b> · {x['state']}</div>"
            + ("<div class='dn'>⚠ Weekly and Daily do not agree, weaker</div>" if x["split"] else "")
            + f"<table class='t'><tr class='mu'><td></td><td></td><td style='text-align:right'>High</td><td style='text-align:right'>Low</td></tr>{t}</table>"
            f"<div>Sunday open {x['open']:,.2f}</div>" + (f"<div class='mu'>{x['next']}</div>" if x["next"] else "") + "</div>")


# ---- weekly win / loss: replays the Setups box candle by candle on finished weeks only, so the numbers move once a week
BT_WEEKS = 4
TF["5m_bt"] = ("5", "MINUTE", "5m", 50)
TF["1h_bt"] = ("1", "HOUR", "1h", 95)
TF["4h_bt"] = ("4", "HOUR", "1h", 180)


def bt_weeks(now, n=BT_WEEKS):
    """Start (Sunday 18:00) and end (Friday 17:00) of the last finished weeks, newest first."""
    d = now.date() - timedelta(days=(now.weekday() + 1) % 7)
    out = []
    while len(out) < n:
        a = datetime(d.year, d.month, d.day, 18, tzinfo=NY)
        f = d + timedelta(days=5)
        b = datetime(f.year, f.month, f.day, 17, tzinfo=NY)
        if now >= b + timedelta(hours=1):                 # the last candles are published by then
            out.append((a, b))
        d -= timedelta(days=7)
    return out


def bt_history():
    """All timeframes from one source, so prices of two feeds never meet in one trade."""
    if dk is not None:
        try:
            m5 = _dukascopy("5m_bt")
            if len(m5) > 5000:
                return {"5m": m5, "15m": _resample(m5, "15min"), "1h": _dukascopy("1h_bt"), "4h": _dukascopy("4h_bt"),
                        "1D": _dukascopy("1D"), "1W": _weeks(_dukascopy("1D_long"))}, "Dukascopy spot"
        except Exception as e:
            LAST_ERR["backtest"] = str(e)[:150]
    m5, h1, d1 = _yahoo("5m_bt"), _yahoo("1h_bt"), _yahoo("1D_long")
    return {"5m": m5, "15m": _resample(m5, "15min"), "1h": h1, "4h": _resample(_yahoo("4h_bt"), "4h"), "1D": d1, "1W": _weeks(d1)}, "Gold futures (not spot)"


def bt_frame(df, m5v, T, p, tf, keep=660):
    """The chart as it looked at time T: finished candles plus the one still forming, built from 5m candles before T."""
    k = df.index.searchsorted(T, side="right") - 1
    if k < 0:
        return df.iloc[:0]
    s = df.index[k]
    if T >= s + TF_LEN[tf]:
        k, s = k + 1, s + TF_LEN[tf]
    a = m5v.iloc[m5v.index.searchsorted(s):]
    s = a.index[0] if len(a) else T
    row = [a["open"].iloc[0], max(a["high"].max(), p), min(a["low"].min(), p), p] if len(a) else [p] * 4
    return pd.concat([df.iloc[max(0, k - keep):k], pd.DataFrame([row], columns=["open", "high", "low", "close"], index=[s])])


def bt_signals(memo, T, fr):
    """What the Setups box showed at time T, with nothing that came later: (timeframe, side, id, entry, stop, TP1)."""
    m5 = fr["5m"]
    e = m5.index.searchsorted(T)
    v = m5.iloc[max(0, e - 2300):e]
    p = float(v["close"].iloc[-1])
    m5v = pd.concat([v, pd.DataFrame([[p] * 4], columns=v.columns, index=[T])])
    m15 = bt_frame(fr["15m"], v, T, p, "15m", 800)
    m15 = m15[m15.index >= T - timedelta(days=8)]
    h1 = bt_frame(fr["1h"], v, T, p, "1h")
    L = day_levels(m15, h1.iloc[-240:])
    if memo.get("q") != T.floor("15min"):                 # the higher timeframes are read again every 15 minutes
        f = {"15m": m15, "1h": h1, **{t: bt_frame(fr[t], v, T, p, t) for t in ("4h", "1D", "1W")}}
        arr = {t: pd_arrays(f[t], t) + liquidity_pools(f[t], t) for t in ("1D", "4h", "1h", "15m")}
        bm = {t: bias(f[t])[0] for t in ("1D", "4h", "1h")}
        q = liquidity_targets(L, arr, f["1W"], m15, h1, bm, T.to_pydatetime())
        a15 = {"ev": structure(m15.iloc[:-1].tail(300)) if not q["way"] and not bm["1h"] else []}
        memo.update(q=T.floor("15min"), arr=arr, dol=find_dol(q, bm, a15))
    arr, dol, out = memo["arr"], memo["dol"], []
    for tf, d in (("15m", m15), ("5m", m5v.iloc[-300:])):
        for bull in (True, False):                        # same targets as in make_setups
            want = "bear" if bull else "bull"
            tg = [(nm, x) for nm, x, b, _ in b_levels(L) if b != bull]
            if L.get("adr"):
                tg.append(("ADR", L["adr_hi"] if bull else L["adr_lo"]))
            tg += [(x["kind"], x["lo"] if bull else x["hi"]) for t in ("15m", "1h", "4h", "1D") for x in arr[t] if x["side"] == want]
            if dol and (dol["way"] > 0) == bull:
                tg.append(("DOL", dol["lvl"]))
            x = b_find(d, tf, bull, L, tg)
            if x and x["stage"] == 3 and x["state"] in ("WAIT", "ENTRY"):
                out.append((tf, x["side"], f"{x['time']}", x["entry"], x["sl"], x["tp"]))
    return p, out


def bt_step(S, T, bar, p, sigs):
    """One finished 5m candle: move the open trades first, then read the new setups. Stop and target in one candle = loss."""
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
                S["used"].add(key + (t["key"],))
            elif (top - t["tp"]) * s >= 0:                # went to the target without giving the entry
                S["used"].add(key + (t["key"],))
                del S["act"][key]
                continue
            elif key not in now or now[key][0] != t["key"]:
                del S["act"][key]                         # the setup left the box before the entry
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
        t = {"tf": g, "side": side, "key": k, "sl": sl, "tp": tp, "entry": e, "st": "WAIT", "t_in": T}
        if (p - e) * s <= 0.25 * risk:                    # price is at the entry: take the worse of the two prices
            t.update(st="OPEN", entry=max(e, p) if s > 0 else min(e, p))
            S["used"].add(key + (k,))
        S["act"][key] = t


def bt_week(a, b, fr, tick=None, rest=0.0):
    """All trades of one week. What is still open at the Friday close is closed there and shown apart from wins and losses."""
    m5 = fr["5m"]
    bars = m5[(m5.index >= a) & (m5.index < b)]
    S, memo, bad = {"act": {}, "used": set(), "done": []}, {}, 0
    for n, t in enumerate(bars.index):
        c0 = time.monotonic()
        T = t + timedelta(minutes=5)
        try:
            p, sigs = bt_signals(memo, T, fr)
        except Exception as e:
            bad += 1
            LAST_ERR["backtest"] = str(e)[:150]
            p, sigs = float(bars["close"].iloc[n]), []
        bt_step(S, T, bars.iloc[n], p, sigs)
        if tick:
            tick((n + 1) / len(bars))
        if rest:
            time.sleep(rest * (time.monotonic() - c0))    # leave the processor free for the live page
    if len(bars) and bad > 0.05 * len(bars):
        raise RuntimeError("too many candles could not be read")
    for t in S["act"].values():
        if t["st"] == "OPEN":
            s = 1 if t["side"] == "BUY" else -1
            S["done"].append({**t, "st": "FRI", "t_out": b, "r": (float(bars["close"].iloc[-1]) - t["entry"]) * s / abs(t["entry"] - t["sl"])})
    return S["done"], len(bars)


def bt_run(box, weeks):
    try:
        fr, src = bt_history()
        if box["src"] != src:
            box["weeks"], box["src"] = {}, src
        todo = [w for w in weeks if w[0] not in box["weeks"]]
        for i, (a, b) in enumerate(todo):
            if fr["5m"].index[0] > a - timedelta(days=8):
                box["weeks"][a] = None                    # not enough history before that week
                continue
            if fr["5m"].index[-1] < b - timedelta(hours=2) and datetime.now(NY) < b + timedelta(hours=12):
                continue                                  # the end of the week is not published yet
            tr, n = bt_week(a, b, fr, lambda x: box.update(pct=int(100 * (i + x) / len(todo))), rest=1.0)
            box["weeks"][a] = tr if n > 200 else None
        box["err"] = ""
    except Exception as e:
        box["err"] = str(e)[:80]
    finally:
        box["run"] = False


def bt_start(now):
    """Starts the replay in the background when a finished week is not counted yet. The page never waits for it."""
    box, weeks = side_store(), bt_weeks(now)
    with box["lock"]:
        if not box["run"] and any(a not in box["weeks"] for a, _ in weeks) and time.time() - box["tried"] > 600:
            box.update(run=True, pct=0, tried=time.time())
            threading.Thread(target=bt_run, args=(box, weeks), daemon=True).start()
    return box, weeks


def bt_card(box, weeks):
    r_ = "style='text-align:right'"

    def line(nm, d, bold=False):
        w, l_ = sum(x["st"] == "WIN" for x in d), sum(x["st"] == "LOSS" for x in d)
        r = sum(x["r"] for x in d)
        return (f"<tr{' style=font-weight:800' if bold else ''}><td>{nm}</td><td class='up' {r_}>{w}</td><td class='dn' {r_}>{l_}</td>"
                f"<td class='mu' {r_}>{len(d) - w - l_}</td><td {r_}>{f'{100 * w / (w + l_):.0f}%' if w + l_ else '—'}</td>"
                f"<td class='{'up' if r > 0 else 'dn' if r < 0 else 'mu'}' {r_}>{f'{r:+.1f}R' if d else '—'}</td></tr>")
    t, every, seen = "", [], dict(box["weeks"])
    for a, b in weeks:
        nm = f"{(a + timedelta(days=1)).strftime('%d %b')} – {b.strftime('%d %b')}"
        if seen.get(a) is not None:
            t += line(nm, seen[a])
            every += seen[a]
        else:
            t += f"<tr class='mu'><td>{nm}</td><td colspan='5' {r_}>{'no data' if a in seen else 'counting…' if box['run'] else 'waiting'}</td></tr>"
    if every:
        t += line("All weeks", every, True) + "".join(line(f"· {tf} setups", [x for x in every if x["tf"] == tf]) for tf in ("15m", "5m"))
    return ("<div class='card'><div class='h'>🏆 Weekly win / loss · Setups box</div>"
            + (f"<div class='gd'>Counting past weeks… {box['pct']}%</div>" if box["run"] else "")
            + (f"<div class='mu'>Not available right now ({html.escape(box['err'])}), trying again</div>" if box["err"] and not box["run"] else "")
            + f"<table class='t'><tr class='mu'><td></td><td {r_}>Win</td><td {r_}>Loss</td><td {r_}>Fri</td><td {r_}>Win %</td><td {r_}>Net</td></tr>{t}</table>"
            f"<div class='mu'>Finished weeks only, a new one is added after Friday's close. Win = TP1 before the stop · Fri = closed at Friday's price · "
            f"1R = the amount risked. Rebuilt from past candles, spread not included, not a promise.{' ' + box['src'] if box['src'] else ''}</div></div>")


def side_panel(st_, name, make):
    """One panel that fails never touches the rest of the page."""
    try:
        card = make()
    except Exception as e:
        card = f"<div class='card'><div class='h'>{name}</div><div class='mu'>Not available right now ({html.escape(str(e)[:60])})</div></div>"
    st_.markdown(card, unsafe_allow_html=True)


# ================================================================ PAGE
def main():
    st.set_page_config(page_title="GOLD LIQUIDITY MAP", page_icon="🎯", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    import streamlit.components.v1 as components
    h1c, h2c = st.columns([5, 4])
    h1c.markdown("<div style='font-size:20px;font-weight:800;color:#d4af37;padding-top:6px'>GOLD LIQUIDITY MAP "
                 "<span class='mu' style='font-size:12px'>XAU/USD · draw on liquidity</span></div>", unsafe_allow_html=True)
    with h2c:
        components.html(CLOCKS, height=58)
    c1, c2 = st.columns([8, 3])
    tfs = ["1m", "5m", "15m", "30m", "1h", "2h", "3h", "4h", "1D", "1W"]
    if hasattr(c1, "segmented_control"):
        tf = c1.segmented_control("Timeframe", tfs, default="15m", key="tf", label_visibility="collapsed") or "15m"
    else:
        tf = c1.radio("Timeframe", tfs, index=2, horizontal=True, key="tf", label_visibility="collapsed")
    show_n = c2.slider("Candles", 60, 280, 140, 20, label_visibility="collapsed")
    names = [("dol", "🎯 DOL", True), ("liq", "Liquidity", True), ("ms", "BOS / MSS", True), ("fvg", "FVG + CE", True),
             ("blk", "Blocks", False), ("ote", "OTE", False), ("time", "Sessions + Macros", True), ("set", "Setup", True),
             ("wick", "Wick levels", False), ("conf", "15m Confirm", False),
             ("nwog", "Week opening gap", False), ("opens", "Opening prices", False), ("eq50", "Premium / 50%", False)]
    opts = {k: c.checkbox(nm, on, key="o_" + k) for row in (names[:8], names[8:])
            for c, (k, nm, on) in zip(st.columns(8), row)}

    @st.fragment(run_every=REFRESH_SEC)
    def live():
        try:
            frames = {t: gold(t)[0] for t in ("1W", "1D", "4h", "1h", "15m", "5m")}
            src = feed().get("XAU", "15m")[1]
        except Exception as e:
            st.error(f"Price data not available right now ({e}). Retrying…")
            return
        now = datetime.now(NY)
        L = day_levels(frames["15m"], frames["1h"])
        bm = {t: bias(frames[t])[0] for t in ("1W", "1D", "4h", "1h", "15m", "5m")}
        an = {t: analyse(frames[t], L) for t in ("4h", "1h", "15m", "5m")}
        if tf not in an:
            an[tf] = analyse(gold(tf)[0], L)
        arr = {t: pd_arrays(frames[t], t) + liquidity_pools(frames[t], t) for t in ("1D", "4h", "1h", "15m")}
        q = liquidity_targets(L, arr, frames["1W"], frames["15m"], frames["1h"], bm, now)
        dol = find_dol(q, bm, an["15m"])
        smts, miss = [], []
        for inst, nm, inv in (("XAG", "silver", False), ("DXY", "dollar (DXY)", True)):
            try:
                smts += [{**m, "with": nm} for m in smt(an["15m"]["d"], other(inst, "15m")[0].iloc[:-1], inv)]
            except Exception:
                miss.append(nm)
        L["smt"] = smts
        smt_note = f"{' and '.join(miss)} data not available right now" if miss else ""
        sets = make_setups(L, frames, an, arr, bm, dol, smts)
        wicks, w_err = [], ""
        if opts["wick"]:
            try:
                wicks = wick_list(frames, L["price"])
            except Exception as e:
                w_err = str(e)[:60]
        conf, c_err = None, ""
        try:                                                  # box and alert always; the button is only for the marks on the chart
            conf = conf_find(frames, L)
        except Exception as e:
            c_err = str(e)[:60]
        gaps, opens, rng4 = [], [], None
        try:
            gaps = week_gaps(frames["1h"])
            opens = open_prices(L, frames["15m"], gaps)
            rng4 = dealing_range(frames["4h"])
        except Exception as e:
            LAST_ERR["opens"] = str(e)[:150]
        way = heading(frames["5m"])
        pills = "".join(f"<span class='pill {'up' if v > 0 else 'dn' if v < 0 else ''}'>{t} {'▲ Bull' if v > 0 else '▼ Bear' if v < 0 else '• Neutral'}</span>"
                        for t, v in bm.items())

        @st.fragment(run_every=CHART_SEC)
        def banner():
            try:
                m5 = gold("5m")[0]
                px, w = float(m5["close"].iloc[-1]), heading(m5)
            except Exception:
                px, w = L["price"], way
            if dol:
                pc = "" if dol["pct"] is None else f" · reach today {dol['pct']:.0f}%"
                t = (f"🎯 DOL {'▲' if dol['way'] > 0 else '▼'} {dol['lvl']:,.2f}</span> <b>{dol['name']}</b> · {abs(dol['lvl'] - px) / PIP:,.0f} pips{pc}"
                     f"<br><span class='mu'>{'Weak draw, Daily and 4H do not agree · ' if dol['weak'] else ''}from {dol['why']}"
                     + (f" · after it: {dol['next']['lvl']:,.2f}" if dol["next"] else "")
                     + (f" · other side: {dol['opp']['lvl']:,.2f}" if dol["opp"] else "") + "</span>")
            else:
                t = "🎯 DOL: no clear draw now</span>"
            cl = "up" if w > 0 else "dn" if w < 0 else "mu"
            st.markdown(f"<div class='card' style='border-color:#d4af37;display:flex;justify-content:space-between;gap:12px;align-items:center;flex-wrap:wrap'>"
                        f"<div style='font-size:22px;font-weight:800'>{px:,.2f}</div>"
                        f"<div><span class='gd' style='font-size:16px;font-weight:800'>{t}</div>"
                        f"<div>Candles now: <b class='{cl}'>{heading_text(w, dol)}</b><br><span class='mu'>NY {datetime.now(NY).strftime('%a %H:%M')} · {session_now()}</span></div>"
                        f"<div>{pills}</div></div>", unsafe_allow_html=True)

        banner()
        al = conf_alert(conf) if conf else None
        if al and not market_open(datetime.now(UTC)):
            al = (al[0].replace("You can think about the entry.", "Market is closed now, this is an old signal."), al[1])
        if al:
            st.markdown(f"<div class='card' style='border:2px solid #d4af37;font-size:15px;font-weight:700'>{al[0]}</div>", unsafe_allow_html=True)
            if st.session_state.get("conf_seen") != al[1]:    # pops up once for each new shift
                st.session_state["conf_seen"] = al[1]
                st.toast(al[0])
        left, right = st.columns([7, 3])
        with left:
            @st.fragment(run_every=CHART_SEC)
            def live_chart():
                try:
                    df, c_src = gold(tf)
                    on, txt = feed().status()
                    st.markdown(f"<div class='mu'><b class='{'up' if on else 'gd'}'>● {txt}</b> · {tf} · {c_src} · last candle "
                                f"{df.index[-1].strftime('%a %H:%M')} ET"
                                + ("" if c_src.startswith("Dukascopy") else " · <b class='dn'>⚠ NOT spot XAU/USD right now, do not trade from these candles</b>")
                                + "</div>", unsafe_allow_html=True)
                    st.plotly_chart(draw_chart(df, tf, L, an[tf], dol, heading(gold("5m")[0]), show_n, opts, sets, wicks, conf, gaps, opens, rng4), use_container_width=True,
                                    config={"scrollZoom": True, "displaylogo": False}, key="chart")
                except Exception as e:
                    st.markdown(f"<div class='card'>Chart not available right now ({str(e)[:80]})</div>", unsafe_allow_html=True)

            live_chart()
        with right:
            try:
                c_card = conf_card(conf, bm) if conf else ""
            except Exception as e:
                c_card, c_err = "", str(e)[:60]
            st.markdown(c_card or f"<div class='card'><div class='h'>🔔 15m confirmation</div><div class='mu'>Not available right now ({c_err})</div></div>",
                        unsafe_allow_html=True)
            full = [x for x in sets if x["stage"] == 3]
            part = [x for x in sets if x["stage"] < 3]
            st.markdown("<div class='card'><div class='h'>🎯 Setups · sweep → MSS → FVG → pullback</div>"
                        + ("".join(setup_card(x) for x in full) or "<div class='mu'>No complete setup right now.</div>") + "</div>", unsafe_allow_html=True)
            st.markdown("<div class='card'><div class='h'>⏳ Forming</div>"
                        + ("".join(setup_card(x) for x in part) or "<div class='mu'>Waiting for a sweep.</div>") + "</div>", unsafe_allow_html=True)
            if opts["wick"]:
                try:
                    w_card = wick_card(wicks, sets, frames["15m"], L["price"]) if not w_err else ""
                except Exception as e:
                    w_card, w_err = "", str(e)[:60]
                st.markdown(w_card or f"<div class='card'><div class='h'>📏 Wick levels</div><div class='mu'>Not available right now ({w_err})</div></div>",
                            unsafe_allow_html=True)
            side_panel(st, "📰 Main US news", lambda: news_card(calendar(), now))
            side_panel(st, "📅 Weekly profile", lambda: profile_card(weekly_profile(L, frames["15m"], bm, now)))
            side_panel(st, "🏆 Weekly win / loss", lambda: bt_card(*bt_start(now)))
        sb = silver_bullet(frames["5m"], an["5m"]["sw"], now)
        cards = board(L, frames, an, q, dol, bm, smts, smt_note, sb, now)
        for row in (cards[:3], cards[3:]):
            for col, c in zip(st.columns(len(row)), row):
                col.markdown(c, unsafe_allow_html=True)
        st.markdown(f"<div class='mu' style='text-align:center'>Marks use closed candles · gold pip = $0.10 · tier = how many of 12 confirmations agree, "
                    f"not a win rate · reach % = how often gold moved that far by 17:00 New York on past days, direction not included · {src}</div>",
                    unsafe_allow_html=True)

    live()


if __name__ == "__main__" and st is not None:
    main()
