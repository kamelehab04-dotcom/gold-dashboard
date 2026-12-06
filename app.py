"""BLACK PYRAMID — single-file Streamlit application."""
from __future__ import annotations

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv


# ===================== CONFIGURATION =====================

MARKETS = {
    "EURUSD": {"class": "Forex", "description": "Euro / US Dollar", "yahoo": "EURUSD=X", "td": "EUR/USD", "pip": 0.0001},
    "GBPUSD": {"class": "Forex", "description": "British Pound / US Dollar", "yahoo": "GBPUSD=X", "td": "GBP/USD", "pip": 0.0001},
    "USDJPY": {"class": "Forex", "description": "US Dollar / Japanese Yen", "yahoo": "JPY=X", "td": "USD/JPY", "pip": 0.01},
    "AUDUSD": {"class": "Forex", "description": "Australian Dollar / US Dollar", "yahoo": "AUDUSD=X", "td": "AUD/USD", "pip": 0.0001},
    "USDCAD": {"class": "Forex", "description": "US Dollar / Canadian Dollar", "yahoo": "CAD=X", "td": "USD/CAD", "pip": 0.0001},
    "USDCHF": {"class": "Forex", "description": "US Dollar / Swiss Franc", "yahoo": "CHF=X", "td": "USD/CHF", "pip": 0.0001},
    "NZDUSD": {"class": "Forex", "description": "New Zealand Dollar / US Dollar", "yahoo": "NZDUSD=X", "td": "NZD/USD", "pip": 0.0001},
    "EURGBP": {"class": "Forex", "description": "Euro / British Pound", "yahoo": "EURGBP=X", "td": "EUR/GBP", "pip": 0.0001},
    "XAUUSD": {"class": "Gold", "description": "Gold / US Dollar", "yahoo": "GC=F", "td": "XAU/USD", "pip": 0.1},
    "BTCUSD": {"class": "Crypto", "description": "Bitcoin / US Dollar", "yahoo": "BTC-USD", "td": "BTC/USD", "binance": "BTC/USDT", "pip": 1.0},
    "ETHUSD": {"class": "Crypto", "description": "Ethereum / US Dollar", "yahoo": "ETH-USD", "td": "ETH/USD", "binance": "ETH/USDT", "pip": 0.1},
    "SOLUSD": {"class": "Crypto", "description": "Solana / US Dollar", "yahoo": "SOL-USD", "td": "SOL/USD", "binance": "SOL/USDT", "pip": 0.01},
    "XRPUSD": {"class": "Crypto", "description": "XRP / US Dollar", "yahoo": "XRP-USD", "td": "XRP/USD", "binance": "XRP/USDT", "pip": 0.0001},
}
TIMEFRAMES = {
    "D1": {"interval": "1d", "period": "2y"},
    "H4": {"interval": "1h", "period": "730d", "resample": "4h"},
    "H1": {"interval": "1h", "period": "730d"},
    "M30": {"interval": "30m", "period": "60d"},
    "M15": {"interval": "15m", "period": "60d"},
    "M5": {"interval": "5m", "period": "60d"},
}
DEFAULT_SETTINGS = {
    "session_filter": True, "partial_pct": 50,
    "swing_lookback": 80, "atr_period": 14, "vp_lookback": 150,
}



# ===================== MARKET DATA PROVIDERS =====================

import os
from datetime import datetime, timezone
import pandas as pd
import requests

class MarketDataHub:
    """Hybrid market data: Yahoo Finance, Binance via ccxt, Twelve Data."""
    def __init__(self):
        self.last_sources = {}

    @staticmethod
    def _normalize(df):
        if df is None or df.empty:
            return None
        x = df.copy()
        x.columns = [str(c).lower().replace(" ", "_") for c in x.columns]
        if isinstance(x.columns, pd.MultiIndex):
            x.columns = [str(c[0]).lower() for c in x.columns]
        needed = ["open", "high", "low", "close"]
        if not all(c in x.columns for c in needed):
            return None
        if "volume" not in x.columns:
            x["volume"] = 0.0
        x = x[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
        x = x.dropna(subset=needed)
        x = x[~x.index.duplicated(keep="last")].sort_index()
        return x if len(x) >= 30 else None

    def _yahoo(self, market, tf):
        import yfinance as yf
        cfg = {"D1": ("1d", "2y"), "H4": ("1h", "730d"), "H1": ("1h", "730d"), "M30": ("15m", "60d"), "M15": ("15m", "60d"), "M5": ("5m", "60d")}[tf]
        raw = yf.download(market["yahoo"], period=cfg[1], interval=cfg[0], auto_adjust=False, progress=False, threads=False)
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns={c: str(c).lower() for c in raw.columns})
        out = self._normalize(raw)
        if out is not None and tf == "H4":
            out = out.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
        elif out is not None and tf == "M30":
            out = out.resample("30min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
        return out

    def _binance(self, market, tf):
        import ccxt
        exchange = ccxt.binance({"enableRateLimit": True})
        symbol = market.get("binance")
        if not symbol:
            return None
        timeframe = {"D1":"1d","H4":"4h","H1":"1h","M30":"30m","M15":"15m","M5":"5m"}[tf]
        rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=500)
        if not rows:
            return None
        df = pd.DataFrame(rows, columns=["timestamp","open","high","low","close","volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        return self._normalize(df.set_index("timestamp"))

    def _twelvedata(self, market, tf):
        key = os.getenv("TWELVEDATA_API_KEY", "").strip()
        if not key:
            return None
        interval = {"D1":"1day","H4":"4h","H1":"1h","M30":"30min","M15":"15min","M5":"5min"}[tf]
        url = "https://api.twelvedata.com/time_series"
        r = requests.get(url, params={"symbol":market["td"],"interval":interval,"outputsize":500,"apikey":key}, timeout=18)
        r.raise_for_status()
        payload = r.json()
        if "values" not in payload:
            raise RuntimeError(payload.get("message", payload.get("status", "Twelve Data returned no values")))
        df = pd.DataFrame(payload["values"])
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for c in ["open","high","low","close","volume"]:
            if c not in df: df[c] = 0
        df = df.set_index("datetime").sort_index()
        return self._normalize(df)

    def fetch(self, symbol, market, tf):
        providers = []
        if market["class"] == "Crypto":
            providers = [("Binance", self._binance), ("Yahoo Finance", self._yahoo), ("Twelve Data", self._twelvedata)]
        else:
            providers = [("Yahoo Finance", self._yahoo), ("Twelve Data", self._twelvedata)]
        errors = []
        for name, fn in providers:
            try:
                df = fn(market, tf)
                if df is not None and len(df) >= 30:
                    self.last_sources[f"{symbol}_{tf}"] = name
                    return df, {"source": name, "rows": len(df), "last_time": str(df.index[-1]), "error": None}
                errors.append(f"{name}: insufficient/no data")
            except Exception as exc:
                errors.append(f"{name}: {str(exc)[:180]}")
        return None, {"source": "Unavailable", "rows": 0, "last_time": "N/A", "error": " | ".join(errors)}

    def check_connections(self, symbol):
        import yfinance as yf
        result = {}
        try:
            mkt = None
            mkt = MARKETS[symbol]
            raw = yf.download(mkt["yahoo"], period="5d", interval="1d", progress=False, threads=False)
            result["Yahoo Finance"] = {"ok": raw is not None and not raw.empty, "message": "Market data reachable" if raw is not None and not raw.empty else "No data returned"}
        except Exception as e:
            result["Yahoo Finance"] = {"ok": False, "message": str(e)[:160]}
        td = os.getenv("TWELVEDATA_API_KEY", "").strip()
        result["Twelve Data"] = {"ok": bool(td), "message": "API key configured; live request is tested during analysis" if td else "API key not configured"}
        if mkt["class"] == "Crypto":
            try:
                import ccxt
                ex = ccxt.binance({"enableRateLimit": True})
                ex.fetch_time()
                result["Binance / ccxt"] = {"ok": True, "message": "Exchange endpoint reachable"}
            except Exception as e:
                result["Binance / ccxt"] = {"ok": False, "message": str(e)[:160]}
        return result



# ===================== ANALYSIS ENGINE =====================

from datetime import datetime, timezone
import numpy as np
import pandas as pd


def _atr(df, period=14):
    h, l, c = df.high, df.low, df.close
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def _swings(df, left=3, right=3):
    highs, lows = [], []
    h, l = df.high.values, df.low.values
    for i in range(left, len(df)-right):
        if h[i] == max(h[i-left:i+right+1]): highs.append((i, float(h[i])))
        if l[i] == min(l[i-left:i+right+1]): lows.append((i, float(l[i])))
    return highs, lows

def _structure(df):
    highs, lows = _swings(df)
    if len(highs) < 2 or len(lows) < 2:
        return "NEUTRAL", "INSUFFICIENT SWINGS", "Not enough confirmed swing points"
    hh = highs[-1][1] > highs[-2][1]
    hl = lows[-1][1] > lows[-2][1]
    lh = highs[-1][1] < highs[-2][1]
    ll = lows[-1][1] < lows[-2][1]
    close = float(df.close.iloc[-1])
    if hh and hl:
        bias = "BULLISH"
    elif lh and ll:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"
    broken = "NO RECENT BREAK"
    if close > highs[-1][1]: broken = "BULLISH BOS"
    elif close < lows[-1][1]: broken = "BEARISH BOS"
    return bias, broken, f"Last swing high {highs[-1][1]:.5f} · low {lows[-1][1]:.5f}"

def _liquidity(df):
    highs, lows = _swings(df.tail(120))
    current = float(df.close.iloc[-1])
    prior_high = highs[-1][1] if highs else None
    prior_low = lows[-1][1] if lows else None
    last = df.iloc[-1]
    sweep_buy = bool(prior_low and last.low < prior_low and last.close > prior_low)
    sweep_sell = bool(prior_high and last.high > prior_high and last.close < prior_high)
    return {"BSL": prior_high, "SSL": prior_low, "bullish_sweep": sweep_buy, "bearish_sweep": sweep_sell}

def _fvg_ob(df):
    fvg = None
    ob = None
    # Three-candle imbalance scan; most recent valid gap.
    start = max(2, len(df)-80)
    for i in range(start, len(df)):
        a, c = df.iloc[i-2], df.iloc[i]
        if c.low > a.high:
            fvg = {"type":"BULLISH FVG","low":float(a.high),"high":float(c.low)}
        elif c.high < a.low:
            fvg = {"type":"BEARISH FVG","low":float(c.high),"high":float(a.low)}
    # Last opposite candle before a large displacement candle.
    atr = _atr(df).iloc[-1]
    if pd.notna(atr) and atr > 0:
        for i in range(len(df)-1, max(2, len(df)-35), -1):
            prev, cur = df.iloc[i-1], df.iloc[i]
            body = abs(cur.close-cur.open)
            if body >= 1.25*atr:
                if cur.close > cur.open and prev.close < prev.open:
                    ob = {"type":"BULLISH OB","low":float(prev.low),"high":float(prev.high)}
                    break
                if cur.close < cur.open and prev.close > prev.open:
                    ob = {"type":"BEARISH OB","low":float(prev.low),"high":float(prev.high)}
                    break
    return fvg, ob

def _volume_profile(df, lookback=150):
    """Approximate volume-at-price profile from candle typical prices and volume."""
    x = df.tail(lookback).copy()
    empty = {"POC":None,"VAH":None,"VAL":None,"HVN":None,"coverage":0,"bars":0,"total_volume":0.0}
    if x.empty:
        return empty
    x["volume"] = pd.to_numeric(x.volume, errors="coerce").fillna(0).clip(lower=0)
    x = x[(x.high >= x.low) & x.volume.gt(0)]
    if x.empty or float(x.volume.sum()) <= 0:
        return empty
    typical = ((x.high + x.low + x.close) / 3).astype(float)
    low, high = float(x.low.min()), float(x.high.max())
    if not np.isfinite(low + high) or high <= low:
        return empty
    bins = min(60, max(20, int(np.sqrt(len(x)) * 4)))
    edges = np.linspace(low, high, bins + 1)
    vol, _ = np.histogram(typical, bins=edges, weights=x.volume)
    centers = (edges[:-1] + edges[1:]) / 2
    total = float(vol.sum())
    if total <= 0:
        return empty
    poc_idx = int(np.argmax(vol))
    left = right = poc_idx
    target = total * 0.70
    accumulated = float(vol[poc_idx])
    while accumulated < target and (left > 0 or right < len(vol) - 1):
        left_vol = float(vol[left - 1]) if left > 0 else -1.0
        right_vol = float(vol[right + 1]) if right < len(vol) - 1 else -1.0
        if right_vol >= left_vol and right < len(vol) - 1:
            right += 1
            accumulated += float(vol[right])
        elif left > 0:
            left -= 1
            accumulated += float(vol[left])
        else:
            break
    # HVN is the strongest secondary local volume node, not a duplicate POC label.
    peaks = [i for i in range(1, len(vol)-1) if vol[i] >= vol[i-1] and vol[i] >= vol[i+1] and i != poc_idx]
    hvn_idx = max(peaks, key=lambda i: vol[i]) if peaks else poc_idx
    return {"POC":float(centers[poc_idx]), "VAH":float(edges[right+1]),
            "VAL":float(edges[left]), "HVN":float(centers[hvn_idx]),
            "coverage":float(accumulated/total), "bars":int(len(x)), "total_volume":total}

def _session(market_class):
    now = datetime.now(timezone.utc)
    h = now.hour
    if market_class == "Crypto":
        return "24/7 CRYPTO"
    if 7 <= h < 12: return "LONDON"
    if 12 <= h < 16: return "LONDON + NEW YORK"
    if 16 <= h < 21: return "NEW YORK"
    if 0 <= h < 7: return "ASIA"
    return "LOW-LIQUIDITY / TRANSITION"

def analyze_market(symbol, market, hub, settings):
    frames, metas, errors = {}, {}, []
    for tf in TIMEFRAMES:
        df, meta = hub.fetch(symbol, market, tf)
        metas[tf] = meta
        if df is not None and len(df) >= 30:
            frames[tf] = df
        else:
            errors.append(f"{tf} unavailable: {meta.get('error','No data')}")
    tf_info = {}
    for tf in ["D1","H4","H1","M30","M15","M5"]:
        if tf in frames:
            b, s, d = _structure(frames[tf])
            tf_info[tf] = {"bias":b,"structure":s,"detail":d}
        else:
            tf_info[tf] = {"bias":"UNAVAILABLE","structure":"NO DATA","detail":"Provider returned insufficient candles"}
    checklist = []
    def add(name, passed, detail, warning=False):
        checklist.append({"name":name,"passed":bool(passed),"detail":detail,"warning":warning})
    required = ["D1","H4","H1","M15","M5"]  # M30 is an optional volume-profile context feed
    data_ok = all(t in frames for t in required)
    add("Multi-timeframe data", data_ok, "All five timeframes loaded" if data_ok else "One or more required timeframes are missing")
    if not data_ok:
        return _empty_result(symbol, metas, errors, tf_info, checklist)

    # Reject stale market feeds before evaluating a setup. Crypto needs tighter freshness.
    now_utc = pd.Timestamp.now(tz="UTC")
    freshness_limits = {"D1": 48*60, "H4": 12*60, "H1": 180, "M15": 60,
                        "M5": 20 if market["class"] == "Crypto" else 60}
    stale_details = []
    for tf in required:
        stamp = pd.Timestamp(frames[tf].index[-1])
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        age_minutes = max(0.0, (now_utc - stamp).total_seconds() / 60.0)
        if age_minutes > freshness_limits[tf]:
            stale_details.append(f"{tf} candle is {age_minutes:.0f} min old (limit {freshness_limits[tf]} min)")
    freshness_ok = not stale_details
    add("Data freshness", freshness_ok, "All timeframe candles are fresh" if freshness_ok else "Stale feed: " + "; ".join(stale_details))
    if not freshness_ok:
        stale_result = _empty_result(symbol, metas, errors + stale_details, tf_info, checklist)
        stale_result["status"] = "STALE DATA — NO TRADE"
        stale_result["reason"] = "Market data is too old for a reliable entry; refresh the provider before evaluating a trade."
        return stale_result

    d1, h4, h1, m15, m5 = [frames[t] for t in required]
    m30 = frames.get("M30")
    d1b, h4b, h1b = tf_info["D1"]["bias"], tf_info["H4"]["bias"], tf_info["H1"]["bias"]
    # H4 is the primary narrative. H1 confirms, soft-conflicts, or is neutral;
    # a neutral H1 no longer erases a usable H4 trend. Opposing H4/H1 remains mixed.
    if h4b in ("BULLISH", "BEARISH"):
        directional = h4b if h1b in (h4b, "NEUTRAL") else "MIXED"
    elif h1b in ("BULLISH", "BEARISH"):
        directional = h1b
    else:
        directional = "MIXED"
    htf_grade = ("A" if directional in ("BULLISH", "BEARISH") and h4b == h1b == directional
                 else "B" if directional in ("BULLISH", "BEARISH") else "C")
    d1_conflict = d1b not in (directional, "NEUTRAL") if directional != "MIXED" else False
    add("HTF alignment", directional != "MIXED", f"H4={h4b}; H1={h1b}; D1={d1b} (D1 context only; HTF grade {htf_grade})", warning=(directional != "MIXED" and (d1_conflict or htf_grade == "B")))
    price = float(m5.close.iloc[-1])
    h4_liq = _liquidity(h4)
    m15_liq = _liquidity(m15)
    sweep_bull = m15_liq["bullish_sweep"] or _liquidity(m5)["bullish_sweep"]
    sweep_bear = m15_liq["bearish_sweep"] or _liquidity(m5)["bearish_sweep"]
    add("Liquidity sweep", sweep_bull or sweep_bear, "Bullish sweep detected" if sweep_bull else "Bearish sweep detected" if sweep_bear else "No confirmed sweep on M15/M5")
    fvg, ob = _fvg_ob(h1)
    add("Institutional POI", bool(fvg or ob), f"FVG: {fvg['type'] if fvg else 'N/A'}; OB: {ob['type'] if ob else 'N/A'}")
    vp = _volume_profile(m30, settings.get("vp_lookback",150)) if m30 is not None else {"POC":None,"VAH":None,"VAL":None,"HVN":None,"coverage":0,"bars":0,"total_volume":0.0}
    vp["timeframe"] = "M30"
    vp_ok = vp["POC"] is not None
    add("Volume Profile", vp_ok, f"M30 POC={vp['POC']:.5f}; VAH={vp['VAH']:.5f}; VAL={vp['VAL']:.5f}; value area={vp.get('coverage',0):.0%}" if vp_ok else "M30 volume unavailable; VP is informational and will not block a valid setup", warning=True)

    # Independent volume profiles for each decision timeframe. Each profile uses
    # its own candles and volume; it is informational/confluence, never a hard gate.
    multi_vp = {}
    for vp_tf in ("H4", "H1", "M15", "M5"):
        vp_frame = frames.get(vp_tf)
        profile = _volume_profile(vp_frame, settings.get("vp_lookback",150)) if vp_frame is not None else {"POC":None,"VAH":None,"VAL":None,"HVN":None,"coverage":0,"bars":0,"total_volume":0.0}
        last_px = float(vp_frame.close.iloc[-1]) if vp_frame is not None and not vp_frame.empty else None
        if profile.get("POC") is None or last_px is None:
            location = "UNAVAILABLE"
            poc_distance = None
        else:
            location = "ABOVE VAH" if last_px > profile["VAH"] else "BELOW VAL" if last_px < profile["VAL"] else "INSIDE VALUE AREA"
            poc_distance = ((last_px - profile["POC"]) / profile["POC"] * 100.0) if profile["POC"] else None
        profile.update({"timeframe":vp_tf,"current_price":last_px,"location":location,"poc_distance_pct":poc_distance})
        multi_vp[vp_tf] = profile

    # Dealing range based on last 80 H4 candles.
    dr = h4.tail(80)
    range_high, range_low = float(dr.high.max()), float(dr.low.min())
    midpoint = (range_high+range_low)/2
    zone = "PREMIUM" if price > midpoint else "DISCOUNT"
    add("Premium / Discount", (zone=="DISCOUNT" and directional=="BULLISH") or (zone=="PREMIUM" and directional=="BEARISH"), f"Price is in {zone}; 50% of recent H4 dealing range")
    session = _session(market["class"])
    session_ok = not settings.get("session_filter") or market["class"]=="Crypto" or session in ["LONDON","LONDON + NEW YORK","NEW YORK"]
    add("Trading session", session_ok, f"Current session: {session}", warning=not session_ok)

    # MSS proxy: close breaks recent local structure after a sweep.
    def mss(df, side):
        window = df.tail(18).iloc[:-1]
        last = df.iloc[-1]
        if side=="BUY": return bool(len(window) and last.close > window.high.max() and last.close > last.open)
        return bool(len(window) and last.close < window.low.min() and last.close < last.open)
    bull_mss = mss(m5,"BUY") or mss(m15,"BUY")
    bear_mss = mss(m5,"SELL") or mss(m15,"SELL")
    # Detect a recent confirmed structure break, not only a break on the very last candle.
    # Use closed candles (-2 onward) so a forming M5 candle cannot create a false signal.
    def recent_break(df, side, bars=4, window=18):
        end = len(df) - 1  # exclude the latest possibly-forming candle
        for pos in range(end - 1, max(window, end - bars) - 1, -1):
            prior = df.iloc[max(0, pos-window):pos]
            candle = df.iloc[pos]
            if len(prior) < window:
                continue
            if side == "BUY" and candle.close > prior.high.max() and candle.close > candle.open:
                return True, float(prior.high.max())
            if side == "SELL" and candle.close < prior.low.min() and candle.close < candle.open:
                return True, float(prior.low.min())
        return False, None

    recent_bull_break, bull_break_level = recent_break(m5, "BUY")
    recent_bear_break, bear_break_level = recent_break(m5, "SELL")
    bull_mss = bull_mss or recent_bull_break
    bear_mss = bear_mss or recent_bear_break
    add("MSS / CHoCH", bull_mss or bear_mss, "Recent bullish structure break" if recent_bull_break else "Recent bearish structure break" if recent_bear_break else "Bullish structure shift" if bull_mss else "Bearish structure shift" if bear_mss else "No valid displacement break")
    # Candle confirmation: engulfing or strong rejection wick/body ratio.
    # Use the last fully CLOSED M5 candle; never validate a live/forming candle.
    prev, cur = m5.iloc[-3], m5.iloc[-2]
    bull_engulf = cur.close>cur.open and prev.close<prev.open and cur.close>=prev.open and cur.open<=prev.close
    bear_engulf = cur.close<cur.open and prev.close>prev.open and cur.close<=prev.open and cur.open>=prev.close
    add("M5 candle confirmation", bull_engulf or bear_engulf, "Bullish engulfing" if bull_engulf else "Bearish engulfing" if bear_engulf else "No qualifying engulfing candle")

    # Independent setup engines. All candle-based decisions use the last CLOSED candle.
    signal_candle = m5.iloc[-2]
    previous_candle = m5.iloc[-3]
    candle_range = max(float(signal_candle.high - signal_candle.low), 1e-12)
    body_ratio = abs(float(signal_candle.close - signal_candle.open)) / candle_range
    close_near_low = (float(signal_candle.close) - float(signal_candle.low)) / candle_range <= 0.32
    close_near_high = (float(signal_candle.high) - float(signal_candle.close)) / candle_range <= 0.32
    bearish_displacement = bool(signal_candle.close < signal_candle.open and body_ratio >= 0.50 and close_near_low)
    bullish_displacement = bool(signal_candle.close > signal_candle.open and body_ratio >= 0.50 and close_near_high)
    bearish_momentum = bool(signal_candle.close < signal_candle.open and signal_candle.close < previous_candle.close)
    bullish_momentum = bool(signal_candle.close > signal_candle.open and signal_candle.close > previous_candle.close)
    atr_probe = _atr(m5, settings.get("atr_period",14))
    atr_probe_value = float(atr_probe.iloc[-2]) if len(atr_probe) > 1 and pd.notna(atr_probe.iloc[-2]) else None
    max_chase_atr = float(settings.get("max_chase_atr", 1.75))

    # Fresh BOS detector: only completed candles are evaluated.
    m15_bull_break, m15_bull_level = recent_break(m15, "BUY", bars=4, window=12)
    m15_bear_break, m15_bear_level = recent_break(m15, "SELL", bars=4, window=12)
    bear_distance = abs(price - bear_break_level) if bear_break_level is not None else None
    bull_distance = abs(price - bull_break_level) if bull_break_level is not None else None
    bear_continuation = bool(directional == "BEARISH" and recent_bear_break and bearish_displacement
        and atr_probe_value and bear_distance is not None and price < bear_break_level
        and bear_distance <= atr_probe_value * max_chase_atr)
    bull_continuation = bool(directional == "BULLISH" and recent_bull_break and bullish_displacement
        and atr_probe_value and bull_distance is not None and price > bull_break_level
        and bull_distance <= atr_probe_value * max_chase_atr)

    # Define execution-frame biases before any setup engine references them.
    m5_bias = tf_info["M5"]["bias"]
    m15_bias = tf_info["M15"]["bias"]

    bull_pullback_zone = next((z for z in (fvg, ob) if z and z.get("type", "").startswith("BULLISH")), None)
    bear_pullback_zone = next((z for z in (fvg, ob) if z and z.get("type", "").startswith("BEARISH")), None)
    in_bull_poi = bool(bull_pullback_zone and bull_pullback_zone["low"] <= price <= bull_pullback_zone["high"])
    in_bear_poi = bool(bear_pullback_zone and bear_pullback_zone["low"] <= price <= bear_pullback_zone["high"])
    # Pullback needs a directional H4/H1 narrative, a real POI retest, and
    # agreement from both execution frames. A sweep is not required for a pullback.
    bull_pullback = bool(directional == "BULLISH" and m15_bias in ("BULLISH", "NEUTRAL") and
                         m5_bias == "BULLISH" and in_bull_poi and (bullish_momentum or bullish_displacement))
    bear_pullback = bool(directional == "BEARISH" and m15_bias in ("BEARISH", "NEUTRAL") and
                         m5_bias == "BEARISH" and in_bear_poi and (bearish_momentum or bearish_displacement))

    # Trend continuation does NOT require a new sweep or fresh BOS every time.
    # It requires aligned HTF direction, M5 directional structure, closed-candle momentum,
    # and supportive value-area location (or a fresh BOS/displacement).
    bearish_value_support = bool(vp_ok and price < vp["VAL"])
    bullish_value_support = bool(vp_ok and price > vp["VAH"])
    # Continuation now uses H4/H1 for direction and M15+M5 for execution confirmation.
    # M30 Volume Profile is confluence, not a mandatory gate: a missing/neutral VP must not
    # suppress a technically confirmed setup.
    bear_ltf_confirm = bool(m15_bias == "BEARISH" and m5_bias == "BEARISH" and
                            (m15_bear_break or recent_bear_break or bearish_displacement) and
                            (bearish_momentum or bearish_displacement or recent_bear_break))
    bull_ltf_confirm = bool(m15_bias == "BULLISH" and m5_bias == "BULLISH" and
                            (m15_bull_break or recent_bull_break or bullish_displacement) and
                            (bullish_momentum or bullish_displacement or recent_bull_break))
    bear_trend = bool(directional == "BEARISH" and bear_ltf_confirm and
                      (bearish_value_support or bear_continuation or recent_bear_break or m15_bear_break or bearish_displacement))
    bull_trend = bool(directional == "BULLISH" and bull_ltf_confirm and
                      (bullish_value_support or bull_continuation or recent_bull_break or m15_bull_break or bullish_displacement))

    # Reversal is independent from the old HTF direction, but has a strict
    # proof chain: liquidity sweep -> MSS -> M15 break -> M5 displacement/close.
    # This allows a genuine reversal without treating a single wick as a trade.
    bull_reversal_proof = bool(sweep_bull and bull_mss and m15_bull_break and
                               m5_bias == "BULLISH" and bullish_displacement and
                               (bull_engulf or bullish_momentum))
    bear_reversal_proof = bool(sweep_bear and bear_mss and m15_bear_break and
                               m5_bias == "BEARISH" and bearish_displacement and
                               (bear_engulf or bearish_momentum))
    classic_buy = bool(bull_reversal_proof and zone == "DISCOUNT")
    classic_sell = bool(bear_reversal_proof and zone == "PREMIUM")
    setup_candidates = []
    if classic_buy: setup_candidates.append(("BUY", "SWEEP REVERSAL", 6))
    if classic_sell: setup_candidates.append(("SELL", "SWEEP REVERSAL", 6))
    if bull_pullback: setup_candidates.append(("BUY", "PULLBACK · BULLISH POI RETEST", 5))
    if bear_pullback: setup_candidates.append(("SELL", "PULLBACK · BEARISH POI RETEST", 5))
    if bull_continuation or bull_trend: setup_candidates.append(("BUY", "TREND CONTINUATION", 4))
    if bear_continuation or bear_trend: setup_candidates.append(("SELL", "TREND CONTINUATION", 4))

    # Breakout engine creates conditional STOP orders; it is not mislabeled as a market entry.
    breakout_side = None
    if directional == "BEARISH" and (recent_bear_break or m15_bear_break) and bearish_displacement:
        breakout_side = "SELL"
        setup_candidates.append(("SELL", "BREAKOUT · BEARISH BOS", 3))
    elif directional == "BULLISH" and (recent_bull_break or m15_bull_break) and bullish_displacement:
        breakout_side = "BUY"
        setup_candidates.append(("BUY", "BREAKOUT · BULLISH BOS", 3))

    side, setup_type = (None, "NONE")
    if setup_candidates:
        side, setup_type, _ = sorted(setup_candidates, key=lambda x: x[2], reverse=True)[0]

    # LTF status is strategy-aware: an opposing M15 is a warning/watch condition,
    # not a universal veto on every engine. MARKET still requires M5 confirmation.
    ltf_opposed = any(b not in (directional, "NEUTRAL") for b in (m15_bias, m5_bias)) if directional in ("BULLISH", "BEARISH") else True
    ltf_aligned = directional in ("BULLISH", "BEARISH") and m5_bias == directional and m15_bias in (directional, "NEUTRAL")
    ltf_conflict_resolved = directional in ("BULLISH", "BEARISH") and m5_bias == directional and m15_bias == "NEUTRAL"
    reversal_watch = ltf_opposed
    ltf_detail = (f"M5 aligned with {directional}; M15 neutral (partial)" if ltf_conflict_resolved
                  else f"M15/M5 align with {directional}" if ltf_aligned
                  else f"Early-watch only: M15={m15_bias}, M5={m5_bias}; wait for M5 confirmation" if directional in ("BULLISH", "BEARISH")
                  else f"HTF conflict: H4={h4b}, H1={h1b}")
    add("LTF reversal / continuation", ltf_aligned, ltf_detail, warning=(directional in ("BULLISH", "BEARISH") and not ltf_aligned))

    vp_location = "UNAVAILABLE"
    if vp_ok:
        vp_location = "ABOVE VAH" if price > vp["VAH"] else "BELOW VAL" if price < vp["VAL"] else "INSIDE VALUE AREA"
    add("Volume Profile location", vp_ok, f"Current price is {vp_location}" if vp_ok else "No usable volume profile", warning=not vp_ok)

    atr_series = _atr(m5, settings.get("atr_period",14))
    atr = float(atr_series.iloc[-2]) if len(atr_series) > 1 and pd.notna(atr_series.iloc[-2]) else None
    entry, sl, tp1, tp2 = price, None, None, None

    def structural_target(side_name, from_price):
        """Nearest confirmed external swing target in the trade direction."""
        candidates = []
        for frame in (h1, h4):
            highs, lows = _swings(frame.tail(180))
            levels = highs if side_name == "BUY" else lows
            for _, level in levels:
                level = float(level)
                if (level - from_price) * (1 if side_name == "BUY" else -1) > 0:
                    candidates.append(level)
        if candidates:
            return min(candidates) if side_name == "BUY" else max(candidates)
        # Last-resort structural boundary from the recent H4 dealing range.
        boundary = float(h4.tail(80).high.max() if side_name == "BUY" else h4.tail(80).low.min())
        return boundary if (boundary - from_price) * (1 if side_name == "BUY" else -1) > 0 else None

    if side and atr and atr > 0:
        recent = m5.tail(24)
        buffer = atr * 0.20
        sl = float(recent.low.min() - buffer) if side == "BUY" else float(recent.high.max() + buffer)
        liquidity_target = structural_target(side, entry)
        if liquidity_target is not None:
            tp2 = float(liquidity_target)
            tp1 = entry + (tp2-entry)*0.5
    add("ATR / stop integrity", atr is not None and atr > 0, f"ATR={atr:.5f}" if atr else "ATR unavailable; stop cannot be validated")
    add("Liquidity target", tp2 is not None, "Structural swing target identified" if tp2 is not None else "No valid external structural target identified")

    # MARKET requires a strategy signal plus same-direction closed M5 confirmation.
    # M15 disagreement downgrades the idea to EARLY WATCH; it does not erase it.
    market_confirmation = bool(
        side and ((side == "SELL" and (bear_trend or bear_continuation or bear_pullback or classic_sell))
                  or (side == "BUY" and (bull_trend or bull_continuation or bull_pullback or classic_buy)))
    )
    m5_market_confirmed = ((side == "SELL" and m5_bias == "BEARISH" and (bearish_momentum or bearish_displacement or bear_mss))
                           or (side == "BUY" and m5_bias == "BULLISH" and (bullish_momentum or bullish_displacement or bull_mss)))
    passed_hard = bool(directional in ("BULLISH", "BEARISH") and market_confirmation and m5_market_confirmed
                       and sl is not None and tp2 is not None and session_ok)
    status = "CONFIRMED SETUP" if passed_hard else "WAIT / NO TRADE"
    reason = (f"{setup_type}: M5 confirmation, structural invalidation and target are valid"
              if passed_hard else "No confirmed market entry. See strategy diagnostics and Early Watch conditions.")

    # Build explicit diagnostics for each engine. WATCH is informational, never a market order.
    engine_status = {}
    def engine_record(active, watch, side_name, active_reason, watch_reason, inactive_reason):
        if active:
            return {"status":"CONFIRMED", "side":side_name, "reason":active_reason}
        if watch:
            return {"status":"EARLY WATCH", "side":side_name, "reason":watch_reason}
        return {"status":"NO SETUP", "side":side_name or "—", "reason":inactive_reason}

    bear_watch = bool(directional == "BEARISH" and bearish_value_support and
                      (bear_mss or recent_bear_break or bear_pullback_zone is not None) and m5_bias != "BULLISH")
    bull_watch = bool(directional == "BULLISH" and bullish_value_support and
                      (bull_mss or recent_bull_break or bull_pullback_zone is not None) and m5_bias != "BEARISH")
    engine_status["trend_continuation"] = engine_record(
        bear_trend or bull_trend or bear_continuation or bull_continuation, bear_watch or bull_watch,
        "SELL" if directional == "BEARISH" else "BUY" if directional == "BULLISH" else "—",
        "HTF direction, M5 momentum and value/structure conditions align",
        "HTF direction and value/structure support exist; wait for same-direction M5 close",
        "Need aligned H4/H1 direction, value support and directional M5 structure")
    engine_status["pullback"] = engine_record(
        bear_pullback or bull_pullback,
        bool((directional == "BEARISH" and bear_pullback_zone and not in_bear_poi) or
             (directional == "BULLISH" and bull_pullback_zone and not in_bull_poi)),
        "SELL" if directional == "BEARISH" else "BUY" if directional == "BULLISH" else "—",
        "Price retested directional POI and closed with momentum",
        "Directional FVG/OB exists; waiting for price retest and M5 reaction",
        "No directional FVG/OB pullback condition")
    engine_status["reversal"] = engine_record(
        classic_buy or classic_sell,
        bool((directional == "BEARISH" and sweep_bear) or (directional == "BULLISH" and sweep_bull)),
        "BUY" if classic_buy or (directional == "BULLISH" and sweep_bull) else "SELL" if classic_sell or (directional == "BEARISH" and sweep_bear) else "—",
        "Liquidity sweep, structure shift and candle confirmation align",
        "Counter-side liquidity sweep detected; waiting for MSS and close confirmation",
        "No qualifying sweep against the active directional narrative")
    engine_status["breakout"] = engine_record(
        breakout_side is not None,
        bool(directional in ("BULLISH", "BEARISH") and
             ((directional == "BEARISH" and m5_bias in ("NEUTRAL", "BULLISH") and bearish_value_support) or
              (directional == "BULLISH" and m5_bias in ("NEUTRAL", "BEARISH") and bullish_value_support))),
        "SELL" if directional == "BEARISH" else "BUY" if directional == "BULLISH" else "—",
        "Fresh directional BOS and displacement detected; pending trigger may be prepared",
        "Directional context exists; waiting for closed-candle breakout displacement",
        "No aligned breakout context or value-area support")

    early_watch = None
    if not passed_hard:
        watch_rows = [(k, v) for k, v in engine_status.items() if v["status"] == "EARLY WATCH"]
        if watch_rows:
            watch_key, watch_data = watch_rows[0]
            early_watch = {"engine":watch_key, **watch_data,
                           "activation":"Wait for a completed M5 candle in the stated direction, then rerun analysis."}

    # PRE-ENTRY is a planning layer between EARLY WATCH and a confirmed order.
    # It identifies a real directional POI and its activation/invalidation conditions,
    # but it never creates or submits an order.
    pre_entry = None
    if early_watch:
        watch_side = early_watch.get("side")
        watch_poi = bear_pullback_zone if watch_side == "SELL" else bull_pullback_zone if watch_side == "BUY" else None
        if watch_poi and atr is not None and atr > 0:
            poi_low = float(min(watch_poi["low"], watch_poi["high"]))
            poi_high = float(max(watch_poi["low"], watch_poi["high"]))
            # For a pullback entry, a SELL POI should be above price and a BUY POI below price.
            correct_side_of_price = (poi_high >= price if watch_side == "SELL" else poi_low <= price)
            price_inside_poi = poi_low <= price <= poi_high
            target_candidate = structural_target(watch_side, price)
            preliminary_sl = (poi_high + atr * 0.20) if watch_side == "SELL" else (poi_low - atr * 0.20)
            target_valid = target_candidate is not None and ((target_candidate < price) if watch_side == "SELL" else (target_candidate > price))
            # Selling from DISCOUNT / buying from PREMIUM is treated as a chase risk.
            # The POI retest is mandatory in those locations; no market entry is implied.
            location_caution = ((watch_side == "SELL" and zone == "DISCOUNT") or
                                (watch_side == "BUY" and zone == "PREMIUM"))
            ready = bool(correct_side_of_price and atr > 0 and target_valid and
                         ((price_inside_poi) or (watch_side == "SELL" and poi_low > price) or
                          (watch_side == "BUY" and poi_high < price)))
            activation = (f"Wait for price to retrace into {watch_poi['type']} ({poi_low:.5f}–{poi_high:.5f}), "
                          f"then require a completed {watch_side.lower()} M5 confirmation candle." if not price_inside_poi
                          else f"Price is inside {watch_poi['type']}; wait for a completed {watch_side.lower()} M5 rejection/confirmation candle.")
            if location_caution:
                activation += " Do not chase at the current price; the POI retest is required because price is in an unfavorable premium/discount location."
            pre_entry = {
                "status":"PRE-ENTRY SETUP" if ready else "WAITING FOR PRE-ENTRY",
                "side":watch_side, "poi_type":watch_poi["type"],
                "zone_low":poi_low, "zone_high":poi_high,
                "stop_invalidation":float(preliminary_sl) if correct_side_of_price else None,
                "target_reference":float(target_candidate) if target_valid else None,
                "activation":activation,
                "reason":("Directional POI, ATR buffer and external structural target are available; M5 close is still required."
                          if ready else "A valid pre-entry plan is not complete: verify POI position, ATR and external target before preparing an order."),
                "location_caution":location_caution,
                "order_created":False
            }
        else:
            pre_entry = {
                "status":"WAITING FOR PRE-ENTRY", "side":watch_side,
                "poi_type":None, "zone_low":None, "zone_high":None,
                "stop_invalidation":None, "target_reference":None,
                "activation":"Wait for a valid directional FVG/OB POI and ATR data before defining a pre-entry zone.",
                "reason":"No usable directional POI or ATR is available to build a responsible pre-entry plan.",
                "location_caution":False, "order_created":False
            }

    # FAST OPPORTUNITY ENGINE v1.5: separate counter-trend reversal from
    # local momentum continuation. All triggers use the last fully closed M5 candle.
    fast_opportunity = {
        "status": "WAITING", "side": None, "entry": None, "sl": None,
        "tp1": None, "tp2": None, "rr": None, "grade": None,
        "setup_type": None, "current_price": float(price), "distance_atr": None,
        "htf_context": f"H4={h4b}; H1={h1b}",
        "reason": "Waiting for a fresh closed M5 trigger with M15 confirmation and classified H4/H1 context.",
        "timeframe": "M5 trigger · M15 structure/retest · H4/H1 context", "order_created": False
    }
    fast_break_buy, fast_break_buy_level = recent_break(m5, "BUY", bars=3, window=8)
    fast_break_sell, fast_break_sell_level = recent_break(m5, "SELL", bars=3, window=8)
    fast_buy_context = (m5_bias == "BULLISH" and m15_bias == "BULLISH")
    fast_sell_context = (m5_bias == "BEARISH" and m15_bias == "BEARISH")
    fast_buy_trigger = bool(fast_buy_context and (fast_break_buy or (bullish_displacement and (bull_engulf or bullish_momentum))))
    fast_sell_trigger = bool(fast_sell_context and (fast_break_sell or (bearish_displacement and (bear_engulf or bearish_momentum))))

    if fast_buy_trigger != fast_sell_trigger:
        fast_side = "BUY" if fast_buy_trigger else "SELL"
        side_bias = "BULLISH" if fast_side == "BUY" else "BEARISH"
        opposite_bias = "BEARISH" if fast_side == "BUY" else "BULLISH"
        h4_aligned = h4b == side_bias
        h1_aligned = h1b == side_bias
        h4_opposed = h4b == opposite_bias
        h1_opposed = h1b == opposite_bias
        countertrend = h4_opposed or h1_opposed
        side_sweep = sweep_bull if fast_side == "BUY" else sweep_bear
        side_mss = bull_mss if fast_side == "BUY" else bear_mss
        side_m15_break = m15_bull_break if fast_side == "BUY" else m15_bear_break
        side_m5_break = fast_break_buy if fast_side == "BUY" else fast_break_sell
        side_displacement = bullish_displacement if fast_side == "BUY" else bearish_displacement
        side_poi = bull_pullback_zone if fast_side == "BUY" else bear_pullback_zone
        poi_mid = ((float(side_poi["low"]) + float(side_poi["high"])) / 2) if side_poi else None
        poi_overlap = bool(side_poi and float(signal_candle.high) >= float(side_poi["low"]) and
                           float(signal_candle.low) <= float(side_poi["high"]))
        poi_retested = bool(poi_overlap and poi_mid is not None and
                            ((fast_side == "BUY" and float(signal_candle.close) > poi_mid) or
                             (fast_side == "SELL" and float(signal_candle.close) < poi_mid)))

        # Two distinct counter-trend paths:
        # 1) Reversal: sweep + MSS + M15 break + displacement + POI retest.
        reversal_confirmed = bool(side_sweep and side_mss and side_m15_break and
                                  side_displacement and poi_retested)
        # 2) Local momentum continuation: H1 and M15 agree, with M15 BOS,
        # M5 BOS/displacement and a successful directional POI retest. H4 may lag.
        momentum_continuation = bool(
            h4_opposed and h1_aligned and m15_bias == side_bias and
            side_m15_break and (side_m5_break or side_displacement) and
            side_displacement and poi_retested
        )
        fully_aligned = bool(h4_aligned and h1_aligned and m15_bias == side_bias)
        if fully_aligned:
            fast_setup_type = "ALIGNED MOMENTUM CONTINUATION"
        elif momentum_continuation:
            fast_setup_type = "COUNTER-TREND MOMENTUM CONTINUATION"
        elif reversal_confirmed:
            fast_setup_type = "COUNTER-TREND REVERSAL"
        else:
            fast_setup_type = None

        fast_entry = float(signal_candle.close)
        fast_recent = m5.iloc[-7:-1]
        fast_buffer = float(atr_probe_value or 0) * 0.15
        fast_sl = (float(fast_recent.low.min() - fast_buffer) if fast_side == "BUY"
                   else float(fast_recent.high.max() + fast_buffer))
        fast_risk = (fast_entry - fast_sl) if fast_side == "BUY" else (fast_sl - fast_entry)
        chase_distance = abs(float(price) - fast_entry)
        distance_atr = chase_distance / float(atr_probe_value) if atr_probe_value and atr_probe_value > 0 else None
        fresh_price = bool(distance_atr is not None and distance_atr <= 0.35)
        risk_valid = bool(atr_probe_value and atr_probe_value > 0 and fast_risk > 0 and
                          fast_risk <= atr_probe_value * 1.80)

        if countertrend and not (momentum_continuation or reversal_confirmed):
            fast_opportunity.update({
                "status": "WAITING FOR REVERSAL / RETEST", "side": fast_side,
                "distance_atr": distance_atr,
                "reason": (f"Counter-trend {fast_side}: H4={h4b}, H1={h1b}. To qualify, either complete a reversal "
                           "(sweep + MSS/CHoCH + M15 break + displacement + POI retest), or a local momentum continuation "
                           "(H1/M15 aligned + M15 BOS + M5 break/displacement + POI retest)."),
            })
        elif not fresh_price:
            fast_opportunity.update({
                "status": "SETUP EXPIRED / CHASED", "side": fast_side,
                "distance_atr": distance_atr, "setup_type": fast_setup_type,
                "reason": "Current price is more than 0.35 ATR from the closed-candle trigger. Do not chase; wait for a new trigger or retest.",
            })
        elif not risk_valid:
            fast_opportunity.update({
                "status": "WAITING FOR VALID RISK", "side": fast_side,
                "distance_atr": distance_atr, "setup_type": fast_setup_type,
                "reason": "M5/M15 trigger exists, but ATR or structural stop distance is invalid.",
            })
        else:
            fast_tp1 = fast_entry + fast_risk if fast_side == "BUY" else fast_entry - fast_risk
            fast_tp2 = fast_entry + fast_risk * 1.5 if fast_side == "BUY" else fast_entry - fast_risk * 1.5
            grade = "A" if fully_aligned else "B"
            if momentum_continuation:
                reason_text = "B-grade local momentum continuation: H1/M15 agree and M15 BOS + M5 displacement + POI retest confirm; H4 has not yet turned."
            elif reversal_confirmed and countertrend:
                reason_text = "B-grade counter-trend reversal: sweep, MSS/CHoCH, M15 break, displacement and POI retest confirmed."
            else:
                reason_text = "A-grade aligned momentum: H4/H1/M15 and closed M5 trigger agree."
            fast_opportunity = {
                "status": "CONFIRMED FAST SETUP", "side": fast_side,
                "entry": fast_entry, "sl": fast_sl, "tp1": fast_tp1,
                "tp2": fast_tp2, "rr": 1.5, "grade": grade,
                "setup_type": fast_setup_type or "ALIGNED MOMENTUM CONTINUATION",
                "current_price": float(price), "distance_atr": distance_atr,
                "htf_context": f"H4={h4b}; H1={h1b}", "reason": reason_text,
                "timeframe": "M5 trigger · M15 structure/retest · H4/H1 context", "order_created": False
            }
    elif m5_bias in ("BULLISH", "BEARISH") and m15_bias != m5_bias:
        fast_opportunity["reason"] = f"M5/M15 conflict: M5={m5_bias}, M15={m15_bias}; no confirmed fast setup."
    elif m5_bias in ("BULLISH", "BEARISH"):
        fast_opportunity["side"] = "BUY" if m5_bias == "BULLISH" else "SELL"
        fast_opportunity["reason"] = "M5/M15 direction exists, but a fresh closed-candle BOS or displacement trigger is missing."

    market_order = None
    if passed_hard:
        market_order = {"type":"MARKET", "side":side, "entry":float(entry), "sl":float(sl),
                        "tp1":float(tp1), "tp2":float(tp2), "status":"READY", "reason":reason}

    # Pending STOP requires a fresh directional BOS and matching M5 bias.
    pending_order = None
    pending_side = breakout_side
    if pending_side and atr_probe_value and atr_probe_value > 0 and session_ok:
        recent_closed = m5.iloc[-13:-1]
        trigger_buffer = max(atr_probe_value * 0.05, float(market.get("pip", 0.0001)) * 2)
        trigger = float(recent_closed.low.min() - trigger_buffer) if pending_side == "SELL" else float(recent_closed.high.max() + trigger_buffer)
        pending_sl = float(m5.iloc[-25:-1].high.max() + atr_probe_value * 0.20) if pending_side == "SELL" else float(m5.iloc[-25:-1].low.min() - atr_probe_value * 0.20)
        target = structural_target(pending_side, trigger)
        sign = 1 if pending_side == "BUY" else -1
        breakout_context = (pending_side == "SELL" and directional == "BEARISH" and m5_bias == "BEARISH") or (pending_side == "BUY" and directional == "BULLISH" and m5_bias == "BULLISH")
        if breakout_context and target is not None and (float(target)-trigger)*sign > 0 and (trigger-pending_sl)*sign > 0:
            pending_tp2 = float(target)
            pending_tp1 = trigger + (pending_tp2-trigger)*0.5
            pending_order = {"type":"PENDING STOP", "side":pending_side, "entry":trigger,
                "sl":pending_sl, "tp1":pending_tp1, "tp2":pending_tp2,
                "status":"WAITING FOR TRIGGER", "cancel_if":"Cancel if price invalidates the recent structure before activation",
                "reason":"Conditional break of the recent closed-candle range; not a market entry"}

    if side is None: side = "WAIT"
    chart = m15.tail(120)
    source_names = sorted(set(m.get("source","") for m in metas.values() if m.get("source") not in ["","Unavailable"]))
    # Stage health is graded independently: warnings/soft conflicts do not erase successful checks.
    def stage(name, items):
        passed_count = sum(bool(x["passed"]) for x in items)
        warning_count = sum(bool(x.get("warning")) for x in items if not x["passed"])
        total = len(items)
        status = "PASS" if passed_count == total else "PARTIAL" if passed_count or warning_count else "FAIL"
        return {"name":name,"passed":status == "PASS","status":status,
                "detail":f"{passed_count}/{total} checks passed" + (f" · {warning_count} informational warning(s)" if warning_count else "")}
    by_name = {x["name"]:x for x in checklist}
    stages = [
        stage("CONTEXT", [by_name[n] for n in ["Multi-timeframe data","Data freshness","HTF alignment","Trading session"]]),
        stage("NARRATIVE", [by_name[n] for n in ["Liquidity sweep","Institutional POI","Volume Profile","Premium / Discount","Volume Profile location"]]),
        stage("EXECUTION", [by_name[n] for n in ["MSS / CHoCH","M5 candle confirmation","LTF reversal / continuation"]]),
        stage("TRADE PLAN", [by_name[n] for n in ["ATR / stop integrity","Liquidity target"]]),
    ]
    return {
        "symbol":symbol,"status":status,"side":side,"reason":reason,"current_price":price,"entry":entry if side!="WAIT" else None,
        "sl":sl,"tp1":tp1,"tp2":tp2,"atr":atr,
        "market_order":market_order,"pending_order":pending_order,
        "timeframes":tf_info,"volume_profile":vp,"multi_timeframe_volume_profile":multi_vp,"checklist":checklist,"stages":stages,"data_meta":metas,
        "source":", ".join(source_names) if source_names else "Unavailable","analysis_time":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "session":session,"zone":zone,"fvg":fvg,"ob":ob,"liquidity":h4_liq,"chart":chart,"setup_type":setup_type,
        "setup_grade":("A" if passed_hard and htf_grade == "A" and m15_bias == m5_bias == directional else
                       "B" if passed_hard else "C" if early_watch else "—"),
        "htf_grade":htf_grade,
        "setup_candidates":[{"side":x[0],"setup":x[1],"priority":x[2]} for x in setup_candidates],
        "strategy_engines":{"trend_continuation":bool(bear_trend or bull_trend or bear_continuation or bull_continuation),
            "pullback":bool(bear_pullback or bull_pullback), "reversal":bool(classic_buy or classic_sell),
            "breakout":bool(breakout_side)},
        "engine_status":engine_status, "early_watch":early_watch, "pre_entry":pre_entry,
        "fast_opportunity":fast_opportunity,
        "m5_monitor": [
            {"time": str(idx), "high": float(row.high), "low": float(row.low), "close": float(row.close)}
            for idx, row in m5.tail(120).iterrows()
        ],
        "fast_trigger_time": str(signal_candle.name),
        "warnings":errors,
        "partial_pct":settings.get("partial_pct",50)
    }

def _empty_result(symbol, metas, errors, tf_info, checklist):
    return {"symbol":symbol,"status":"DATA INCOMPLETE — NO TRADE","side":"WAIT","reason":"Required market data is unavailable; no signal will be generated.",
            "entry":None,"sl":None,"tp1":None,"tp2":None,"atr":None,
            "market_order":None,"pending_order":None,"pre_entry":None,"early_watch":None,
            "fast_opportunity":{"status":"UNAVAILABLE","side":None,"reason":"Required market data is incomplete.","order_created":False},
            "timeframes":tf_info,"volume_profile":{"POC":None,"VAH":None,"VAL":None,"HVN":None},"multi_timeframe_volume_profile":{},
            "checklist":checklist,"stages":[{"name":n,"passed":False,"status":"FAIL","detail":"Required market data is incomplete"} for n in ["CONTEXT","NARRATIVE","EXECUTION","MANAGEMENT"]],"data_meta":metas,"source":"Unavailable","analysis_time":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "session":"N/A","zone":"N/A","fvg":None,"ob":None,"liquidity":{},"chart":None,"warnings":errors}



# ===================== USER INTERFACE HELPERS =====================

import streamlit as st
import plotly.graph_objects as go

def apply_theme():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Orbitron:wght@500;600;700;800&display=swap');
    .stApp {background:#07090d;color:#e8e8e8;}
    [data-testid="stSidebar"] {background:#0c1017;border-right:1px solid #292318;}
    .bp-header {padding:18px 22px;border:1px solid #4b3c1e;border-radius:14px;background:linear-gradient(110deg,#10131a,#17140d);margin-bottom:22px;}
    .bp-brand {font-family:Orbitron,sans-serif;font-weight:800;font-size:30px;letter-spacing:2px;color:#d6b45b;text-shadow:0 0 18px #8c6b2d66;}
    .bp-subtitle,.bp-muted {font-size:11px;letter-spacing:1.5px;color:#9b927f;margin-top:5px;}
    .bp-card {background:#10141c;border:1px solid #302b20;border-radius:12px;padding:15px;min-height:125px;}
    .bp-step {font-family:Orbitron;color:#d5b45b;font-size:22px;}
    .bp-card h4 {color:#e4c36e;margin:6px 0;}
    .bp-card span,.bp-card small {color:#aaa;line-height:1.5;}
    .bp-footer {text-align:center;color:#77705f;font-size:10px;letter-spacing:2px;padding:15px;}
    div[data-testid="stMetric"] {background:#10141c;border:1px solid #302b20;padding:10px;border-radius:10px;}
    div.stButton>button[kind="primary"] {background:#b18b3d;color:#08090b;border:0;font-weight:800;}
    h1,h2,h3 {letter-spacing:.3px;}
    </style>
    """, unsafe_allow_html=True)

def render_signal(r):
    color = "#4bc58a" if r["status"]=="CONFIRMED SETUP" else "#d9a441"
    st.markdown(f"""
    <div style="background:#10141c;border:1px solid {color};border-radius:14px;padding:18px;margin:10px 0;">
      <div style="color:#aaa;font-size:11px;letter-spacing:2px;">TRADE DECISION · {r['symbol']}</div>
      <div style="font-family:Orbitron;color:{color};font-size:25px;font-weight:700;margin:8px 0;">{r['status']} · {r['side']}</div>
      <div style="color:#c9c9c9;">{r['reason']}</div>
    </div>""", unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    for col, label, key in [(a,"ENTRY","entry"),(b,"STOP LOSS","sl"),(c,"TP1","tp1"),(d,"TP2","tp2")]:
        val = r.get(key)
        col.metric(label, f"{val:.5f}" if isinstance(val,(int,float)) else "—")
    x,y = st.columns(2)
    x.metric("SESSION", r.get("session","N/A"))
    y.metric("SETUP / GRADE", f"{r.get('setup_type', 'STRUCTURE + LIQUIDITY')} · {r.get('setup_grade', '—')}")

def render_stage(stage):
    passed = stage["passed"]
    status = stage.get("status", "PASS" if passed else "CHECK" if stage.get("warning") else "FAIL")
    color = "#4bc58a" if status == "PASS" else "#d9a441" if status == "PARTIAL" or stage.get("warning") else "#e05d5d"
    st.markdown(f"""<div class="bp-card" style="border-color:{color};">
      <div style="font-size:11px;color:#aaa;letter-spacing:1px;">{stage['name']}</div>
      <div style="font-size:18px;color:{color};font-weight:700;margin:8px 0;">{status}</div>
      <small>{stage['detail']}</small></div>""", unsafe_allow_html=True)

def render_market_chart(df):
    if df is None or df.empty:
        st.info("Chart unavailable: insufficient data.")
        return
    fig = go.Figure(data=[go.Candlestick(x=df.index, open=df.open, high=df.high, low=df.low, close=df.close, name="Price")])
    fig.update_layout(template="plotly_dark", height=460, margin=dict(l=10,r=10,t=20,b=10),
                      paper_bgcolor="#10141c",plot_bgcolor="#10141c",xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)



# ===================== MAIN STREAMLIT APPLICATION =====================

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv


load_dotenv()
st.set_page_config(page_title="BLACK PYRAMID", page_icon="▲", layout="wide", initial_sidebar_state="expanded")
apply_theme()

# ===================== CONTINUOUS SCANNER + OUTCOME TRACKER =====================

def _record_fast_result(scan_result, history, tracker):
    fast = scan_result.get("fast_opportunity") or {}
    if fast.get("status") != "CONFIRMED FAST SETUP":
        return
    trigger_time = scan_result.get("fast_trigger_time") or scan_result.get("analysis_time")
    key = f"{scan_result.get('symbol')}|{fast.get('side')}|{trigger_time}"
    if any(x.get("key") == key for x in tracker):
        return
    tracker.append({
        "key": key, "symbol": scan_result.get("symbol"), "side": fast.get("side"),
        "grade": fast.get("grade"), "setup_type": fast.get("setup_type"), "signal_time": trigger_time,
        "logged_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "entry": float(fast["entry"]), "sl": float(fast["sl"]),
        "tp1": float(fast["tp1"]), "tp2": float(fast["tp2"]),
        "status": "ACTIVE", "last_bar_time": trigger_time, "notes": "Closed M5 trigger; analytical only"
    })
    if len(tracker) > 500:
        del tracker[:-500]
    history.insert(0, {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "symbol": scan_result.get("symbol"), "side": fast.get("side"),
        "grade": fast.get("grade"), "setup_type": fast.get("setup_type"), "entry": float(fast["entry"]),
        "sl": float(fast["sl"]), "tp1": float(fast["tp1"]), "tp2": float(fast["tp2"]),
        "event": "NEW FAST SETUP"
    })
    del history[500:]


def _update_fast_tracker(scan_result, tracker, history):
    symbol = scan_result.get("symbol")
    bars = scan_result.get("m5_monitor") or []
    for trade in tracker:
        if trade.get("symbol") != symbol or trade.get("status") not in ("ACTIVE", "TP1 HIT"):
            continue
        side = trade.get("side")
        for bar in bars:
            bar_time = bar.get("time")
            if not bar_time or (trade.get("last_bar_time") and str(bar_time) <= str(trade["last_bar_time"])):
                continue
            high, low = float(bar["high"]), float(bar["low"])
            if side == "BUY":
                hit_sl = low <= trade["sl"]
                hit_tp1 = high >= trade["tp1"]
                hit_tp2 = high >= trade["tp2"]
            else:
                hit_sl = high >= trade["sl"]
                hit_tp1 = low <= trade["tp1"]
                hit_tp2 = low <= trade["tp2"]
            # If SL and target are both inside one 5m candle, OHLC cannot reveal sequence.
            if trade["status"] == "ACTIVE" and hit_sl and (hit_tp1 or hit_tp2):
                trade["status"] = "AMBIGUOUS · SL & TP IN SAME CANDLE"
                trade["notes"] = "Intrabar order unknown from OHLC; counted separately, not as a win."
            elif trade["status"] == "ACTIVE" and hit_sl:
                trade["status"] = "SL HIT"
                trade["notes"] = "Stop level reached on a completed/observed M5 candle."
            elif trade["status"] == "ACTIVE" and hit_tp2:
                trade["status"] = "TP2 HIT"
                trade["notes"] = "TP1 and TP2 levels reached."
            elif trade["status"] == "ACTIVE" and hit_tp1:
                trade["status"] = "TP1 HIT"
                trade["notes"] = "First target reached; tracking continues for TP2 or SL."
            elif trade["status"] == "TP1 HIT" and hit_sl and hit_tp2:
                trade["status"] = "AMBIGUOUS · TP2 & SL IN SAME CANDLE"
                trade["notes"] = "Intrabar order unknown after TP1; review separately."
            elif trade["status"] == "TP1 HIT" and hit_sl:
                trade["status"] = "TP1 HIT → SL"
                trade["notes"] = "TP1 was reached before a later stop touch."
            elif trade["status"] == "TP1 HIT" and hit_tp2:
                trade["status"] = "TP2 HIT"
                trade["notes"] = "Second target reached after TP1."
            trade["last_bar_time"] = bar_time
            if trade["status"] not in ("ACTIVE", "TP1 HIT"):
                history.insert(0, {
                    "time": str(bar_time), "symbol": trade["symbol"], "side": side,
                    "grade": trade.get("grade"), "entry": trade["entry"], "sl": trade["sl"],
                    "tp1": trade["tp1"], "tp2": trade["tp2"], "event": trade["status"]
                })
                break


def _run_continuous_market_scan(hub, settings, symbols=None):
    symbols = symbols or list(MARKETS.keys())
    tracker = st.session_state.fast_trade_tracker
    history = st.session_state.opportunity_history
    errors, qualified, fast_count, diagnostics = [], [], 0, []
    # Keep the auto-refresh fragment's element tree stable. Transient
    # st.empty()/st.progress() nodes repeatedly mounted and removed here,
    # which can trigger React removeChild errors during fragment reruns.
    for index, scan_symbol in enumerate(symbols, start=1):
        try:
            scan_result = analyze_market(scan_symbol, MARKETS[scan_symbol], hub, settings)
            _update_fast_tracker(scan_result, tracker, history)
            _record_fast_result(scan_result, history, tracker)
            fast = scan_result.get("fast_opportunity") or {}
            diagnostics.append({
                "Symbol": scan_symbol,
                "Decision": scan_result.get("status", "UNKNOWN"),
                "HTF grade": scan_result.get("htf_grade", "—"),
                "Setup grade": scan_result.get("setup_grade", "—"),
                "H4": (scan_result.get("timeframes", {}).get("H4", {}) or {}).get("bias", "—"),
                "H1": (scan_result.get("timeframes", {}).get("H1", {}) or {}).get("bias", "—"),
                "M15": (scan_result.get("timeframes", {}).get("M15", {}) or {}).get("bias", "—"),
                "M5": (scan_result.get("timeframes", {}).get("M5", {}) or {}).get("bias", "—"),
                "Fast tracker": fast.get("status", "—"),
                "Reason": scan_result.get("reason", "—")
            })
            if fast.get("status") == "CONFIRMED FAST SETUP":
                fast_count += 1
            market_plan = scan_result.get("market_order")
            pending_plan = scan_result.get("pending_order")
            if market_plan and market_plan.get("side") in ("BUY", "SELL"):
                item = dict(scan_result); item["scan_order"] = market_plan
                item["order_kind"] = "MARKET"; item["side"] = market_plan["side"]
                qualified.append(item)
            elif pending_plan and pending_plan.get("side") in ("BUY", "SELL"):
                item = dict(scan_result); item["scan_order"] = pending_plan
                item["order_kind"] = "PENDING STOP"; item["side"] = pending_plan["side"]
                qualified.append(item)
        except Exception as exc:
            errors.append(f"{scan_symbol}: {str(exc)[:160]}")
    scan_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    st.session_state.qualified_trade_scan = {
        "results": qualified, "diagnostics": diagnostics, "errors": errors, "scanned": len(symbols), "time": scan_time
    }
    st.session_state.last_continuous_scan = scan_time
    st.session_state.last_scan_fast_count = fast_count


@st.fragment(run_every=300)
def _continuous_scan_fragment():
    if st.session_state.get("continuous_scan_enabled", False):
        last = st.session_state.get("last_continuous_scan")
        # Fragment starts immediately, then repeats on its 5-minute schedule.
        with st.container(border=True):
            st.markdown("#### CONTINUOUS MARKET SCANNER")
            st.caption("Automatic scan is active · all supported symbols · every 5 minutes while this app session stays active.")
            _run_continuous_market_scan(st.session_state.data_hub, st.session_state.settings)


if "settings" not in st.session_state:
    st.session_state.settings = DEFAULT_SETTINGS.copy()
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "qualified_trade_scan" not in st.session_state:
    st.session_state.qualified_trade_scan = None
if "data_hub" not in st.session_state:
    st.session_state.data_hub = MarketDataHub()
if "continuous_scan_enabled" not in st.session_state:
    st.session_state.continuous_scan_enabled = False
if "fast_trade_tracker" not in st.session_state:
    st.session_state.fast_trade_tracker = []
if "opportunity_history" not in st.session_state:
    st.session_state.opportunity_history = []
if "last_continuous_scan" not in st.session_state:
    st.session_state.last_continuous_scan = None
if "last_scan_fast_count" not in st.session_state:
    st.session_state.last_scan_fast_count = 0

st.markdown("""
<div class="bp-header">
  <div class="bp-brand">▲ BLACK PYRAMID</div>
  <div class="bp-subtitle">INSTITUTIONAL MARKET INTELLIGENCE · SMC · VOLUME PROFILE · PRICE ACTION · INSTITUTIONAL FLOW</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## CONTROL CENTER")
    asset_class = st.selectbox("Market", ["Forex", "Gold", "Crypto"], index=0)
    symbols = [s for s, meta in MARKETS.items() if meta["class"] == asset_class]
    symbol = st.selectbox("Trading pair", symbols, index=0)
    st.caption(MARKETS[symbol]["description"])
    st.divider()
    st.markdown("### EXECUTION SETTINGS")
    st.session_state.settings["session_filter"] = st.toggle("Session filter (Forex/Gold)", value=st.session_state.settings["session_filter"])
    st.session_state.settings["partial_pct"] = st.slider("TP1 partial close (%)", 10, 90, int(st.session_state.settings["partial_pct"]), 5)
    st.divider()
    run = st.button("▶ RUN FULL ANALYSIS", type="primary", use_container_width=True)
    scan = st.button("🔎 SCAN QUALIFIED TRADES", use_container_width=True)
    check = st.button("CHECK DATA CONNECTIONS", use_container_width=True)
    st.divider()
    st.markdown("### CONTINUOUS MONITORING")
    st.session_state.continuous_scan_enabled = st.toggle(
        "Enable automatic market scanner", value=st.session_state.continuous_scan_enabled,
        help="Scans all supported symbols every 5 minutes while the app session remains active."
    )
    st.caption("The scanner pauses when the app session is closed or suspended. No broker orders are sent.")
    st.caption("Full analysis runs on the selected symbol; manual/automatic scans check all supported markets.")

st.markdown("### MARKET OVERVIEW")
now_local = datetime.now(ZoneInfo("Africa/Cairo"))
c1, c2, c3, c4 = st.columns(4)
c1.metric("LOCAL TIME", now_local.strftime("%H:%M:%S"))
c2.metric("MARKET", asset_class.upper())
c3.metric("SELECTED SYMBOL", symbol)
c4.metric("ENGINE", "READY")


hub: MarketDataHub = st.session_state.data_hub

if check:
    with st.spinner("Testing configured market data providers..."):
        statuses = hub.check_connections(symbol)
    st.markdown("#### DATA SOURCE DIAGNOSTICS")
    for name, status in statuses.items():
        st.write(("🟢 " if status["ok"] else "🟠 ") + f"**{name}** — {status['message']}")

if run:
    with st.spinner(f"Collecting multi-timeframe data and analyzing {symbol}..."):
        result = analyze_market(symbol, MARKETS[symbol], hub, st.session_state.settings)
        st.session_state.last_analysis = result

if scan:
    with st.spinner("Scanning all supported markets and updating the opportunity tracker..."):
        _run_continuous_market_scan(hub, st.session_state.settings)

if st.session_state.continuous_scan_enabled:
    _continuous_scan_fragment()


# Market-wide qualified setups are kept visible until the next scan.
scan_state = st.session_state.qualified_trade_scan
if scan_state is not None:
    st.markdown("### QUALIFIED TRADING PAIRS")
    st.caption(
        f"Last scan: {scan_state['time']} · Markets scanned: {scan_state['scanned']} · "
        f"Qualified orders: {len(scan_state['results'])}"
    )
    diagnostics = scan_state.get("diagnostics", [])
    if diagnostics:
        grade_a = sum(1 for x in diagnostics if x.get("HTF grade") == "A")
        grade_b = sum(1 for x in diagnostics if x.get("HTF grade") == "B")
        grade_c = sum(1 for x in diagnostics if x.get("HTF grade") == "C")
        d1, d2, d3 = st.columns(3)
        d1.metric("HTF GRADE A · ALIGNED", grade_a)
        d2.metric("HTF GRADE B · PARTIAL", grade_b)
        d3.metric("HTF GRADE C · MIXED", grade_c)
        with st.expander("All-market engine diagnostics"):
            st.dataframe(pd.DataFrame(diagnostics), use_container_width=True, hide_index=True)
    if scan_state["results"]:
        scan_state["results"].sort(key=lambda x: (0 if x.get("order_kind") == "MARKET" else 1, -max([c.get("priority",0) for c in x.get("setup_candidates",[])] or [0])))
        for setup in scan_state["results"]:
            side_color = "#36c98f" if setup["side"] == "BUY" else "#ff6262"
            st.markdown(
                f'''<div class="bp-card" style="border-left:4px solid {side_color};margin-bottom:10px;">
                <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
                <strong style="font-size:18px;">{setup['symbol']}</strong>
                <strong style="color:{side_color};">{setup['side']} · {setup.get('order_kind','MARKET')}</strong></div>
                <small style="display:block;margin-top:6px;color:#d6b45b;">{setup.get('setup_type','STRUCTURE + LIQUIDITY')}</small>
                <div style="display:flex;gap:18px;flex-wrap:wrap;margin-top:10px;">
                <span>{'TRIGGER' if setup.get('order_kind') == 'PENDING STOP' else 'ENTRY'} <b>{setup['scan_order']['entry']:.5f}</b></span>
                <span>SL <b>{setup['scan_order']['sl']:.5f}</b></span>
                <span>TP1 <b>{setup['scan_order']['tp1']:.5f}</b></span>
                <span>TP2 <b>{setup['scan_order']['tp2']:.5f}</b></span></div>
                <small>{setup.get('analysis_time','')} · {setup.get('source','')}</small></div>''',
                unsafe_allow_html=True,
            )
    else:
        st.info("No pair has completed every mandatory entry condition. No trade is currently qualified.")
    if scan_state["errors"]:
        with st.expander("Scan data errors"):
            for error in scan_state["errors"]:
                st.caption(error)


# Fast opportunity journal and outcome monitor
st.markdown("### MISSED OPPORTUNITIES · FAST TRADE TRACKER")
st.caption(
    f"Last automatic scan: {st.session_state.last_continuous_scan or 'Not started'} · "
    f"Tracked setups: {len(st.session_state.fast_trade_tracker)} · "
    "Outcome checks use observed M5 candle high/low; same-candle SL/TP collisions are marked ambiguous."
)
if st.session_state.fast_trade_tracker:
    tracker_rows = []
    for t in reversed(st.session_state.fast_trade_tracker[-100:]):
        tracker_rows.append({
            "Symbol": t["symbol"], "Side": t["side"], "Setup type": t.get("setup_type"), "Grade": t.get("grade"),
            "Signal time": t["signal_time"], "Entry": t["entry"], "SL": t["sl"],
            "TP1": t["tp1"], "TP2": t["tp2"], "Outcome": t["status"]
        })
    st.dataframe(pd.DataFrame(tracker_rows), use_container_width=True, hide_index=True)
    active_count = sum(t["status"] in ("ACTIVE", "TP1 HIT") for t in st.session_state.fast_trade_tracker)
    tp2_count = sum(t["status"] == "TP2 HIT" for t in st.session_state.fast_trade_tracker)
    sl_count = sum(t["status"] == "SL HIT" for t in st.session_state.fast_trade_tracker)
    ambiguous_count = sum("AMBIGUOUS" in t["status"] for t in st.session_state.fast_trade_tracker)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ACTIVE / TP1", active_count)
    m2.metric("TP2 HIT", tp2_count)
    m3.metric("SL HIT", sl_count)
    m4.metric("AMBIGUOUS", ambiguous_count)
else:
    st.info("No fast setups have been logged yet. Enable the automatic scanner or run SCAN QUALIFIED TRADES.")
if st.session_state.opportunity_history:
    with st.expander("Opportunity event history"):
        st.dataframe(pd.DataFrame(st.session_state.opportunity_history[:200]), use_container_width=True, hide_index=True)
        csv_bytes = pd.DataFrame(st.session_state.opportunity_history).to_csv(index=False).encode("utf-8")
        st.download_button("Download opportunity history CSV", csv_bytes, "black_pyramid_opportunity_history.csv", "text/csv")

result = st.session_state.last_analysis
if result is not None and result.get("symbol") != symbol:
    result = None
if result is None:
    st.info("Select a market and press **RUN FULL ANALYSIS** to start the institutional workflow.")
    st.markdown("#### ANALYSIS WORKFLOW")
    cols = st.columns(4)
    for col, (n, title, desc) in zip(cols, [
        ("01", "CONTEXT", "D1/H4 bias · sessions · liquidity draw"),
        ("02", "NARRATIVE", "Premium/Discount · sweeps · OB/FVG · Volume Profile"),
        ("03", "EXECUTION", "H1 scenario · M15 setup · M5 confirmation"),
        ("04", "TRADE PLAN", "Entry · structural invalidation · liquidity targets"),
    ]):
        with col:
            st.markdown(f'<div class="bp-card"><div class="bp-step">{n}</div><h4>{title}</h4><span>{desc}</span></div>', unsafe_allow_html=True)
else:
    st.markdown("---")
    render_signal(result)
    st.markdown("### EXECUTION ORDERS · MARKET + PENDING")
    market_plan = result.get("market_order")
    pending_plan = result.get("pending_order")
    order_cols = st.columns(2)
    with order_cols[0]:
        if market_plan:
            color = "#36c98f" if market_plan["side"] == "BUY" else "#ff6262"
            st.markdown(f"""<div class="bp-card" style="border-left:4px solid {color};">
            <b style="color:{color};">{market_plan['side']} · MARKET ORDER</b><br>
            <small>Immediate entry plan · confirmed conditions</small><hr>
            ENTRY <b>{market_plan['entry']:.5f}</b><br>SL <b>{market_plan['sl']:.5f}</b><br>
            TP1 <b>{market_plan['tp1']:.5f}</b><br>TP2 <b>{market_plan['tp2']:.5f}</b></div>""", unsafe_allow_html=True)
        else:
            st.info("No confirmed market order. The engine will not force an immediate entry.")
    with order_cols[1]:
        if pending_plan:
            color = "#36c98f" if pending_plan["side"] == "BUY" else "#ff6262"
            st.markdown(f"""<div class="bp-card" style="border-left:4px solid {color};">
            <b style="color:{color};">{pending_plan['side']} · PENDING STOP</b><br>
            <small>WAITING FOR TRIGGER · conditional order</small><hr>
            TRIGGER <b>{pending_plan['entry']:.5f}</b><br>SL <b>{pending_plan['sl']:.5f}</b><br>
            TP1 <b>{pending_plan['tp1']:.5f}</b><br>TP2 <b>{pending_plan['tp2']:.5f}</b><br>
            <small>{pending_plan['cancel_if']}</small></div>""", unsafe_allow_html=True)
        else:
            st.info("No pending STOP plan: a fresh directional breakout, aligned M5 structure, valid invalidation and external target must all be present.")
    st.caption("These are analytical order plans only. No broker order is placed automatically.")
    st.markdown("### STRATEGY ENGINE STATUS")
    engine_details = result.get("engine_status", {})
    engine_cols = st.columns(4)
    for col, (engine_key, engine_label) in zip(engine_cols, [
        ("trend_continuation", "TREND CONTINUATION"), ("pullback", "PULLBACK"),
        ("reversal", "SWEEP REVERSAL"), ("breakout", "BREAKOUT")
    ]):
        detail = engine_details.get(engine_key, {})
        engine_status_text = detail.get("status", "NO SETUP")
        status_color = "#4bc58a" if engine_status_text == "CONFIRMED" else "#d9a441" if engine_status_text == "EARLY WATCH" else "#e05d5d"
        col.markdown(
            f'<div class="bp-card" style="border-color:{status_color};min-height:150px;">'
            f'<div style="font-size:11px;color:#aaa;letter-spacing:1px;">{engine_label}</div>'
            f'<div style="font-size:16px;color:{status_color};font-weight:800;margin:8px 0;">{engine_status_text}</div>'
            f'<div style="font-size:12px;color:#d6b45b;">{detail.get("side","—")}</div>'
            f'<small>{detail.get("reason","No diagnostic available")}</small></div>',
            unsafe_allow_html=True)
    early = result.get("early_watch")
    pre_entry = result.get("pre_entry")
    if early:
        st.markdown("### EARLY OPPORTUNITY WATCH")
        st.warning(f"{early.get('side','')} · {early.get('engine','').replace('_',' ').upper()} — {early.get('reason','')}. {early.get('activation','')}")
    if pre_entry:
        st.markdown("### PRE-ENTRY SETUP")
        pre_status = pre_entry.get("status", "WAITING FOR PRE-ENTRY")
        pre_color = "#d9a441" if pre_status == "PRE-ENTRY SETUP" else "#8b96a8"
        pre_cols = st.columns([1.2, 2.8])
        with pre_cols[0]:
            st.markdown(f'<div class="bp-card" style="border-color:{pre_color};"><div style="font-size:11px;color:#aaa;letter-spacing:1px;">{pre_entry.get("side","—")} · {pre_entry.get("poi_type") or "POI NOT READY"}</div><div style="font-size:18px;color:{pre_color};font-weight:800;margin:8px 0;">{pre_status}</div><small>Planning stage only · no order created</small></div>', unsafe_allow_html=True)
        with pre_cols[1]:
            if pre_entry.get("zone_low") is not None and pre_entry.get("zone_high") is not None:
                invalidation_text = f'{pre_entry["stop_invalidation"]:.5f}' if pre_entry.get("stop_invalidation") is not None else 'Not valid from current price'
                target_text = f'{pre_entry["target_reference"]:.5f}' if pre_entry.get("target_reference") is not None else 'Not identified'
                st.markdown(f'<div class="bp-card"><b>POI RETEST ZONE</b><br>{pre_entry["zone_low"]:.5f} – {pre_entry["zone_high"]:.5f}<hr><b>Preliminary invalidation:</b> {invalidation_text}<br><b>External target reference:</b> {target_text}<br><small>{pre_entry.get("reason", "")}</small></div>', unsafe_allow_html=True)
            else:
                st.info(pre_entry.get("reason", "Pre-entry conditions are not ready."))
        st.info(pre_entry.get("activation", ""))
        if pre_entry.get("location_caution"):
            st.warning("LOCATION CAUTION: price is in an unfavorable premium/discount location for this direction. Wait for the POI retest; do not chase the current price.")
    fast = result.get("fast_opportunity") or {}
    st.markdown("### FAST OPPORTUNITIES · M5 SCALP")
    fast_status = fast.get("status", "UNAVAILABLE")
    fast_color = "#36c98f" if fast_status == "CONFIRMED FAST SETUP" else "#d9a441" if fast_status.startswith("WAITING") else "#8b96a8"
    fast_side = fast.get("side") or "—"
    fast_cols = st.columns([1.1, 2.9])
    with fast_cols[0]:
        st.markdown(f'<div class="bp-card" style="border-color:{fast_color};"><div style="font-size:11px;color:#aaa;letter-spacing:1px;">{fast_side} · M5 SCALP</div><div style="font-size:17px;color:{fast_color};font-weight:800;margin:8px 0;">{fast_status}</div><small>{fast.get("timeframe", "M5 trigger · M15 context")}</small></div>', unsafe_allow_html=True)
    with fast_cols[1]:
        if fast_status == "CONFIRMED FAST SETUP":
            st.markdown(f'<div class="bp-card"><b>TYPE</b> {fast.get("setup_type", "—")} &nbsp; <b>GRADE</b> {fast.get("grade", "—")} &nbsp; <b>ENTRY</b> {fast["entry"]:.5f} &nbsp; <b>SL</b> {fast["sl"]:.5f}<br><b>TP1</b> {fast["tp1"]:.5f} &nbsp; <b>TP2</b> {fast["tp2"]:.5f}<br><b>CURRENT</b> {fast.get("current_price", float("nan")):.5f} &nbsp; <b>ENTRY GAP</b> {fast.get("distance_atr", float("nan")):.2f} ATR<br><small>Planned reward/risk: 1:{fast.get("rr", 1.5):.1f} · {fast.get("htf_context", "")} · Closed-candle trigger · No order is sent</small></div>', unsafe_allow_html=True)
            st.caption(fast.get("reason", ""))
        else:
            st.info(fast.get("reason", "No fast opportunity currently meets the conditions."))
    st.caption("Workflow: H4/H1 direction · M30 Volume Profile (POC/VAH/VAL) · M15 setup confirmation · M5 execution confirmation. VP is confluence, not a hard entry gate. Counter-trend reversals retain stricter confirmation. Analytical only; no broker orders are sent.")
    st.markdown("### SOP STAGE MONITOR")
    stages = st.columns(4)
    for col, stage in zip(stages, result["stages"]):
        with col:
            render_stage(stage)
    st.markdown("### MULTI-TIMEFRAME STRUCTURE")
    tf_cols = st.columns(5)
    for col, tf in zip(tf_cols, ["D1", "H4", "H1", "M15", "M5"]):
        info = result["timeframes"].get(tf, {})
        with col:
            st.markdown(f'<div class="bp-card"><div class="bp-muted">{tf}</div><h3>{info.get("bias","N/A")}</h3><div>{info.get("structure","No data")}</div><small>{info.get("detail","")}</small></div>', unsafe_allow_html=True)
    st.markdown("### PRICE ACTION & VOLUME PROFILE · M30")
    chart_col, profile_col = st.columns([2.2, 1])
    with chart_col:
        render_market_chart(result.get("chart"))
    with profile_col:
        vp = result.get("volume_profile", {})
        st.markdown('<div class="bp-card"><h4>VOLUME PROFILE · M30</h4>', unsafe_allow_html=True)
        for key in ["POC", "VAH", "VAL", "HVN"]:
            val = vp.get(key)
            st.metric(key, f"{val:.5f}" if isinstance(val, (float, int)) else "Unavailable")
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("### MULTI-TIMEFRAME VOLUME PROFILE · H4 / H1 / M15 / M5")
    st.caption("كل فريم له Volume Profile مستقل محسوب من شموعه وحجمه الخاص. POC = أعلى منطقة تداول بالحجم، VAH/VAL = حدود منطقة القيمة، HVN = عقدة حجم مرتفع. الحساب تقريبي من حجم الشموع وليس بيانات Level-2 أو Tick-by-Tick.")
    mtvp = result.get("multi_timeframe_volume_profile", {})
    vp_cols = st.columns(4)
    for col, vp_tf in zip(vp_cols, ["H4", "H1", "M15", "M5"]):
        item = mtvp.get(vp_tf, {})
        with col:
            if item.get("POC") is None:
                st.markdown(f'<div class="bp-card"><div class="bp-muted">{vp_tf} VOLUME PROFILE</div><h4>UNAVAILABLE</h4><small>حجم التداول غير متاح أو غير كافٍ لهذا الفريم.</small></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="bp-card"><div class="bp-muted">{vp_tf} VOLUME PROFILE</div><h4>{item.get("location", "N/A")}</h4><small>{item.get("bars", 0)} candles · Value Area {item.get("coverage", 0):.0%}</small></div>', unsafe_allow_html=True)
                st.metric("POC", f'{item["POC"]:.5f}')
                st.metric("VAH / VAL", f'{item["VAH"]:.5f} / {item["VAL"]:.5f}')
                st.metric("HVN", f'{item["HVN"]:.5f}')
                if item.get("current_price") is not None:
                    st.caption(f'Price: {item["current_price"]:.5f} · POC distance: {item.get("poc_distance_pct", 0):+.2f}%')
    st.caption("ملاحظة: في أسواق الفوركس قد يكون الحجم Tick Volume حسب مزود البيانات. هذه المستويات للمقارنة والسياق، ولا تنشئ دخولًا أو تمنع صفقة بمفردها.")
    st.markdown("### SOP CHECKLIST")
    st.caption("PASS = all checks passed · PARTIAL = some checks passed or an informational dependency is unavailable · FAIL = mandatory checks are missing")
    for item in result.get("checklist", []):
        icon = "🟢" if item["passed"] else "🟠" if item.get("warning") else "🔴"
        st.write(f"{icon} **{item['name']}** — {item['detail']}")
    st.markdown("### DATA INTEGRITY")
    st.write(f"**Analysis time:** {result.get('analysis_time','N/A')} · **Primary source:** {result.get('source','N/A')}")
    for tf, meta in result.get("data_meta", {}).items():
        st.caption(f"{tf}: {meta.get('source','N/A')} · {meta.get('rows',0)} candles · last candle {meta.get('last_time','N/A')}")
    if result.get("warnings"):
        st.warning(" | ".join(result["warnings"]))
    st.caption("Educational decision-support software. Signals are conditional scenarios, not guaranteed outcomes or financial advice.")

st.markdown("---")
st.markdown('<div class="bp-footer">BLACK PYRAMID · BUILD 1.7.2 · GRADED STRATEGY ENGINES · MULTI-TF VOLUME PROFILE · H4/H1 BIAS · M15/M5 CONFIRMATION</div>', unsafe_allow_html=True)
