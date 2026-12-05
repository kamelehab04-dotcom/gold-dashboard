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
        cfg = {"D1": ("1d", "2y"), "H4": ("1h", "730d"), "H1": ("1h", "730d"), "M15": ("15m", "60d"), "M5": ("5m", "60d")}[tf]
        raw = yf.download(market["yahoo"], period=cfg[1], interval=cfg[0], auto_adjust=False, progress=False, threads=False)
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns={c: str(c).lower() for c in raw.columns})
        out = self._normalize(raw)
        if out is not None and tf == "H4":
            out = out.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
        return out

    def _binance(self, market, tf):
        import ccxt
        exchange = ccxt.binance({"enableRateLimit": True})
        symbol = market.get("binance")
        if not symbol:
            return None
        timeframe = {"D1":"1d","H4":"4h","H1":"1h","M15":"15m","M5":"5m"}[tf]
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
        interval = {"D1":"1day","H4":"4h","H1":"1h","M15":"15min","M5":"5min"}[tf]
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
    empty = {"POC":None,"VAH":None,"VAL":None,"HVN":None,"coverage":0}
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
            "coverage":float(accumulated/total)}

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
    for tf in ["D1","H4","H1","M15","M5"]:
        if tf in frames:
            b, s, d = _structure(frames[tf])
            tf_info[tf] = {"bias":b,"structure":s,"detail":d}
        else:
            tf_info[tf] = {"bias":"UNAVAILABLE","structure":"NO DATA","detail":"Provider returned insufficient candles"}
    checklist = []
    def add(name, passed, detail, warning=False):
        checklist.append({"name":name,"passed":bool(passed),"detail":detail,"warning":warning})
    required = ["D1","H4","H1","M15","M5"]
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
    d1b, h4b, h1b = tf_info["D1"]["bias"], tf_info["H4"]["bias"], tf_info["H1"]["bias"]
    # H4/H1 define the active higher-timeframe narrative; D1 is contextual.
    directional = "BULLISH" if h4b == h1b == "BULLISH" else "BEARISH" if h4b == h1b == "BEARISH" else "MIXED"
    d1_conflict = d1b not in (directional, "NEUTRAL") if directional != "MIXED" else False
    add("HTF alignment", directional != "MIXED", f"H4={h4b}; H1={h1b}; D1={d1b} (context only)", warning=(directional != "MIXED" and d1_conflict))
    price = float(m5.close.iloc[-1])
    h4_liq = _liquidity(h4)
    m15_liq = _liquidity(m15)
    sweep_bull = m15_liq["bullish_sweep"] or _liquidity(m5)["bullish_sweep"]
    sweep_bear = m15_liq["bearish_sweep"] or _liquidity(m5)["bearish_sweep"]
    add("Liquidity sweep", sweep_bull or sweep_bear, "Bullish sweep detected" if sweep_bull else "Bearish sweep detected" if sweep_bear else "No confirmed sweep on M15/M5")
    fvg, ob = _fvg_ob(h1)
    add("Institutional POI", bool(fvg or ob), f"FVG: {fvg['type'] if fvg else 'N/A'}; OB: {ob['type'] if ob else 'N/A'}")
    vp = _volume_profile(h1, settings.get("vp_lookback",150))
    vp_ok = vp["POC"] is not None
    add("Volume Profile", vp_ok, f"POC={vp['POC']:.5f}; VAH={vp['VAH']:.5f}; VAL={vp['VAL']:.5f}; value area={vp.get('coverage',0):.0%}" if vp_ok else "Volume unavailable; VP cannot be calculated", warning=True)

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
    prev, cur = m5.iloc[-2], m5.iloc[-1]
    bull_engulf = cur.close>cur.open and prev.close<prev.open and cur.close>=prev.open and cur.open<=prev.close
    bear_engulf = cur.close<cur.open and prev.close>prev.open and cur.close<=prev.open and cur.open>=prev.close
    add("M5 candle confirmation", bull_engulf or bear_engulf, "Bullish engulfing" if bull_engulf else "Bearish engulfing" if bear_engulf else "No qualifying engulfing candle")

    # Two valid entry paths: classic sweep/reversal, or early trend-continuation
    # after a recent BOS with displacement and a controlled distance from the break.
    signal_candle = m5.iloc[-2]  # last closed M5 candle
    candle_range = max(float(signal_candle.high - signal_candle.low), 1e-12)
    body_ratio = abs(float(signal_candle.close - signal_candle.open)) / candle_range
    close_near_low = (float(signal_candle.close) - float(signal_candle.low)) / candle_range <= 0.28
    close_near_high = (float(signal_candle.high) - float(signal_candle.close)) / candle_range <= 0.28
    bearish_displacement = signal_candle.close < signal_candle.open and body_ratio >= 0.55 and close_near_low
    bullish_displacement = signal_candle.close > signal_candle.open and body_ratio >= 0.55 and close_near_high
    atr_probe = _atr(m5, settings.get("atr_period",14))
    atr_probe_value = float(atr_probe.iloc[-2]) if len(atr_probe) > 1 and pd.notna(atr_probe.iloc[-2]) else None
    max_chase_atr = float(settings.get("max_chase_atr", 1.25))
    bear_distance = abs(price - bear_break_level) if bear_break_level is not None else None
    bull_distance = abs(price - bull_break_level) if bull_break_level is not None else None
    bear_continuation = bool(
        directional == "BEARISH" and recent_bear_break and bearish_displacement
        and atr_probe_value and bear_distance is not None
        and price < bear_break_level and bear_distance <= atr_probe_value * max_chase_atr
    )
    bull_continuation = bool(
        directional == "BULLISH" and recent_bull_break and bullish_displacement
        and atr_probe_value and bull_distance is not None
        and price > bull_break_level and bull_distance <= atr_probe_value * max_chase_atr
    )

    # Multi-setup engine: each setup has its own evidence path; a sweep is not
    # mandatory for trend continuation, pullback, or breakout opportunities.
    m15_bull_break, m15_bull_level = recent_break(m15, "BUY", bars=3, window=12)
    m15_bear_break, m15_bear_level = recent_break(m15, "SELL", bars=3, window=12)
    bull_pullback_zone = next((z for z in (fvg, ob) if z and z.get("type", "").startswith("BULLISH")), None)
    bear_pullback_zone = next((z for z in (fvg, ob) if z and z.get("type", "").startswith("BEARISH")), None)
    in_bull_poi = bool(bull_pullback_zone and bull_pullback_zone["low"] <= price <= bull_pullback_zone["high"])
    in_bear_poi = bool(bear_pullback_zone and bear_pullback_zone["low"] <= price <= bear_pullback_zone["high"])
    bull_pullback = bool(directional == "BULLISH" and in_bull_poi and signal_candle.close > signal_candle.open and close_near_high)
    bear_pullback = bool(directional == "BEARISH" and in_bear_poi and signal_candle.close < signal_candle.open and close_near_low)

    classic_buy = directional=="BULLISH" and zone=="DISCOUNT" and sweep_bull and bull_mss and (bull_engulf or bullish_displacement)
    classic_sell = directional=="BEARISH" and zone=="PREMIUM" and sweep_bear and bear_mss and (bear_engulf or bearish_displacement)
    side = None
    setup_type = "NONE"
    setup_candidates = []
    if classic_buy: setup_candidates.append(("BUY", "SWEEP REVERSAL", 5))
    if classic_sell: setup_candidates.append(("SELL", "SWEEP REVERSAL", 5))
    if bull_continuation: setup_candidates.append(("BUY", "TREND CONTINUATION · M5 BOS", 4))
    if bear_continuation: setup_candidates.append(("SELL", "TREND CONTINUATION · M5 BOS", 4))
    if bull_pullback: setup_candidates.append(("BUY", "PULLBACK · BULLISH POI RETEST", 4))
    if bear_pullback: setup_candidates.append(("SELL", "PULLBACK · BEARISH POI RETEST", 4))
    if not setup_candidates and directional == "BEARISH" and m15_bear_break and bearish_displacement and atr_probe_value and price < m15_bear_level and abs(price-m15_bear_level) <= atr_probe_value * max_chase_atr:
        setup_candidates.append(("SELL", "TREND CONTINUATION · M15 BOS", 3))
    if not setup_candidates and directional == "BULLISH" and m15_bull_break and bullish_displacement and atr_probe_value and price > m15_bull_level and abs(price-m15_bull_level) <= atr_probe_value * max_chase_atr:
        setup_candidates.append(("BUY", "TREND CONTINUATION · M15 BOS", 3))
    if setup_candidates:
        side, setup_type, _ = sorted(setup_candidates, key=lambda x: x[2], reverse=True)[0]
    # Lower-timeframe opposition is treated as a reversal watch, never an automatic countertrend entry.
    ltf_biases = [tf_info["M15"]["bias"], tf_info["M5"]["bias"]]
    reversal_watch = directional in ("BULLISH", "BEARISH") and any(b not in (directional, "NEUTRAL") for b in ltf_biases)
    # A confirmed recent BOS continuation is allowed to resolve a lagging LTF bias conflict.
    ltf_conflict_resolved = (side == "SELL" and bear_continuation) or (side == "BUY" and bull_continuation)
    reversal_watch = reversal_watch and not ltf_conflict_resolved
    ltf_aligned = all(b == directional for b in ltf_biases) if directional in ("BULLISH", "BEARISH") else False
    ltf_neutral = any(b == "NEUTRAL" for b in ltf_biases)
    ltf_detail = (f"{setup_type}: closed-candle structure + displacement" if ltf_conflict_resolved
                  else f"M15/M5 align with {directional}" if ltf_aligned
                  else f"Partial alignment: M15={ltf_biases[0]}, M5={ltf_biases[1]}" if ltf_neutral and not reversal_watch
                  else f"Countertrend conflict: M15={ltf_biases[0]}, M5={ltf_biases[1]}")
    add("LTF reversal / continuation", not reversal_watch and (ltf_aligned or ltf_conflict_resolved), ltf_detail, warning=(ltf_neutral and not reversal_watch and not ltf_conflict_resolved))
    vp_location = "UNAVAILABLE"
    if vp_ok:
        vp_location = "ABOVE VAH" if price > vp["VAH"] else "BELOW VAL" if price < vp["VAL"] else "INSIDE VALUE AREA"
    add("Volume Profile location", vp_ok, f"Current price is {vp_location}" if vp_ok else "No usable volume profile", warning=not vp_ok)
    # Stops beyond latest local extreme plus ATR safety buffer.
    atr_series = _atr(m5, settings.get("atr_period",14))
    atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else None
    entry, sl, tp1, tp2 = price, None, None, None
    if side and atr and atr>0:
        recent = m5.tail(24)
        buffer = atr*0.20
        sl = float(recent.low.min()-buffer) if side=="BUY" else float(recent.high.max()+buffer)
        # Targets are taken directly from market structure and liquidity.
        liquidity_target = h4_liq["BSL"] if side=="BUY" else h4_liq["SSL"]
        direction_sign = 1 if side=="BUY" else -1
        if liquidity_target is not None and (float(liquidity_target)-entry)*direction_sign > 0:
            tp2 = float(liquidity_target)
            tp1 = entry + (tp2-entry)*0.5
    add("ATR / stop integrity", atr is not None and atr>0, f"ATR={atr:.5f}" if atr else "ATR unavailable; stop cannot be validated")
    add("Liquidity target", tp2 is not None, "Structural liquidity target identified" if tp2 is not None else "No valid external liquidity target identified")

    passed_hard = directional in ["BULLISH","BEARISH"] and side is not None and sl is not None and tp2 is not None and session_ok and not reversal_watch and (ltf_aligned or ltf_conflict_resolved)
    status = "CONFIRMED SETUP" if passed_hard else "WAIT / NO TRADE"
    reason = "All mandatory technical execution conditions passed" if passed_hard else "At least one mandatory technical condition is missing or conflicting"

    # Dual execution plans: immediate MARKET plan only for a fully confirmed setup;
    # conditional STOP plan for a fresh BOS + displacement when no market entry qualifies.
    market_order = None
    if passed_hard:
        market_order = {"type":"MARKET", "side":side, "entry":float(entry), "sl":float(sl),
                        "tp1":float(tp1), "tp2":float(tp2), "status":"READY",
                        "reason":"All mandatory execution checks passed"}

    pending_order = None
    pending_side = "BUY" if directional == "BULLISH" else "SELL" if directional == "BEARISH" else None
    pending_break = (recent_bull_break or m15_bull_break) if pending_side == "BUY" else (recent_bear_break or m15_bear_break) if pending_side == "SELL" else False
    pending_displacement = bullish_displacement if pending_side == "BUY" else bearish_displacement if pending_side == "SELL" else False
    if (market_order is None and pending_side and pending_break and pending_displacement
            and atr_probe_value and atr_probe_value > 0 and session_ok and not reversal_watch):
        # Conditional trigger beyond the last closed M5 candle; never an auto-executed order.
        trigger_buffer = max(atr_probe_value * 0.05, float(market.get("pip", 0.0001)) * 2)
        trigger = float(signal_candle.high + trigger_buffer) if pending_side == "BUY" else float(signal_candle.low - trigger_buffer)
        pending_sl = float(m5.tail(24).low.min() - atr_probe_value * 0.20) if pending_side == "BUY" else float(m5.tail(24).high.max() + atr_probe_value * 0.20)
        target = h4_liq.get("BSL") if pending_side == "BUY" else h4_liq.get("SSL")
        sign = 1 if pending_side == "BUY" else -1
        if target is not None and (float(target) - trigger) * sign > 0 and (trigger - pending_sl) * sign > 0:
            pending_tp2 = float(target)
            pending_tp1 = trigger + (pending_tp2 - trigger) * 0.5
            pending_order = {"type":"PENDING STOP", "side":pending_side, "entry":trigger,
                             "sl":pending_sl, "tp1":pending_tp1, "tp2":pending_tp2,
                             "status":"WAITING FOR TRIGGER",
                             "cancel_if":"Cancel if price invalidates the BOS before activation",
                             "reason":"Fresh closed-candle BOS + displacement; trigger required"}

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
        "symbol":symbol,"status":status,"side":side,"reason":reason,"entry":entry if side!="WAIT" else None,
        "sl":sl,"tp1":tp1,"tp2":tp2,"atr":atr,
        "market_order":market_order,"pending_order":pending_order,
        "timeframes":tf_info,"volume_profile":vp,"checklist":checklist,"stages":stages,"data_meta":metas,
        "source":", ".join(source_names) if source_names else "Unavailable","analysis_time":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "session":session,"zone":zone,"fvg":fvg,"ob":ob,"liquidity":h4_liq,"chart":chart,"setup_type":setup_type,"setup_candidates":[{"side":x[0],"setup":x[1],"priority":x[2]} for x in setup_candidates],
        "warnings":errors,
        "partial_pct":settings.get("partial_pct",50)
    }

def _empty_result(symbol, metas, errors, tf_info, checklist):
    return {"symbol":symbol,"status":"DATA INCOMPLETE — NO TRADE","side":"WAIT","reason":"Required market data is unavailable; no signal will be generated.",
            "entry":None,"sl":None,"tp1":None,"tp2":None,"atr":None,
            "market_order":None,"pending_order":None,
            "timeframes":tf_info,"volume_profile":{"POC":None,"VAH":None,"VAL":None,"HVN":None},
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
    y.metric("SETUP", "STRUCTURE + LIQUIDITY")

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

if "settings" not in st.session_state:
    st.session_state.settings = DEFAULT_SETTINGS.copy()
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "qualified_trade_scan" not in st.session_state:
    st.session_state.qualified_trade_scan = None
if "data_hub" not in st.session_state:
    st.session_state.data_hub = MarketDataHub()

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
    st.caption("Full analysis runs on the selected symbol; the scan checks every supported market. No automatic order execution.")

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
    scan_symbols = list(MARKETS.keys())
    qualified = []
    scan_errors = []
    progress = st.progress(0, text="Starting market-wide scan...")
    status_line = st.empty()
    for index, scan_symbol in enumerate(scan_symbols, start=1):
        status_line.caption(f"Scanning {scan_symbol} ({index}/{len(scan_symbols)})")
        try:
            scan_result = analyze_market(
                scan_symbol, MARKETS[scan_symbol], hub, st.session_state.settings
            )
            # Show both fully confirmed market plans and valid conditional pending plans.
            market_plan = scan_result.get("market_order")
            pending_plan = scan_result.get("pending_order")
            if market_plan and market_plan.get("side") in ("BUY", "SELL"):
                item = dict(scan_result)
                item["scan_order"] = market_plan
                item["order_kind"] = "MARKET"
                item["side"] = market_plan["side"]
                qualified.append(item)
            elif pending_plan and pending_plan.get("side") in ("BUY", "SELL"):
                item = dict(scan_result)
                item["scan_order"] = pending_plan
                item["order_kind"] = "PENDING STOP"
                item["side"] = pending_plan["side"]
                qualified.append(item)
        except Exception as exc:
            scan_errors.append(f"{scan_symbol}: {str(exc)[:160]}")
        progress.progress(index / len(scan_symbols), text=f"Scanned {index}/{len(scan_symbols)} markets")
    progress.empty()
    status_line.empty()
    st.session_state.qualified_trade_scan = {
        "results": qualified,
        "errors": scan_errors,
        "scanned": len(scan_symbols),
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

# Market-wide qualified setups are kept visible until the next scan.
scan_state = st.session_state.qualified_trade_scan
if scan_state is not None:
    st.markdown("### QUALIFIED TRADING PAIRS")
    st.caption(
        f"Last scan: {scan_state['time']} · Markets scanned: {scan_state['scanned']} · "
        f"Qualified orders: {len(scan_state['results'])}"
    )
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
            st.info("No valid pending trigger currently. Waiting for a fresh BOS + displacement + liquidity target.")
    st.caption("These are analytical order plans only. No broker order is placed automatically.")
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
    st.markdown("### PRICE ACTION & VOLUME PROFILE")
    chart_col, profile_col = st.columns([2.2, 1])
    with chart_col:
        render_market_chart(result.get("chart"))
    with profile_col:
        vp = result.get("volume_profile", {})
        st.markdown('<div class="bp-card"><h4>VOLUME PROFILE</h4>', unsafe_allow_html=True)
        for key in ["POC", "VAH", "VAL", "HVN"]:
            val = vp.get(key)
            st.metric(key, f"{val:.5f}" if isinstance(val, (float, int)) else "Unavailable")
        st.markdown("</div>", unsafe_allow_html=True)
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
st.markdown('<div class="bp-footer">BLACK PYRAMID · BUILD 1.0.0 · DATA-DRIVEN · NO TRADE IS A VALID DECISION</div>', unsafe_allow_html=True)
