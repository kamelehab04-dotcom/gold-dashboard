from __future__ import annotations
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from bp.config import TIMEFRAMES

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
    x = df.tail(lookback).copy()
    if x.empty or float(x.volume.fillna(0).sum()) <= 0:
        return {"POC":None,"VAH":None,"VAL":None,"HVN":None}
    typical = (x.high+x.low+x.close)/3
    bins = min( forty := 40, max(12, int(np.sqrt(len(x))*4)))
    edges = np.linspace(float(x.low.min()), float(x.high.max()), bins+1)
    vol, _ = np.histogram(typical, bins=edges, weights=x.volume.fillna(0))
    centers = (edges[:-1]+edges[1:])/2
    if vol.sum() <= 0: return {"POC":None,"VAH":None,"VAL":None,"HVN":None}
    idx = int(np.argmax(vol))
    # 70% value area, expanding from POC to adjacent largest node.
    left = right = idx
    target = vol.sum()*0.70
    accumulated = vol[idx]
    while accumulated < target and (left > 0 or right < len(vol)-1):
        lv = vol[left-1] if left > 0 else -1
        rv = vol[right+1] if right < len(vol)-1 else -1
        if rv > lv and right < len(vol)-1:
            right += 1; accumulated += vol[right]
        elif left > 0:
            left -= 1; accumulated += vol[left]
        else: break
    return {"POC":float(centers[idx]),"VAH":float(edges[right+1]),"VAL":float(edges[left]),"HVN":float(centers[idx])}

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

    d1, h4, h1, m15, m5 = [frames[t] for t in required]
    d1b, h4b, h1b = tf_info["D1"]["bias"], tf_info["H4"]["bias"], tf_info["H1"]["bias"]
    directional = "BULLISH" if d1b == h4b == "BULLISH" else "BEARISH" if d1b == h4b == "BEARISH" else "MIXED"
    add("HTF alignment", directional != "MIXED", f"D1={d1b}; H4={h4b}; H1={h1b}")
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
    add("Volume Profile", vp_ok, f"POC={vp['POC']:.5f}; VAH={vp['VAH']:.5f}; VAL={vp['VAL']:.5f}" if vp_ok else "Volume unavailable; VP cannot be calculated", warning=True)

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
    add("MSS / CHoCH", bull_mss or bear_mss, "Bullish structure shift" if bull_mss else "Bearish structure shift" if bear_mss else "No valid displacement break")
    # Candle confirmation: engulfing or strong rejection wick/body ratio.
    prev, cur = m5.iloc[-2], m5.iloc[-1]
    bull_engulf = cur.close>cur.open and prev.close<prev.open and cur.close>=prev.open and cur.open<=prev.close
    bear_engulf = cur.close<cur.open and prev.close>prev.open and cur.close<=prev.open and cur.open>=prev.close
    add("M5 candle confirmation", bull_engulf or bear_engulf, "Bullish engulfing" if bull_engulf else "Bearish engulfing" if bear_engulf else "No qualifying engulfing candle")

    side = None
    if directional=="BULLISH" and zone=="DISCOUNT" and sweep_bull and bull_mss and bull_engulf:
        side="BUY"
    elif directional=="BEARISH" and zone=="PREMIUM" and sweep_bear and bear_mss and bear_engulf:
        side="SELL"
    # Stops beyond latest local extreme plus ATR safety buffer.
    atr_series = _atr(m5, settings.get("atr_period",14))
    atr = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else None
    entry, sl, tp1, tp2, rr = price, None, None, None, None
    if side and atr and atr>0:
        recent = m5.tail(24)
        buffer = atr*0.20
        sl = float(recent.low.min()-buffer) if side=="BUY" else float(recent.high.max()+buffer)
        risk = abs(entry-sl)
        if risk > 0:
            tp1 = entry + risk*(1 if side=="BUY" else -1)
            # Liquidity target is preferred only if it extends beyond 2R; otherwise use 2R mechanical target.
            liquidity_target = h4_liq["BSL"] if side=="BUY" else h4_liq["SSL"]
            mechanical = entry + risk*settings.get("min_rr",2.0)*(1 if side=="BUY" else -1)
            if liquidity_target and ((liquidity_target-entry)* (1 if side=="BUY" else -1)) >= risk*settings.get("min_rr",2.0):
                tp2 = float(liquidity_target)
            else:
                tp2 = float(mechanical)
            rr = abs(tp2-entry)/risk
    add("ATR / stop integrity", atr is not None and atr>0, f"ATR={atr:.5f}" if atr else "ATR unavailable; stop cannot be validated")
    add("Risk / reward", rr is not None and rr >= settings.get("min_rr",2.0), f"Projected R:R = 1:{rr:.2f}" if rr else "No executable setup")
    # Fundamental and news are deliberately reported unavailable unless a real provider is configured.
    add("Economic news filter", False, "No economic-calendar API configured; manually verify high-impact news", warning=True)
    add("Fundamental context", False, "Live rates/bonds/news feed not configured; no fundamental confirmation claimed", warning=True)

    passed_hard = directional in ["BULLISH","BEARISH"] and side is not None and rr is not None and rr >= settings.get("min_rr",2.0) and session_ok
    status = "CONFIRMED SETUP" if passed_hard else "WAIT / NO TRADE"
    reason = "All mandatory technical execution conditions passed" if passed_hard else "At least one mandatory technical condition is missing or conflicting"
    if side is None: side = "WAIT"
    risk_amount = settings.get("account_balance",0)*settings.get("risk_pct",1)/100
    risk_distance = abs(entry-sl) if sl is not None else None
    # Position size in units for linear quote-USD instruments; broker contract sizing differs.
    units = risk_amount/risk_distance if risk_distance and risk_distance>0 else None
    chart = m15.tail(120)
    source_names = sorted(set(m.get("source","") for m in metas.values() if m.get("source") not in ["","Unavailable"]))
    return {
        "symbol":symbol,"status":status,"side":side,"reason":reason,"entry":entry if side!="WAIT" else None,
        "sl":sl,"tp1":tp1,"tp2":tp2,"rr":rr,"atr":atr,"risk_amount":risk_amount,"position_units_est":units,
        "timeframes":tf_info,"volume_profile":vp,"checklist":checklist,"data_meta":metas,
        "source":", ".join(source_names) if source_names else "Unavailable","analysis_time":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "session":session,"zone":zone,"fvg":fvg,"ob":ob,"liquidity":h4_liq,"chart":chart,
        "warnings":errors + (["Economic calendar not connected: check high-impact events manually."] if True else []),
        "partial_pct":settings.get("partial_pct",50)
    }

def _empty_result(symbol, metas, errors, tf_info, checklist):
    return {"symbol":symbol,"status":"DATA INCOMPLETE — NO TRADE","side":"WAIT","reason":"Required market data is unavailable; no signal will be generated.",
            "entry":None,"sl":None,"tp1":None,"tp2":None,"rr":None,"atr":None,"risk_amount":None,"position_units_est":None,
            "timeframes":tf_info,"volume_profile":{"POC":None,"VAH":None,"VAL":None,"HVN":None},
            "checklist":checklist,"data_meta":metas,"source":"Unavailable","analysis_time":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "session":"N/A","zone":"N/A","fvg":None,"ob":None,"liquidity":{},"chart":None,"warnings":errors}
