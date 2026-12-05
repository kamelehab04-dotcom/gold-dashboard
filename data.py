from __future__ import annotations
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
            from bp.config import MARKETS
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
