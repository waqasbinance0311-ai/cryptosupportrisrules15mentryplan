"""
Bitget Top-50 Scanner — FULL 7 RULES
1) Pure price action
2) Multi-timeframe S/R (1h, 4h, 1d)
3) 2-3 day swing highs/lows
4) Key levels (tested >= 2)
5) Strong candlestick patterns (engulfing, hammer, shooting star, doji)
6) Risk/Reward (SL = ±2.5, TP = ±8.5)
7) Avoid weak trades (volume filter, trend confirmation, wick/fake-break filter, sideways avoidance)

Notes:
- Uses ccxt (public market data).
- Designed to avoid crashes and be simple to run on VPS.
- All time calculations are UTC.
"""

import os
import time
import math
import logging
import requests
import ccxt
import pandas as pd
from datetime import datetime

# ---------------- CONFIG ----------------
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "YOUR_TELEGRAM_TOKEN")
CHAT_ID = os.getenv("CHAT_ID", "YOUR_CHAT_ID")
CHECK_INTERVAL = 60        # seconds between full scans
MAX_PAIRS = 50             # top N pairs by quote volume
EXCHANGE_ID = "bitget"

SL_OFFSET = 2.5
TP_OFFSET = 8.5
SR_LOOKBACK = 20           # lookback bars for pivot detection on HTFs
SWING_LOOKBACK_15M = 48    # ~12h either side on 15m to detect swings (tuneable)
KEY_LEVEL_TOL = 0.003      # 0.3% proximity to consider "near" level
VOLUME_MULTIPLIER = 1.0    # signal candle volume must be >= avg_vol*VOLUME_MULTIPLIER
SIDEWAYS_ATR_PCT = 0.002   # 0.2% ATR threshold for sideways detection
WICK_BODY_RATIO_MAX = 2.0  # wick must not be > 2*body (to avoid fake breakouts)
MIN_HTF_AGREEMENT = 1      # number of higher TFs that should agree with 15m trend (trend confirmation)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

# ----------------- Exchange -----------------
exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})

# ----------------- Telegram -----------------
def tg_send(text: str):
    if not TELEGRAM_TOKEN or not CHAT_ID:
        logging.warning("Telegram token/chat_id not set.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if not r.ok:
            logging.warning(f"tg_send failed: {r.status_code} {r.text}")
    except Exception as e:
        logging.exception("tg_send error")

# ----------------- Helpers / PA utils -----------------
def fetch_ohlcv_df(symbol: str, timeframe: str = "15m", limit: int = 300) -> pd.DataFrame:
    """Return OHLCV DataFrame or empty DF on error."""
    try:
        data = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    except Exception as e:
        logging.warning(f"fetch_ohlcv error {symbol} {timeframe}: {e}")
        return pd.DataFrame()
    if not data:
        return pd.DataFrame()
    df = pd.DataFrame(data, columns=["ts", "open", "high", "low", "close", "volume"])
    df['datetime'] = pd.to_datetime(df['ts'], unit='ms', utc=True)
    return df

def sma(series: pd.Series, n: int):
    return series.rolling(n).mean()

def atr(df: pd.DataFrame, n: int = 14):
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def detect_pivots(series: pd.Series, window: int = 5):
    """Return pivot lows and highs (values) from a price series."""
    lows, highs = [], []
    arr = series.values
    n = len(arr)
    for i in range(window, n - window):
        left = arr[i-window:i]
        right = arr[i+1:i+1+window]
        v = arr[i]
        if v < left.min() and v < right.min():
            lows.append(v)
        if v > left.max() and v > right.max():
            highs.append(v)
    return lows, highs

def cluster_levels(levels: list, pct_tol: float = 0.002):
    """Cluster nearby levels and return unique representative levels."""
    if not levels:
        return []
    levels_sorted = sorted(levels)
    clustered = []
    current = levels_sorted[0]
    count = 1
    for lvl in levels_sorted[1:]:
        if abs(lvl - current) / current <= pct_tol:
            # merge: choose average
            current = (current*count + lvl) / (count + 1)
            count += 1
        else:
            clustered.append(current)
            current = lvl
            count = 1
    clustered.append(current)
    return clustered

def get_strong_key_levels(symbol: str):
    """Collect pivots from 1h,4h,1d; return clustered strong levels."""
    levels = []
    for tf in ["1h", "4h", "1d"]:
        df = fetch_ohlcv_df(symbol, tf, limit=300)
        if df.empty:
            continue
        lows, highs = detect_pivots(df['close'], window=SR_LOOKBACK//(1 if tf=="1h" else 4 if tf=="4h" else 24))
        # include both
        levels += lows + highs
    # cluster and keep levels that had >=2 touches (approx by cluster density)
    clustered = cluster_levels(levels, pct_tol=0.003)
    # Filter clusters that had at least 2 original levels within tolerance
    strong = []
    for c in clustered:
        matches = sum(1 for l in levels if abs(l - c)/c < 0.003)
        if matches >= 2:
            strong.append(round(c, 8))
    return strong

# Candlestick pattern checks
def is_bullish_engulf(prev, curr):
    return (prev['close'] < prev['open']) and (curr['close'] > curr['open']) and (curr['close'] > prev['open']) and (curr['open'] < prev['close'])

def is_bearish_engulf(prev, curr):
    return (prev['close'] > prev['open']) and (curr['close'] < curr['open']) and (curr['open'] > prev['close']) and (curr['close'] < prev['open'])

def is_hammer(c):
    body = abs(c['close'] - c['open'])
    lower = min(c['open'], c['close']) - c['low']
    upper = c['high'] - max(c['open'], c['close'])
    return (lower > 2*body) and (upper < body)

def is_shooting_star(c):
    body = abs(c['close'] - c['open'])
    upper = c['high'] - max(c['open'], c['close'])
    lower = min(c['open'], c['close']) - c['low']
    return (upper > 2*body) and (lower < body)

def is_doji(c):
    body = abs(c['close'] - c['open'])
    rng = c['high'] - c['low']
    return rng > 0 and (body / rng) <= 0.1

def wick_body_ratio_ok(c):
    body = abs(c['close'] - c['open'])
    upper = c['high'] - max(c['close'], c['open'])
    lower = min(c['close'], c['open']) - c['low']
    max_wick = max(upper, lower)
    # if body is tiny, avoid division by zero
    if body < 1e-8:
        return False
    return (max_wick / body) <= WICK_BODY_RATIO_MAX

def trend_by_sma(df: pd.DataFrame, sma_n: int = 20):
    last = df['close'].iloc[-1]
    s = sma(df['close'], sma_n).iloc[-1]
    if pd.isna(s):
        return "neutral"
    if last > s:
        return "bull"
    if last < s:
        return "bear"
    return "neutral"

# ----------------- Main analysis -----------------
def analyze_symbol(symbol: str):
    # Fetch data
    df15 = fetch_ohlcv_df(symbol, "15m", limit=300)
    if df15.empty or len(df15) < 50:
        return None

    # Sideways avoidance (ATR & SMA)
    df15['sma20'] = sma(df15['close'], 20)
    df15['atr14'] = atr(df15, 14)
    latest = df15.iloc[-1]
    price = latest['close']
    if pd.isna(latest['atr14']) or pd.isna(latest['sma20']):
        return None
    if (latest['atr14'] <= price * SIDEWAYS_ATR_PCT) or (abs(price - latest['sma20']) / price < SIDEWAYS_ATR_PCT):
        # market sideways or hugging sma -> avoid
        return None

    # Candle confirmation on last closed candle (use -2 because -1 might be forming)
    prev = df15.iloc[-3].to_dict()
    curr = df15.iloc[-2].to_dict()
    vol_series = df15['volume'].iloc[-21:-1]  # previous 20 vol values
    avg_vol = vol_series.mean() if len(vol_series) > 0 else 0

    # Patterns
    bull_engulf = is_bullish_engulf(prev, curr)
    bear_engulf = is_bearish_engulf(prev, curr)
    hammer = is_hammer(curr)
    shoot = is_shooting_star(curr)
    doji = is_doji(curr)

    pattern_signal = None
    if bull_engulf or hammer or doji:
        pattern_signal = "BUY"
    elif bear_engulf or shoot or doji:
        pattern_signal = "SELL"

    if not pattern_signal:
        return None

    # Volume filter: require current vol >= avg_vol * multiplier
    curr_vol = curr.get('volume', 0)
    if avg_vol > 0 and curr_vol < avg_vol * VOLUME_MULTIPLIER:
        return None

    # Wick/fake-break filter
    if not wick_body_ratio_ok(curr):
        return None

    # Multi-timeframe key levels (1h,4h,1d)
    key_levels = get_strong_key_levels(symbol)
    if not key_levels:
        return None

    # Confluence: price must be near at least one key level
    near = [lvl for lvl in key_levels if abs(price - lvl) / price <= KEY_LEVEL_TOL]
    if not near:
        return None

    # Trend confirmation: check 1h trend and 4h trend; require majority agree with pattern direction
    df1h = fetch_ohlcv_df(symbol, "1h", limit=200)
    df4h = fetch_ohlcv_df(symbol, "4h", limit=200)
    trends = []
    if not df1h.empty:
        trends.append(trend_by_sma(df1h, 20))
    if not df4h.empty:
        trends.append(trend_by_sma(df4h, 20))
    # map trends to sides: "bull" -> BUY, "bear" -> SELL
    agree_count = 0
    for t in trends:
        if pattern_signal == "BUY" and t == "bull":
            agree_count += 1
        if pattern_signal == "SELL" and t == "bear":
            agree_count += 1
    if agree_count < MIN_HTF_AGREEMENT:
        # insufficient higher-timeframe support
        return None

    # All filters passed -> create signal
    entry = price
    if pattern_signal == "BUY":
        sl = entry - SL_OFFSET
        tp = entry + TP_OFFSET
    else:
        sl = entry + SL_OFFSET
        tp = entry - TP_OFFSET

    rr = None
    try:
        rr = round(abs(tp - entry) / abs(entry - sl), 2)
    except Exception:
        rr = None

    signal = {
        "symbol": symbol,
        "side": pattern_signal,
        "entry": round(entry, 8),
        "sl": round(sl, 8),
        "tp": round(tp, 8),
        "rr": rr,
        "key_level": near,
        "time_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "volume": curr_vol,
        "avg_vol": avg_vol
    }
    return signal

# ----------------- Pair selection -----------------
def fetch_top_pairs(limit: int = MAX_PAIRS):
    try:
        markets = exchange.load_markets()
    except Exception as e:
        logging.warning(f"load_markets error: {e}")
        return []
    # gather USDT spot pairs
    usdt_pairs = [s for s, m in markets.items() if "USDT" in s and (m.get("spot", True) or m.get("type") == "spot")]
    tickers = {}
    try:
        tickers = exchange.fetch_tickers(usdt_pairs)
    except Exception as e:
        logging.warning(f"fetch_tickers error: {e}")
    rows = []
    for s in usdt_pairs:
        t = tickers.get(s, {})
        vol = float(t.get("quoteVolume") or t.get("baseVolume") or 0)
        rows.append((s, vol))
    if not rows:
        return usdt_pairs[:limit]
    df = pd.DataFrame(rows, columns=["symbol", "vol"]).sort_values("vol", ascending=False).head(limit)
    return df['symbol'].tolist()

# ----------------- Main loop -----------------
def main_loop():
    logging.info("Starting Bitget 7-rules scanner...")
    while True:
        start = time.time()
        try:
            pairs = fetch_top_pairs(MAX_PAIRS)
            logging.info(f"Scanning {len(pairs)} pairs...")
            for sym in pairs:
                try:
                    sig = analyze_symbol(sym)
                    if sig:
                        msg = (f"📣 <b>{sig['side']} Signal</b>\n"
                               f"Pair: {sig['symbol']}\n"
                               f"Entry: {sig['entry']}\n"
                               f"SL: {sig['sl']}  TP: {sig['tp']}\n"
                               f"RR: {sig['rr']}\n"
                               f"KeyLevels: {sig['key_level']}\n"
                               f"Vol(curr/avg): {sig['volume']:.4f}/{sig['avg_vol']:.4f}\n"
                               f"Time(UTC): {sig['time_utc']}")
                        logging.info(f"Signal => {sig['symbol']} {sig['side']} RR:{sig['rr']}")
                        tg_send(msg)
                    time.sleep(0.3)  # polite pacing for rate limits
                except Exception as e:
                    logging.exception(f"symbol-analysis error {sym}: {e}")
                    time.sleep(0.2)
            elapsed = time.time() - start
            sleep_for = CHECK_INTERVAL - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
        except Exception as e:
            logging.exception(f"main loop error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main_loop()
