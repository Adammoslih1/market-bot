"""
Gold, forex, indices and commodities signal alert bot -> Telegram.

Strategy (rules, not a prediction):
  * Trend filter on 1H: price above EMA200 = only BUY, below = only SELL.
  * Entry on 15m closed candle:
      BUY  : EMA9 crosses above EMA21, RSI(14) between 50 and 70
      SELL : EMA9 crosses below EMA21, RSI(14) between 30 and 50
  * SL  = 1.5 x ATR(14) from entry
  * TP1 = 1R, TP2 = 2R (R = distance entry->SL)

Price source: Yahoo Finance gold futures (GC=F). It is very close to spot XAUUSD
but can differ by a few dollars from your broker -> use the SL/TP *distance*
and adjust to your broker price if needed.

Setup:
  pip install yfinance pandas requests
  set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID (see README.md)
  python xauusd_alert.py           # run forever
  python xauusd_alert.py --test    # send a test message and exit
  python xauusd_alert.py --backtest
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests
import yfinance as yf

# name shown in message -> Yahoo ticker
SYMBOLS = {
    "XAUUSD": "GC=F",
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "JPY=X",
    "USDCHF": "CHF=X", "AUDUSD": "AUDUSD=X", "USDCAD": "CAD=X", "NZDUSD": "NZDUSD=X",
    "EURJPY": "EURJPY=X", "GBPJPY": "GBPJPY=X", "EURGBP": "EURGBP=X",
    "AUDJPY": "AUDJPY=X", "EURAUD": "EURAUD=X", "GBPAUD": "GBPAUD=X",
    # indices (futures, trade almost 24h)
    "US30": "YM=F", "US500": "ES=F", "NAS100": "NQ=F", "GER40": "^GDAXI", "UK100": "^FTSE", "JP225": "NIY=F",
    # commodities
    "XAGUSD": "SI=F", "WTI": "CL=F", "BRENT": "BZ=F", "NATGAS": "NG=F", "COPPER": "HG=F",
}
# (decimals, pip size) for non-forex markets
SPECS = {
    "XAUUSD": (2, 0.1), "XAGUSD": (3, 0.01), "WTI": (2, 0.01), "BRENT": (2, 0.01),
    "NATGAS": (3, 0.001), "COPPER": (4, 0.0005),
    "US30": (1, 1), "US500": (2, 1), "NAS100": (2, 1), "GER40": (1, 1), "UK100": (1, 1), "JP225": (0, 1),
}
TOKEN = os.getenv("TELEGRAM_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_signal.json")

ATR_SL_MULT = 1.5
TP1_R, TP2_R = 1.0, 2.0
CHECK_EVERY_SEC = 60


# ---------- indicators ----------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def decimals(name):
    return SPECS[name][0] if name in SPECS else 3 if "JPY" in name else 5


def pip(name):
    """pip for forex, point/tick for indices and commodities"""
    return SPECS[name][1] if name in SPECS else 0.01 if "JPY" in name else 0.0001


def fetch(interval, period, ticker="GC=F"):
    df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def prepare(m15, h1):
    df = m15.copy()
    df["ema9"], df["ema21"] = ema(df["Close"], 9), ema(df["Close"], 21)
    df["rsi"], df["atr"] = rsi(df["Close"]), atr(df)
    h = h1.copy()
    h["ema200"] = ema(h["Close"], 200)
    h["trend"] = (h["Close"] > h["ema200"]).map({True: "UP", False: "DOWN"})
    # use the last *closed* 1H trend available at each 15m bar (no look-ahead)
    trend = h["trend"].shift(1).reindex(df.index, method="ffill")
    df["trend"] = trend
    return df


def signal_at(df, i, name="XAUUSD"):
    """Return a signal dict for bar i (a closed bar) or None."""
    c, p = df.iloc[i], df.iloc[i - 1]
    cross_up = p["ema9"] <= p["ema21"] and c["ema9"] > c["ema21"]
    cross_dn = p["ema9"] >= p["ema21"] and c["ema9"] < c["ema21"]
    side = None
    if cross_up and c["trend"] == "UP" and 50 < c["rsi"] < 70:
        side = "BUY"
    elif cross_dn and c["trend"] == "DOWN" and 30 < c["rsi"] < 50:
        side = "SELL"
    if not side:
        return None
    entry = float(c["Close"])
    risk = ATR_SL_MULT * float(c["atr"])
    sgn = 1 if side == "BUY" else -1
    d = decimals(name)
    return {
        "symbol": name,
        "time": str(df.index[i]),
        "side": side,
        "entry": round(entry, d),
        "sl": round(entry - sgn * risk, d),
        "tp1": round(entry + sgn * risk * TP1_R, d),
        "tp2": round(entry + sgn * risk * TP2_R, d),
        "rsi": round(float(c["rsi"]), 1),
        "sl_pips": round(risk / pip(name), 1),
    }


# ---------- telegram ----------
def send(text):
    try:
        _send(text)
    except Exception as e:
        print("send error:", e)


def _send(text):
    if not TOKEN or not CHAT_ID:
        print("[no Telegram configured] " + text)
        return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    print("Telegram:", "ok" if r.ok else r.text[:200])


def format_msg(s):
    icon = "🟢" if s["side"] == "BUY" else "🔴"
    return (f"{icon} {s['symbol']} {s['side']}\n"
            f"Entry: {s['entry']}\n"
            f"SL:    {s['sl']}  ({s['sl_pips']} pips/pts)\n"
            f"TP1:   {s['tp1']}\n"
            f"TP2:   {s['tp2']}\n"
            f"RSI {s['rsi']} | 15m candle {s['time']}\n"
            f"⚠️ Not financial advice. Risk max 1% per trade.")


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st):
    with open(STATE_FILE, "w") as f:
        json.dump(st, f)


# ---------- modes ----------
def scan(state):
    for name, ticker in SYMBOLS.items():
        try:
            df = prepare(fetch("15m", "5d", ticker), fetch("60m", "60d", ticker))
            s = signal_at(df, len(df) - 2, name)  # last CLOSED candle
            if s and state.get(name) != s["time"]:
                send(format_msg(s))
                state[name] = s["time"]
                save_state(state)
                print(datetime.now(timezone.utc), "SIGNAL", s)
        except Exception as e:
            print(name, "error:", e)


def run():
    send(f"✅ Alert bot started. Watching {len(SYMBOLS)} markets on 15m.")
    state = load_state()
    while True:
        scan(state)
        print(datetime.now(timezone.utc), "scan done")
        time.sleep(CHECK_EVERY_SEC)


def backtest(name="XAUUSD"):
    """Simple check on last ~60 days of 15m data. SL/TP2 hit, SL checked first (pessimistic)."""
    t = SYMBOLS[name]
    df = prepare(fetch("15m", "60d", t), fetch("60m", "730d", t))
    trades = []
    i = 30
    while i < len(df) - 1:
        s = signal_at(df, i, name)
        if not s:
            i += 1
            continue
        res = None
        for j in range(i + 1, len(df)):
            hi, lo = df["High"].iloc[j], df["Low"].iloc[j]
            if s["side"] == "BUY":
                if lo <= s["sl"]: res = -1; break
                if hi >= s["tp2"]: res = TP2_R; break
            else:
                if hi >= s["sl"]: res = -1; break
                if lo <= s["tp2"]: res = TP2_R; break
        if res is None:
            break
        trades.append(res)
        i = j + 1
    n = len(trades)
    if not n:
        print("no trades"); return
    wins = sum(1 for t in trades if t > 0)
    print(f"{name:7} Trades: {n} | Wins: {wins} ({wins/n:.0%}) | Total: {sum(trades):+.1f}R "
          f"| Avg: {sum(trades)/n:+.2f}R per trade (TP2=2R, SL=-1R)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        send("🔔 Test message from XAUUSD alert bot. It works!")
    elif "--backtest" in sys.argv:
        for n in SYMBOLS:
            backtest(n)
    else:
        run()
