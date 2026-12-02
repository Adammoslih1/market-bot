"""Check all markets once; print only NEW signals from the last closed 15m candles (not already reported)."""
import json, os, warnings, logging
warnings.filterwarnings("ignore"); logging.disable(logging.CRITICAL)
import xauusd_alert as x

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reported.json")
try: seen = set(json.load(open(STATE)))
except Exception: seen = set()

new = []
for name, t in x.SYMBOLS.items():
    try:
        df = x.prepare(x.fetch("15m", "5d", t), x.fetch("60m", "60d", t))
        last = len(df) - 2
        live = float(df.Close.iloc[-1])
        for i in range(last, last - 2, -1):  # last 2 closed candles (covers 15m gaps / data delay)
            s = x.signal_at(df, i, name)
            if s:
                key = f"{name}|{s['time']}"
                a = df.iloc[i + 1:]
                b = s["side"] == "BUY"
                sl_hit = (a.Low <= s["sl"]).any() if b else (a.High >= s["sl"]).any()
                if key not in seen and not sl_hit:
                    seen.add(key); s["live"] = round(live, x.decimals(name)); new.append(s)
                break
    except Exception as e:
        print(f"{name}: error {str(e)[:60]}")

json.dump(sorted(seen), open(STATE, "w"))
if new:
    for s in new:
        msg = x.format_msg(s) + f"\nPrice now: {s['live']}"
        print(msg + "\n")
        if x.TOKEN and x.CHAT_ID:
            x.send(msg)
else:
    print("NO NEW SIGNALS")
