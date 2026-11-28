"""
Offline check of mt5bridge.get_drl_observation without a MetaTrader terminal.

Feeds the bridge real HistData M5 bars (true UTC) shifted into broker server time
(UTC+3, like a typical EEST server), through a mocked `mt5` module, including a
still-forming bar at position 0. Asserts that:
- the broker offset is auto-detected as +3h,
- the observation is built from the last COMPLETED M15 bar, with correct-UTC session features,
- the market part of the observation equals the same features computed directly from the UTC data.

Usage (from repo root):  python -m tools.bridge_offline_check
"""
import types

import numpy as np
import pandas as pd

import mt5bridge as br
from features import compute_m15_features, MARKET_FEATURE_COLUMNS

OFFSET_H = 3


def main():
    df = pd.read_csv("data/xauusd_m5_histdata.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    # Pick a moment just after an M15 open in EU summer: "now" = 2025-07-16 13:15:20 UTC.
    now_utc = pd.Timestamp("2025-07-16 13:15:20", tz="UTC")
    hist = df[df["timestamp"] < now_utc.floor("5min")].tail(1500)      # completed M5 bars
    forming = pd.DataFrame([{"timestamp": now_utc.floor("5min"), "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1}])
    allbars = pd.concat([hist, forming])
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    server_epoch = ((allbars["timestamp"] - epoch) // pd.Timedelta("1s") + OFFSET_H * 3600).to_numpy()
    rec = np.zeros(len(allbars), dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
                                        ("close", "f8"), ("tick_volume", "i8")])
    rec["time"] = server_epoch
    for c in ["open", "high", "low", "close"]:
        rec[c] = allbars[c].to_numpy()
    rec["tick_volume"] = allbars["volume"].to_numpy()
    rates_newest_first = rec[::-1]

    def copy_rates_from_pos(symbol, tf, pos, count):
        sel = rates_newest_first[pos:pos + count]
        return sel[::-1]  # MT5 returns oldest-first

    fake = types.SimpleNamespace(
        TIMEFRAME_M5=5, POSITION_TYPE_BUY=0, POSITION_TYPE_SELL=1,
        copy_rates_from_pos=copy_rates_from_pos,
        symbol_info_tick=lambda s: types.SimpleNamespace(time=int(now_utc.timestamp()) + OFFSET_H * 3600),
        account_info=lambda: types.SimpleNamespace(balance=10000.0, equity=10000.0),
        positions_get=lambda **k: (),
    )
    br.mt5 = fake
    real_time = br.time.time
    br.time.time = lambda: now_utc.timestamp()
    try:
        obs, pos = br.get_drl_observation()
    finally:
        br.time.time = real_time

    assert br._detected_offset_s == OFFSET_H * 3600, br._detected_offset_s
    # Expected: training pipeline on the true-UTC completed bars.
    exp = compute_m15_features(hist[["timestamp", "open", "high", "low", "close", "volume"]].copy())
    exp = exp[exp["timestamp"] + pd.Timedelta(minutes=10) <= hist["timestamp"].max()]
    last = exp.iloc[-1]
    assert last["timestamp"] == pd.Timestamp("2025-07-16 13:00", tz="UTC"), last["timestamp"]
    h = exp[MARKET_FEATURE_COLUMNS].tail(200).to_numpy(np.float32)
    rng = h.max(0) - h.min(0)
    rng[rng == 0] = 1e-8
    scaled = np.clip((h[-1] - h.min(0)) / rng * 2 - 1, -1, 1)
    n = len(MARKET_FEATURE_COLUMNS)
    assert obs.shape == (n + 5,), obs.shape
    assert np.allclose(obs[:n], scaled, atol=1e-6), (obs[:n], scaled)
    assert np.isclose(obs[-2], last["session_sin"]) and np.isclose(obs[-1], last["session_cos"])
    print(f"OK: offset +{OFFSET_H}h detected, last completed M15 bar {last['timestamp']}, "
          f"obs shape {obs.shape}, market features and session encoding match the UTC training pipeline.")


if __name__ == "__main__":
    main()
