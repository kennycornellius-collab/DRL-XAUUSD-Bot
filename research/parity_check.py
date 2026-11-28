"""
Proves research/backtest.py (delay=1) reproduces the real XAUEnv accounting: replays the
same per-row target positions through XAUEnv + xau.rollout_week, exactly the way
run_wfo_pipeline drives it (fresh env per week, balance/peak carried), and asserts the
weekly PnL, equity curve and trade list match.

Usage (from repo root):  python -m research.parity_check [--weeks 40]
"""
import argparse

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

from xau import XAUEnv, prepare_data, rollout_week
from research.backtest import split_weeks, simulate_week, _apply_deadzone, INITIAL_BALANCE


def env_replay(df, target, weeks, split, start_peak=INITIAL_BALANCE):
    bal, peak = INITIAL_BALANCE, start_peak
    pnls, trades = [], []
    for w in weeks:
        s, e = split.row_ranges[w]
        w_df = df.iloc[s:e].copy()
        tgt = target[s:e]
        env = DummyVecEnv([lambda: XAUEnv(w_df, initial_balance=bal, initial_peak_balance=peak)])
        step = {"k": 0}

        def predict(obs):
            a = np.array([[tgt[step["k"]]]], dtype=np.float32)
            step["k"] += 1
            return a

        r = rollout_week(env, predict, w)
        pnls.append(r["ep_pnl"])
        trades.extend(r["trades"])
        bal += r["ep_pnl"]
        peak = r["last_info"]["peak_balance"]
    return pnls, trades


def bt_replay(df, target, weeks, split, start_peak=INITIAL_BALANCE):
    close = df["close"].to_numpy()
    bal, peak = INITIAL_BALANCE, start_peak
    pnls, trades = [], []
    for w in weeks:
        s, e = split.row_ranges[w]
        r = simulate_week(close[s:e], target[s:e], bal, peak, w, delay=1)
        pnls.append(r["ep_pnl"])
        trades.extend(r["trades"])
        bal, peak = r["balance"], r["peak"]
    return pnls, trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=40)
    args = ap.parse_args()

    df = prepare_data("data/data.csv")
    split = split_weeks(df)
    weeks = split.walk_forward_weeks[: args.weeks]
    rng = np.random.default_rng(0)
    n = len(df)

    # float32 because the env receives float32 actions; the backtester must agree on them.
    def f32(x):
        return np.asarray(x, dtype=np.float32).astype(np.float64)

    cases = {
        "random_continuous": f32(rng.uniform(-1, 1, n)),            # sizing + deadzone + reversals
        "sticky_random": f32(np.repeat(rng.choice([-1, 0, 1], n // 7 + 1), 7)[:n] * 0.8),
        "always_long": np.ones(n),
    }
    # 1 oz can't move a $10k account 20% in a week, so exercise the DD stop by starting
    # with a peak just above the threshold (12,450 -> dd 19.7%: a ~$30 loss trips it).
    runs = [(n_, raw, INITIAL_BALANCE) for n_, raw in cases.items()]
    runs.append(("dd_stop_sticky", cases["sticky_random"], 12_450.0))
    ok = True
    for name, raw, start_peak in runs:
        tgt = _apply_deadzone(raw)
        p_env, t_env = env_replay(df, tgt, weeks, split, start_peak)
        p_bt, t_bt = bt_replay(df, tgt, weeks, split, start_peak)
        max_pnl_diff = float(np.max(np.abs(np.array(p_env) - np.array(p_bt))))
        trades_match = len(t_env) == len(t_bt) and all(
            a["week"] == b["week"] and a["direction"] == b["direction"] and a["duration"] == b["duration"]
            and abs(a["pnl"] - b["pnl"]) < 1e-6 for a, b in zip(t_env, t_bt))
        good = max_pnl_diff < 1e-6 and trades_match
        ok &= good
        print(f"{name:18s} weeks={len(weeks)} max|weekly pnl diff|={max_pnl_diff:.2e} "
              f"trades env/bt={len(t_env)}/{len(t_bt)} match={trades_match} -> {'OK' if good else 'MISMATCH'}")
    print("PARITY OK" if ok else "PARITY FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
