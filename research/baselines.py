"""
Phase 1 baseline scoreboard: simple, non-learned strategies run through the same
walk-forward split, cost model and tearsheet as the SAC agent (research/backtest.py,
parity-checked against XAUEnv), so every later idea has a fixed yardstick.

Protocol (same as the agent's): every config is ranked on VALIDATION only. Test numbers
are revealed only for the always-long benchmark, the random noise floor, and the top-3
validation configs. Many configs are tried, so the best validation number is biased
upward; the random-strategy distribution shows how large a lucky score can be.

Every signal at row t uses only data up to row t's close. Indicators run over the full
continuous series (across week boundaries), which is causal.

Usage (from repo root):  python -m research.baselines [--random-seeds 200]
Writes runs/baselines/<timestamp>/{scoreboard.md, results.json}.
"""
import argparse
import json
import os
from datetime import datetime
from typing import Callable, Dict, List

import numpy as np
import pandas as pd

from xau import prepare_data
from research.backtest import run_backtest, split_weeks

SEED_SUMMARIES = {
    # label -> path of a run_seed_sweep summary (5 seeds); agent numbers are env timing (delay=1)
    "SAC agent: richer features, old reward (best era)": "runs/sweep_runs_seeds/20260819_202628/150k_500_256_seed_summary.json",
    "SAC agent: current code (raw-PnL reward)": "runs/sweep_runs_seeds/20260820_183903/100k_1000_256_seed_summary.json",
}


# ---------------------------------------------------------------- strategies
def hold_state(entry_long: pd.Series, entry_short: pd.Series, exit_flat: pd.Series = None) -> np.ndarray:
    """Stateful position from event signals: +1 after a long entry, -1 after a short
    entry, 0 after an exit, otherwise keep the previous state."""
    ev = pd.Series(np.nan, index=entry_long.index)
    if exit_flat is not None:
        ev[exit_flat.fillna(False).to_numpy()] = 0.0
    ev[entry_long.fillna(False).to_numpy()] = 1.0
    ev[entry_short.fillna(False).to_numpy()] = -1.0
    return ev.ffill().fillna(0.0).to_numpy()


def build_strategies(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    c = df["close"]
    # timestamp is the M15 bar START; the decision at row t is made at its close (start+15m)
    # and (live timing) earns the next bar, which starts at start+15m. Using that hour makes
    # a window [h0,h1) earn exactly the bars inside it. Still causal: the next bar start is known.
    hour = (df["timestamp"] + pd.Timedelta("15min")).dt.hour
    S: Dict[str, np.ndarray] = {}
    n = len(df)

    S["flat"] = np.zeros(n)
    S["always_long"] = np.ones(n)
    S["always_short"] = -np.ones(n)

    # Session drift: long only inside a UTC session window.
    for name, (h0, h1) in {"asia_00-07": (0, 7), "london_07-12": (7, 12),
                           "ny_12-17": (12, 17), "late_17-24": (17, 24)}.items():
        S[f"session_long_{name}"] = ((hour >= h0) & (hour < h1)).astype(float).to_numpy()

    # EMA crossover trend following.
    for f, s in [(20, 50), (20, 100), (50, 200)]:
        up = (c.ewm(span=f, adjust=False).mean() > c.ewm(span=s, adjust=False).mean()).to_numpy()
        S[f"ema_{f}_{s}_ls"] = np.where(up, 1.0, -1.0)
        S[f"ema_{f}_{s}_long"] = up.astype(float)

    # Time-series momentum: sign of the trailing N-bar return.
    for N in [16, 96, 480]:
        r = (c / c.shift(N) - 1).to_numpy()
        S[f"tsmom_{N}_ls"] = np.sign(np.nan_to_num(r))
        S[f"tsmom_{N}_long"] = (np.nan_to_num(r) > 0).astype(float)

    # Donchian breakout: enter on a close beyond the prior N-bar high/low, hold until the opposite.
    for N in [20, 96]:
        hi = df["high"].rolling(N).max().shift(1)
        lo = df["low"].rolling(N).min().shift(1)
        S[f"donchian_{N}_ls"] = hold_state(c > hi, c < lo)
        S[f"donchian_{N}_long"] = hold_state(c > hi, pd.Series(False, index=c.index), exit_flat=c < lo)

    # Mean reversion.
    rsi = df["rsi"]
    S["rsi_30_70_mr"] = np.where(rsi < 30, 1.0, np.where(rsi > 70, -1.0, 0.0))
    for N in [96]:
        z = (c - c.rolling(N).mean()) / c.rolling(N).std()
        S[f"zscore_{N}_mr"] = hold_state(z < -2, z > 2, exit_flat=z.abs() < 0.5)
    return S


def random_positions(n: int, seed: int, mean_hold: float = 10.0, long_only: bool = False) -> np.ndarray:
    """Markov random strategy: hold each state for a geometric number of bars (mean
    `mean_hold`), states drawn uniformly from {-1,0,1} (or {0,1})."""
    rng = np.random.default_rng(seed)
    lens = rng.geometric(1.0 / mean_hold, size=n // 2 + 10)
    states = rng.choice([0.0, 1.0] if long_only else [-1.0, 0.0, 1.0], size=len(lens))
    return np.repeat(states, lens)[:n]


# ---------------------------------------------------------------- reporting
KEYS = ["net_profit_pct", "max_drawdown_pct", "sharpe", "trade_count", "win_rate_pct", "profit_factor",
        "avg_trade_duration_bars", "pct_weeks_profitable", "buy_hold_return_pct"]


def slim(m: Dict) -> Dict:
    return {k: (None if m.get(k) is None else float(m[k])) for k in KEYS}


def exposure(target: np.ndarray, rows: np.ndarray) -> float:
    """Fraction of validation rows with a non-flat target (before the d1 shift / DD stop)."""
    t = np.nan_to_num(target)[rows]
    return float((np.abs(t) > 0.3).mean())


def fmt(x, nd=2):
    if x is None:
        return "-"
    if x == float("inf"):
        return "inf"
    return f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/xauusd_m5_histdata.csv")
    ap.add_argument("--random-seeds", type=int, default=200)
    ap.add_argument("--out-dir", default="runs/baselines")
    args = ap.parse_args()

    df = prepare_data(args.csv)
    split = split_weeks(df)
    val_w = [w for w in split.walk_forward_weeks if w in split.validation_weeks]
    test_w = [w for w in split.walk_forward_weeks if w in split.test_weeks]
    print(f"Validation: {len(val_w)} weeks {val_w[0]}..{val_w[-1]} | Test: {len(test_w)} weeks {test_w[0]}..{test_w[-1]}")

    val_rows = np.concatenate([np.arange(*split.row_ranges[w]) for w in val_w])
    strategies = build_strategies(df)
    results: Dict[str, Dict] = {}
    for name, tgt in strategies.items():
        results[name] = {"exposure": exposure(tgt, val_rows)}
        for delay in (0, 1):
            r = run_backtest(df, tgt, split, delay=delay)
            results[name][f"d{delay}"] = {"validation": slim(r["validation"]), "test": slim(r["test"])}
        print(f"  {name:28s} val(d0) {results[name]['d0']['validation']['net_profit_pct']:+7.2f}%")

    # Random noise floor (both timings, symmetric and long-only).
    rand: Dict[str, Dict[str, List[float]]] = {}
    for kind in ("random_ls", "random_long"):
        rand[kind] = {f"d{d}_{seg}": [] for d in (0, 1) for seg in ("validation", "test")}
        rand[kind].update({f"d{d}_{seg}_sharpe": [] for d in (0, 1) for seg in ("validation", "test")})
        for seed in range(args.random_seeds):
            tgt = random_positions(len(df), seed, long_only=(kind == "random_long"))
            for d in (0, 1):
                r = run_backtest(df, tgt, split, delay=d)
                for seg in ("validation", "test"):
                    rand[kind][f"d{d}_{seg}"].append(r[seg]["net_profit_pct"])
                    rand[kind][f"d{d}_{seg}_sharpe"].append(r[seg]["sharpe"])

    # Agent rows from the archived seed sweeps.
    agents = {}
    for label, path in SEED_SUMMARIES.items():
        if os.path.exists(path):
            agg = json.load(open(path, encoding="utf-8"))["aggregate"]
            agents[label] = {seg: {"np_mean": agg[seg]["net_profit_pct"]["mean"], "np_std": agg[seg]["net_profit_pct"]["std"],
                                   "dd_mean": agg[seg]["max_drawdown_pct"]["mean"]} for seg in ("validation", "test")}

    # Reveal test only for: always_long, top-3 by validation net profit (live timing), random.
    ranked = sorted([k for k in results if k != "flat"],
                    key=lambda k: results[k]["d0"]["validation"]["net_profit_pct"], reverse=True)
    reveal = list(dict.fromkeys(ranked[:3] + ["always_long"]))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_dir, ts)
    os.makedirs(out, exist_ok=True)
    json.dump({"strategies": results, "random": rand, "agents": agents, "revealed_test": reveal,
               "validation_weeks": [val_w[0], val_w[-1], len(val_w)], "test_weeks": [test_w[0], test_w[-1], len(test_w)]},
              open(os.path.join(out, "results.json"), "w", encoding="utf-8"), indent=2)

    L = []
    bh_v = results["always_long"]["d0"]["validation"]["buy_hold_return_pct"]
    bh_t = results["always_long"]["d0"]["test"]["buy_hold_return_pct"]
    L.append(f"# Baseline scoreboard ({ts})\n")
    L.append(f"Validation: {len(val_w)} weeks ({val_w[0]} .. {val_w[-1]}), gold price change {bh_v:+.1f}%. "
             f"Test: {len(test_w)} weeks ({test_w[0]} .. {test_w[-1]}), gold price change {bh_t:+.1f}%.\n")
    L.append("Sizing: 1.0 = 1 oz on a $10k account (the agent's max size). `net %` is account return. "
             "`d0` = live timing (trade at the decision bar's close), `d1` = env timing (one bar later, "
             "what the agent was trained and scored with). Sharpe is annualized from weekly returns. "
             "Ranked by validation net % (d0).\n")
    L.append("## Validation (all configs)\n")
    L.append("| strategy | val exposure | net % d0 | Sharpe d0 | maxDD % d0 | trades d0 | PF d0 | net % d1 | Sharpe d1 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for k in ranked + ["flat"]:
        v0, v1 = results[k]["d0"]["validation"], results[k]["d1"]["validation"]
        L.append(f"| {k} | {results[k]['exposure']:.2f} | {fmt(v0['net_profit_pct'])} | {fmt(v0['sharpe'])} | "
                 f"{fmt(v0['max_drawdown_pct'])} | {int(v0['trade_count'])} | {fmt(v0['profit_factor'])} | "
                 f"{fmt(v1['net_profit_pct'])} | {fmt(v1['sharpe'])} |")

    L.append("\n## Random-strategy noise floor (validation and test, %d seeds, mean hold 10 bars)\n" % args.random_seeds)
    L.append("| kind | timing | segment | mean net % | 5th pct | 95th pct | max | 95th pct Sharpe |")
    L.append("|---|---|---|---|---|---|---|---|")
    for kind, dd in rand.items():
        for d in (0, 1):
            for seg in ("validation", "test"):
                a = np.array(dd[f"d{d}_{seg}"])
                sh = np.array(dd[f"d{d}_{seg}_sharpe"])
                L.append(f"| {kind} | d{d} | {seg} | {a.mean():+.2f} | {np.percentile(a, 5):+.2f} | "
                         f"{np.percentile(a, 95):+.2f} | {a.max():+.2f} | {np.percentile(sh, 95):.2f} |")

    L.append("\n## Test segment (revealed only for the top-3 validation configs and always_long)\n")
    L.append("| strategy | val net % d0 | test net % d0 | test Sharpe d0 | test maxDD % d0 | test net % d1 |")
    L.append("|---|---|---|---|---|---|")
    for k in reveal:
        v, t, t1 = results[k]["d0"]["validation"], results[k]["d0"]["test"], results[k]["d1"]["test"]
        L.append(f"| {k} | {fmt(v['net_profit_pct'])} | {fmt(t['net_profit_pct'])} | {fmt(t['sharpe'])} | "
                 f"{fmt(t['max_drawdown_pct'])} | {fmt(t1['net_profit_pct'])} |")

    if agents:
        L.append("\n## SAC agent (5-seed mean ± std, env timing, from archived seed sweeps)\n")
        L.append("| agent | val net % | val maxDD % | test net % | test maxDD % |")
        L.append("|---|---|---|---|---|")
        for label, a in agents.items():
            L.append(f"| {label} | {a['validation']['np_mean']:+.2f} ± {a['validation']['np_std']:.2f} | "
                     f"{a['validation']['dd_mean']:.2f} | {a['test']['np_mean']:+.2f} ± {a['test']['np_std']:.2f} | "
                     f"{a['test']['dd_mean']:.2f} |")

    md = "\n".join(L) + "\n"
    open(os.path.join(out, "scoreboard.md"), "w", encoding="utf-8").write(md)
    print("\n" + md)
    print(f"Wrote {out}/scoreboard.md and results.json")


if __name__ == "__main__":
    main()
