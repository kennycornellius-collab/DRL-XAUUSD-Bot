"""
Phase 2b: daily-horizon predictability of gold with cross-asset inputs, 2009-2026.

Inputs (research/data_sources.py): HistData M1 for XAUUSD / XAGUSD / UDXUSD (dollar index),
sampled at a fixed 21:00 UTC daily cutoff; FRED DFII10 (10y real yield), DGS10 (10y yield),
DTWEXBGS (broad dollar), VIXCLS (VIX). FRED values are LAGGED ONE business day, because a
day-d value is published after our day-d cutoff.

- Targets: forward gold log return over h = 1, 5, 20 trading days (cutoff to cutoff).
- Walk-forward: expanding window from the first usable day, retrain every 63 trading days,
  h-day embargo. Out-of-sample from 2012-01-01. VALIDATION = 2012..2020, TEST = 2021..end
  (revealed only for the top-2 validation configs and the benchmarks).
- Trading: position decided at day t's cutoff, earns gold's t -> t+1 return. Cost per unit of
  position change = $0.30 / price (conservative: a full spread on every entry *and* exit).
  Returns are on 100% notional (position 1 = fully invested), so always-long = gold itself.
- Placebo (--placebo-seed): permute days jointly across all series (daily log returns for
  prices, daily changes for yields/VIX), then rebuild levels. Same-day cross-asset
  correlation survives, temporal predictability doesn't. Calibrates every metric.

Usage:  python -m research.daily_study [--placebo-seed N]
Writes runs/daily_study/[placebo_seedN/]<timestamp>/{report.md, results.json}
"""
import argparse
import json
import os
from datetime import datetime
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import lightgbm as lgb

from research.data_sources import load_m1, daily_close, load_fred

HORIZONS = [1, 5, 20]
VAL = ("2012-01-01", "2020-12-31")
TEST = ("2021-01-01", "2100-01-01")
SPREAD = 0.30
# Rebuilt in log space by the placebo (strictly positive series, VIX included so it can't go negative).
PRICE_COLS = ["gold", "silver", "udx", "broad_usd", "vix"]
LEVEL_COLS = ["real_yield", "nom_yield"]


# ------------------------------------------------------------------ data
def build_panel() -> pd.DataFrame:
    P = pd.DataFrame({
        "gold": daily_close(load_m1("XAUUSD")),
        "silver": daily_close(load_m1("XAGUSD")),
        "udx": daily_close(load_m1("UDXUSD")),
    })
    fred = pd.DataFrame({
        "real_yield": load_fred("DFII10"), "nom_yield": load_fred("DGS10"),
        "broad_usd": load_fred("DTWEXBGS"), "vix": load_fred("VIXCLS"),
    })
    fred = fred.reindex(P.index.union(fred.index)).ffill().shift(1).reindex(P.index)  # 1-day publication lag
    # DTWEXBGS comes out in the Fed's weekly H.10 release (Mondays, for the prior week), so a
    # value dated D can be ~a week old before it's public: lag it 5 more business days.
    fred["broad_usd"] = fred["broad_usd"].shift(5)
    P = P.join(fred)
    P = P.dropna(subset=["gold"]).ffill().dropna()
    return P


def placebo_panel(P: pd.DataFrame, seed: int) -> pd.DataFrame:
    ch = pd.DataFrame(index=P.index)
    for c in P.columns:
        ch[c] = np.log(P[c]).diff() if c in PRICE_COLS else P[c].diff()
    ch = ch.iloc[1:]
    perm = np.random.default_rng(seed).permutation(len(ch))
    ch = pd.DataFrame(ch.to_numpy()[perm], index=ch.index, columns=ch.columns)
    out = pd.DataFrame(index=P.index)
    for c in P.columns:
        x0 = P[c].iloc[0]
        if c in PRICE_COLS:
            out[c] = np.concatenate([[x0], x0 * np.exp(np.cumsum(ch[c].to_numpy()))])
        else:
            out[c] = np.concatenate([[x0], x0 + np.cumsum(ch[c].to_numpy())])
    return out


# ------------------------------------------------------------------ features / targets
def build_features(P: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    F = pd.DataFrame(index=P.index)
    lg = np.log(P["gold"])
    r = lg.diff()
    for k in [1, 5, 20, 60, 120, 250]:
        F[f"gold_ret_{k}"] = lg - lg.shift(k)
    F["gold_vol_20"] = r.rolling(20).std()
    F["gold_vol_60"] = r.rolling(60).std()
    F["gold_vol_ratio"] = F["gold_vol_20"] / F["gold_vol_60"]
    for n in [50, 200]:
        F[f"gold_dist_sma_{n}"] = (P["gold"] / P["gold"].rolling(n).mean() - 1) / F["gold_vol_60"]
    F["gold_sma_50_200"] = P["gold"].rolling(50).mean() / P["gold"].rolling(200).mean() - 1
    hi, lo = P["gold"].rolling(250).max(), P["gold"].rolling(250).min()
    F["gold_range_pos_250"] = (P["gold"] - lo) / (hi - lo)

    ls = np.log(P["silver"])
    for k in [5, 20, 60]:
        F[f"silver_ret_{k}"] = ls - ls.shift(k)
    gsr = np.log(P["gold"] / P["silver"])
    F["gold_silver_ratio_z250"] = (gsr - gsr.rolling(250).mean()) / gsr.rolling(250).std()
    F["gold_silver_ratio_chg20"] = gsr - gsr.shift(20)

    for name in ["udx", "broad_usd"]:
        lx = np.log(P[name])
        for k in [1, 5, 20, 60]:
            F[f"{name}_ret_{k}"] = lx - lx.shift(k)
    for name in ["real_yield", "nom_yield"]:
        for k in [1, 5, 20, 60]:
            F[f"{name}_chg_{k}"] = P[name] - P[name].shift(k)
        F[f"{name}_z250"] = (P[name] - P[name].rolling(250).mean()) / P[name].rolling(250).std()
    F["vix_level"] = P["vix"]
    F["vix_z250"] = (P["vix"] - P["vix"].rolling(250).mean()) / P["vix"].rolling(250).std()
    for k in [5, 20]:
        F[f"vix_chg_{k}"] = np.log(P["vix"]) - np.log(P["vix"].shift(k))
    F["breakeven_chg_20"] = (P["nom_yield"] - P["real_yield"]).diff(20)

    F["dow"] = P.index.dayofweek.astype(float)
    rng = np.random.default_rng(seed)
    for i in range(3):
        F[f"noise_{i}"] = rng.standard_normal(len(P))
    return F.replace([np.inf, -np.inf], np.nan)


def build_targets(P: pd.DataFrame) -> Dict[int, pd.Series]:
    lg = np.log(P["gold"])
    return {h: lg.shift(-h) - lg for h in HORIZONS}


# ------------------------------------------------------------------ models
def fit_predict(model, Xtr, ytr, Xte, seed=0):
    lo, hi = np.nanpercentile(ytr, [1, 99])
    ytr = np.clip(ytr, lo, hi)
    if model == "ridge":
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
        sd[sd == 0] = 1
        A = np.clip(np.nan_to_num((Xtr - mu) / sd), -5, 5)
        B = np.clip(np.nan_to_num((Xte - mu) / sd), -5, 5)
        return Ridge(alpha=100.0).fit(A, ytr).predict(B)
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=100,
                          subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                          random_state=seed, verbose=-1, n_jobs=8)
    return m.fit(Xtr, ytr).predict(Xte)


def walk_forward(X: pd.DataFrame, y: pd.Series, model: str, h: int, oos_start: str, step: int = 63) -> np.ndarray:
    Xv, yv = X.to_numpy(np.float64), y.to_numpy()
    pred = np.full(len(X), np.nan)
    first = int(np.searchsorted(X.index, pd.Timestamp(oos_start)))
    for s in range(first, len(X), step):
        e = min(s + step, len(X))
        tr = np.arange(0, max(0, s - h))
        tr = tr[~np.isnan(yv[tr]) & ~np.isnan(Xv[tr]).all(1)]
        if len(tr) < 500:
            continue
        pred[s:e] = fit_predict(model, Xv[tr], yv[tr], Xv[s:e])
    return pred


# ------------------------------------------------------------------ evaluation
def to_position(pred: pd.Series, long_only: bool) -> pd.Series:
    """Causal scaling: divide by the trailing 252-day std of past predictions."""
    sd = pred.rolling(252, min_periods=60).std().shift(1)
    pos = (pred / sd).clip(-1, 1)
    if long_only:
        pos = pos.clip(lower=0)
    return pos.fillna(0.0)


def backtest(pos: pd.Series, P: pd.DataFrame, start: str, end: str) -> Dict[str, float]:
    gold = P["gold"]
    r_next = np.log(gold).diff().shift(-1)             # return earned by holding through t -> t+1
    cost = (SPREAD / gold) * pos.diff().abs().fillna(pos.abs())
    pnl = (pos * r_next - cost).loc[start:end].dropna()
    if len(pnl) < 20:
        return {}
    eq = pnl.cumsum()
    yrs = len(pnl) / 252
    ann = pnl.mean() * 252
    vol = pnl.std() * np.sqrt(252)
    dd = (eq.cummax() - eq).max()
    return {"ann_ret_pct": float((np.exp(ann) - 1) * 100), "ann_vol_pct": float(vol * 100),
            "sharpe": float(ann / vol) if vol > 0 else 0.0, "max_dd_pct": float((1 - np.exp(-dd)) * 100),
            "exposure": float((pos.loc[start:end].abs() > 0.05).mean()),
            "turnover_per_yr": float(pos.loc[start:end].diff().abs().sum() / yrs),
            "total_ret_pct": float((np.exp(eq.iloc[-1]) - 1) * 100)}


def pooled_ic(pred: pd.Series, y: pd.Series, start: str, end: str, h: int) -> Dict[str, float]:
    a = pd.concat([pred, y], axis=1).loc[start:end].dropna()
    if len(a) < 50:
        return {"ic": 0.0, "t": 0.0}
    ic = spearmanr(a.iloc[:, 0], a.iloc[:, 1]).correlation
    return {"ic": float(ic), "t": float(ic * np.sqrt(len(a) / h))}  # overlap-adjusted t


def benchmarks(P: pd.DataFrame) -> Dict[str, pd.Series]:
    g = P["gold"]
    lg = np.log(g)
    B = {"always_long": pd.Series(1.0, index=P.index)}
    B["sma_50_200_long"] = (g.rolling(50).mean() > g.rolling(200).mean()).astype(float)
    for k in [20, 60, 120, 250]:
        m = lg - lg.shift(k)
        B[f"tsmom_{k}_long"] = (m > 0).astype(float)
        B[f"tsmom_{k}_ls"] = np.sign(m).fillna(0.0)
    # Gold's textbook macro drivers as single-rule strategies (sign = conventional relationship).
    B["real_yield_falling_20_long"] = (P["real_yield"].diff(20) < 0).astype(float)
    B["usd_falling_20_long"] = (np.log(P["udx"]).diff(20) < 0).astype(float)
    return {k: v.fillna(0.0) for k, v in B.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo-seed", type=int, default=None)
    ap.add_argument("--random-seeds", type=int, default=100)
    ap.add_argument("--out-dir", default="runs/daily_study")
    args = ap.parse_args()

    P = build_panel()
    if args.placebo_seed is not None:
        P = placebo_panel(P, args.placebo_seed)
        args.out_dir = os.path.join(args.out_dir, f"placebo_seed{args.placebo_seed}")
    X = build_features(P)
    Y = build_targets(P)
    print(f"panel {P.index.min().date()}..{P.index.max().date()} ({len(P)} days), {X.shape[1]} features")

    res: Dict = {"benchmarks": {}, "univariate": {}, "models": {}, "random": {}}
    hidden_test: Dict = {}

    for name, pos in benchmarks(P).items():
        res["benchmarks"][name] = {"val": backtest(pos, P, *VAL), "test": backtest(pos, P, *TEST)}

    rng = np.random.default_rng(123)
    for kind in ("random_ls", "random_long"):
        sh_v, sh_t = [], []
        for s in range(args.random_seeds):
            lens = rng.geometric(1 / 20, size=len(P))  # mean hold 20 days
            states = rng.choice([0.0, 1.0] if kind == "random_long" else [-1.0, 0.0, 1.0], size=len(lens))
            pos = pd.Series(np.repeat(states, lens)[:len(P)], index=P.index)
            sh_v.append(backtest(pos, P, *VAL)["sharpe"])
            sh_t.append(backtest(pos, P, *TEST)["sharpe"])
        res["random"][kind] = {"val_sharpe_mean": float(np.mean(sh_v)), "val_sharpe_p95": float(np.percentile(sh_v, 95)),
                               "test_sharpe_mean": float(np.mean(sh_t)), "test_sharpe_p95": float(np.percentile(sh_t, 95))}

    for h in HORIZONS:
        for col in X.columns:
            res["univariate"][f"{col}|h{h}"] = {"feature": col, "h": h, **pooled_ic(X[col], Y[h], *VAL, h)}

    preds = {}
    for model in ("ridge", "lgbm"):
        for h in HORIZONS:
            key = f"{model}_h{h}"
            p = pd.Series(walk_forward(X, Y[h], model, h, VAL[0]), index=P.index)
            preds[key] = p
            r = {"val_ic": pooled_ic(p, Y[h], *VAL, h)}
            for lo_name, lo in (("ls", False), ("long", True)):
                pos = to_position(p, lo)
                r[f"{lo_name}_val"] = backtest(pos, P, *VAL)
                hidden_test[(key, lo_name)] = backtest(pos, P, *TEST)
            res["models"][key] = r
            print(f"  {key}: IC {r['val_ic']['ic']:+.4f} (t {r['val_ic']['t']:+.2f}) | ls Sharpe {r['ls_val']['sharpe']:+.2f} | long Sharpe {r['long_val']['sharpe']:+.2f}", flush=True)

    cfgs = sorted([(k, v) for k in res["models"] for v in ("ls", "long")],
                  key=lambda kv: res["models"][kv[0]][f"{kv[1]}_val"]["sharpe"], reverse=True)[:2]
    res["revealed_test"] = {f"{k}|{v}": hidden_test[(k, v)] for k, v in cfgs}
    res["revealed_test_ic"] = {k: pooled_ic(preds[k], Y[int(k.split("_h")[1])], *TEST, int(k.split("_h")[1])) for k, _ in cfgs}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_dir, ts)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "results.json"), "w", encoding="utf-8"), indent=2, default=str)

    f2 = lambda x: "-" if x is None else f"{x:+.2f}"
    tag = f" - PLACEBO seed {args.placebo_seed}" if args.placebo_seed is not None else ""
    L = [f"# Daily cross-asset study ({ts}){tag}\n",
         f"Panel {P.index.min().date()}..{P.index.max().date()} ({len(P)} trading days). Validation {VAL[0]}..{VAL[1]}, "
         f"test {TEST[0][:4]}..end. Returns on 100% notional; cost = $0.30/price per unit of position change. "
         "IC = pooled Spearman, t = IC*sqrt(N/h) (overlap-adjusted).\n",
         "## Benchmarks (validation; test shown because they're fixed rules, not selected)\n",
         "| strategy | val ann ret % | val Sharpe | val maxDD % | val exposure | test ann ret % | test Sharpe |",
         "|---|---|---|---|---|---|---|"]
    for k, v in res["benchmarks"].items():
        L.append(f"| {k} | {f2(v['val']['ann_ret_pct'])} | {v['val']['sharpe']:.2f} | {v['val']['max_dd_pct']:.1f} | "
                 f"{v['val']['exposure']:.2f} | {f2(v['test']['ann_ret_pct'])} | {v['test']['sharpe']:.2f} |")
    L.append("\n| random (100 seeds, mean hold 20d) | val Sharpe mean | val Sharpe 95th pct | test Sharpe mean | test Sharpe 95th pct |")
    L.append("|---|---|---|---|---|")
    for k, v in res["random"].items():
        L.append(f"| {k} | {v['val_sharpe_mean']:.2f} | {v['val_sharpe_p95']:.2f} | {v['test_sharpe_mean']:.2f} | {v['test_sharpe_p95']:.2f} |")

    for h in HORIZONS:
        rows = sorted([v for v in res["univariate"].values() if v["h"] == h], key=lambda v: abs(v["t"]), reverse=True)
        L.append(f"\n## Top univariate features, h={h}d (validation pooled IC)\n")
        L.append("| feature | IC | t |")
        L.append("|---|---|---|")
        for v in rows[:10]:
            L.append(f"| {v['feature']} | {v['ic']:+.4f} | {v['t']:+.2f} |")
        L.append("\nNoise: " + ", ".join(f"{v['feature']} t={v['t']:+.2f}" for v in rows if v["feature"].startswith("noise_")))

    L.append("\n## Walk-forward models (validation)\n")
    L.append("| model | IC | t | ls ann % | ls Sharpe | ls maxDD | long ann % | long Sharpe | long maxDD | long exposure |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in res["models"].items():
        L.append(f"| {k} | {r['val_ic']['ic']:+.4f} | {r['val_ic']['t']:+.2f} | {f2(r['ls_val']['ann_ret_pct'])} | {r['ls_val']['sharpe']:.2f} | "
                 f"{r['ls_val']['max_dd_pct']:.1f} | {f2(r['long_val']['ann_ret_pct'])} | {r['long_val']['sharpe']:.2f} | "
                 f"{r['long_val']['max_dd_pct']:.1f} | {r['long_val']['exposure']:.2f} |")
    L.append("\n## Test (revealed only for the top-2 validation-Sharpe model configs)\n")
    L.append("| config | test ann % | test Sharpe | test maxDD % | test IC | test IC t |")
    L.append("|---|---|---|---|---|---|")
    for (k, v), name in zip(cfgs, res["revealed_test"]):
        t = res["revealed_test"][name]
        ic = res["revealed_test_ic"][k]
        L.append(f"| {name} | {f2(t['ann_ret_pct'])} | {t['sharpe']:.2f} | {t['max_dd_pct']:.1f} | {ic['ic']:+.4f} | {ic['t']:+.2f} |")
    md = "\n".join(L) + "\n"
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(md)
    print("\n" + md)
    print("Wrote", out)


if __name__ == "__main__":
    main()
