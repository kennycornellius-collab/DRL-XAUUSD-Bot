"""
Phase 2 predictability study: do these inputs predict forward returns at all, after
costs, without RL in the way?

- Features: stationary, causal (row t uses data up to row t's close). Includes the RL
  agent's own observation features (min-max over a 200-bar window, prefix `rl_`) for the
  observation audit, and 3 pure-noise columns that show what "no signal" looks like.
- Targets: forward log return over h bars, fwd_h[t] = log(close[t+h] / close[t]); rows
  whose t+h falls in a different ISO week are masked (positions are flat over weekends).
- Walk-forward: every `--retrain-every` walk-forward weeks, fit on ALL earlier rows
  (pretrain weeks included) minus an h-row embargo before the block, then predict the
  block. Same week split as the agent: validation = first 79 walk-forward weeks, test = rest.
- Metrics: weekly Spearman IC between prediction and realized forward return. It's computed
  within each week, so it measures timing skill, not drift. Reported as mean, t-stat over
  weeks, and % weeks positive. Then the prediction is traded through research/backtest.py
  (same costs/sizing as the agent) and scored against the Phase 1 bar.

Test numbers: printed only for the top validation configs (same reveal discipline as Phase 1).

Usage (from repo root):  python -m research.predictability [--retrain-every 4]
Writes runs/predictability/<timestamp>/{report.md, results.json}.
"""
import argparse
import json
import os
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
import lightgbm as lgb

from xau import prepare_data
from features import MARKET_FEATURE_COLUMNS
from research.backtest import run_backtest, split_weeks

HORIZONS = [1, 4, 16]


# ------------------------------------------------------------------ features
def build_features(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    c, h, l, o = df["close"], df["high"], df["low"], df["open"]
    lr = np.log(c).diff()
    F = pd.DataFrame(index=df.index)

    for k in [1, 2, 4, 8, 16, 32, 96, 480]:
        F[f"ret_{k}"] = np.log(c / c.shift(k))
    for k in [16, 96, 480]:
        F[f"vol_{k}"] = lr.rolling(k).std()
    vol96 = F["vol_96"]
    for k in [4, 16, 96]:
        F[f"ret_{k}_volnorm"] = F[f"ret_{k}"] / (vol96 * np.sqrt(k))
    F["vol_ratio_16_96"] = F["vol_16"] / vol96

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    for n in [20, 50, 200]:
        F[f"dist_ema_{n}"] = (c - c.ewm(span=n, adjust=False).mean()) / atr
    F["ema_20_50_spread"] = (c.ewm(span=20, adjust=False).mean() - c.ewm(span=50, adjust=False).mean()) / atr
    for n in [16, 96, 480]:
        hi, lo = h.rolling(n).max(), l.rolling(n).min()
        F[f"range_pos_{n}"] = (c - lo) / (hi - lo).replace(0, np.nan)

    rng_ = (h - l).replace(0, np.nan)
    F["bar_body"] = (c - o) / rng_
    F["bar_upper_wick"] = (h - np.maximum(c, o)) / rng_
    F["bar_lower_wick"] = (np.minimum(c, o) - l) / rng_
    F["bar_range_atr"] = (h - l) / atr

    F["rsi"] = df["rsi"]
    F["adx"] = df["adx"]
    F["adx_h1"] = df["adx_h1"]
    F["atr_m5_pct"] = df["atr"] / c

    logv = np.log1p(df["volume"].astype(float))
    F["volume_z_96"] = (logv - logv.rolling(96).mean()) / logv.rolling(96).std()

    # Time of the bar about to be earned (timestamp is the bar START; see Phase 1 gotcha).
    nxt = df["timestamp"] + pd.Timedelta("15min")
    hr = nxt.dt.hour + nxt.dt.minute / 60
    F["hour_sin"] = np.sin(2 * np.pi * hr / 24)
    F["hour_cos"] = np.cos(2 * np.pi * hr / 24)
    F["dow"] = nxt.dt.dayofweek.astype(float)
    F["hours_to_week_end"] = _hours_to_week_end(df)

    # The RL agent's own market observation (continuous 200-bar min-max, i.e. without the
    # env's per-week reset, so this is the *best case* for that representation).
    for col in MARKET_FEATURE_COLUMNS:
        x = df[col].astype(float)
        mn, mx = x.rolling(200, min_periods=1).min(), x.rolling(200, min_periods=1).max()
        F[f"rl_{col}"] = 2 * (x - mn) / (mx - mn).replace(0, np.nan) - 1

    rng = np.random.default_rng(seed)
    for i in range(3):
        F[f"noise_{i}"] = rng.standard_normal(len(df))
    return F.replace([np.inf, -np.inf], np.nan)


def _hours_to_week_end(df: pd.DataFrame) -> pd.Series:
    """Hours from the bar start to a fixed schedule point (Friday 21:00 UTC), not the
    week's actual last bar. That would leak in holiday-shortened weeks."""
    ts = df["timestamp"]
    days_to_fri = (4 - ts.dt.dayofweek) % 7
    fri = ts.dt.normalize() + pd.to_timedelta(days_to_fri, unit="D") + pd.Timedelta(hours=21)
    return (fri - ts).dt.total_seconds() / 3600.0


def make_placebo_csv(src: str, dst: str, seed: int = 0) -> str:
    """Null-hypothesis data: shuffle whole M5 bars (each bar's open/high/low/close as ratios
    to the previous close, plus its volume) across the series and rebuild prices from the
    real starting price. Timestamps, week structure, the per-bar return distribution and the
    bar shapes are kept; any real predictability (and vol clustering) is destroyed. Running
    the identical pipeline on it shows how much IC the measurement itself manufactures."""
    m5 = pd.read_csv(src)
    c = m5["close"].to_numpy(dtype=float)
    prev = c[:-1]
    ratios = np.column_stack([m5["open"].to_numpy()[1:] / prev, m5["high"].to_numpy()[1:] / prev,
                              m5["low"].to_numpy()[1:] / prev, c[1:] / prev])
    vol = m5["volume"].to_numpy()[1:]
    perm = np.random.default_rng(seed).permutation(len(ratios))
    ratios, vol = ratios[perm], vol[perm]
    closes = c[0] * np.cumprod(ratios[:, 3])
    prev_new = np.concatenate([[c[0]], closes[:-1]])
    out = pd.DataFrame({"timestamp": m5["timestamp"].to_numpy()[1:],
                        "open": prev_new * ratios[:, 0], "high": prev_new * ratios[:, 1],
                        "low": prev_new * ratios[:, 2], "close": closes, "volume": vol})
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    out.to_csv(dst, index=False)
    return dst


def build_targets(df: pd.DataFrame) -> Dict[int, pd.Series]:
    c = df["close"]
    wk = df["week_label"]
    out = {}
    for hz in HORIZONS:
        y = np.log(c.shift(-hz) / c)
        y[wk.shift(-hz) != wk] = np.nan
        out[hz] = y
    return out


# ------------------------------------------------------------------ models
def fit_predict(model: str, Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0) -> np.ndarray:
    # Winsorize the target so a few news spikes don't dominate the fit.
    lo, hi = np.nanpercentile(ytr, [1, 99])
    ytr = np.clip(ytr, lo, hi)
    if model == "ridge":
        mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
        sd[sd == 0] = 1
        A = np.clip(np.nan_to_num((Xtr - mu) / sd), -5, 5)
        B = np.clip(np.nan_to_num((Xte - mu) / sd), -5, 5)
        return Ridge(alpha=100.0).fit(A, ytr).predict(B)
    if model == "lgbm":
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                              random_state=seed, verbose=-1, n_jobs=8)
        return m.fit(Xtr, ytr).predict(Xte)
    raise ValueError(model)


def walk_forward_predict(df, X: pd.DataFrame, y: pd.Series, split, model: str, hz: int, retrain_every: int) -> np.ndarray:
    pred = np.full(len(df), np.nan)
    wf = split.walk_forward_weeks
    Xv, yv = X.to_numpy(dtype=np.float64), y.to_numpy()
    for b in range(0, len(wf), retrain_every):
        block = wf[b:b + retrain_every]
        start = split.row_ranges[block[0]][0]
        tr_end = start - hz  # embargo: no training target overlaps the block
        m = ~np.isnan(yv[:tr_end])
        rows = np.flatnonzero(m)
        te_idx = np.concatenate([np.arange(*split.row_ranges[w]) for w in block])
        pred[te_idx] = fit_predict(model, Xv[rows], yv[rows], Xv[te_idx])
    return pred


# ------------------------------------------------------------------ metrics
def weekly_ic(pred: np.ndarray, y: np.ndarray, weeks: List[str], split) -> Dict[str, float]:
    ics = []
    for w in weeks:
        s, e = split.row_ranges[w]
        p, t = pred[s:e], y[s:e]
        m = ~(np.isnan(p) | np.isnan(t))
        if m.sum() > 30 and np.std(p[m]) > 0:
            ics.append(spearmanr(p[m], t[m]).correlation)
    ics = np.array(ics)
    if len(ics) < 2:
        return {"ic_mean": 0.0, "ic_t": 0.0, "ic_pos_pct": 0.0, "n_weeks": len(ics)}
    return {"ic_mean": float(ics.mean()), "ic_t": float(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics))),
            "ic_pos_pct": float((ics > 0).mean() * 100), "n_weeks": int(len(ics))}


def hit_rate(pred, y, rows):
    p, t = pred[rows], y[rows]
    m = ~(np.isnan(p) | np.isnan(t)) & (t != 0)
    return float((np.sign(p[m]) == np.sign(t[m])).mean() * 100)


def to_positions(pred: np.ndarray, df, split, long_only: bool) -> np.ndarray:
    """Scale each prediction by the std of the *previous* walk-forward week's predictions
    (causal): pos = clip(pred / std_prev, -1, 1); the backtester's 0.3 deadzone
    then leaves weak predictions flat. Per-week std from the prior week keeps it causal."""
    pos = np.zeros(len(df))
    prev_sd = None
    for w in split.walk_forward_weeks:
        s, e = split.row_ranges[w]
        p = np.nan_to_num(pred[s:e])
        if prev_sd is not None and prev_sd > 0:
            pos[s:e] = np.clip(p / prev_sd, -1, 1)
        prev_sd = float(np.std(p)) if np.std(p) > 0 else prev_sd
    if long_only:
        pos = np.maximum(pos, 0.0)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/xauusd_m5_histdata.csv")
    ap.add_argument("--retrain-every", type=int, default=4)
    ap.add_argument("--out-dir", default="runs/predictability")
    ap.add_argument("--placebo-seed", type=int, default=None,
                    help="Run on shuffled-bar null data instead of the real series (see make_placebo_csv).")
    args = ap.parse_args()

    csv = args.csv
    if args.placebo_seed is not None:
        csv = make_placebo_csv(args.csv, os.path.join(args.out_dir, f"placebo_seed{args.placebo_seed}_m5.csv"), args.placebo_seed)
        args.out_dir = os.path.join(args.out_dir, f"placebo_seed{args.placebo_seed}")
    df = prepare_data(csv)
    split = split_weeks(df)
    val_w = [w for w in split.walk_forward_weeks if w in split.validation_weeks]
    test_w = [w for w in split.walk_forward_weeks if w in split.test_weeks]
    val_rows = np.concatenate([np.arange(*split.row_ranges[w]) for w in val_w])
    test_rows = np.concatenate([np.arange(*split.row_ranges[w]) for w in test_w])
    half = len(val_w) // 2

    X = build_features(df)
    Y = build_targets(df)
    cols = list(X.columns)
    print(f"{len(cols)} features, horizons {HORIZONS}")

    # 1) Univariate feature ICs on validation (each feature used as the prediction itself).
    uni = {}
    for hz in HORIZONS:
        yv = Y[hz].to_numpy()
        for col in cols:
            x = X[col].to_numpy(dtype=np.float64)
            a = weekly_ic(x, yv, val_w[:half], split)
            b = weekly_ic(x, yv, val_w[half:], split)
            full = weekly_ic(x, yv, val_w, split)
            uni[f"{col}|h{hz}"] = {"feature": col, "h": hz, **full, "ic_mean_h1": a["ic_mean"], "ic_mean_h2": b["ic_mean"]}

    # 2) Walk-forward models.
    models = {}
    preds = {}
    hidden_test = {}  # test metrics for every config: kept in memory only, never written out
    for model in ("ridge", "lgbm"):
        for hz in HORIZONS:
            key = f"{model}_h{hz}"
            print(f"walk-forward {key} ...", flush=True)
            p = walk_forward_predict(df, X, Y[hz], split, model, hz, args.retrain_every)
            preds[key] = p
            yv = Y[hz].to_numpy()
            r = {"val_ic": weekly_ic(p, yv, val_w, split),
                 "val_ic_h1": weekly_ic(p, yv, val_w[:half], split)["ic_mean"],
                 "val_ic_h2": weekly_ic(p, yv, val_w[half:], split)["ic_mean"],
                 "val_hit": hit_rate(p, yv, val_rows)}
            for lo_name, lo in (("ls", False), ("long", True)):
                pos = to_positions(p, df, split, long_only=lo)
                for d in (0, 1):
                    bt = run_backtest(df, pos, split, delay=d)
                    r[f"{lo_name}_d{d}_val"] = {k: bt["validation"][k] for k in
                                               ("net_profit_pct", "sharpe", "max_drawdown_pct", "trade_count", "profit_factor")}
                    hidden_test[(key, lo_name, d)] = {k: bt["test"][k] for k in
                                                      ("net_profit_pct", "sharpe", "max_drawdown_pct", "trade_count", "profit_factor")}
                r[f"{lo_name}_val_exposure"] = float((np.abs(pos[val_rows]) > 0.3).mean())
            models[key] = r
            print(f"  IC {r['val_ic']['ic_mean']:+.4f} (t {r['val_ic']['ic_t']:+.2f}) | "
                  f"ls d0 {r['ls_d0_val']['net_profit_pct']:+.2f}% | long d0 {r['long_d0_val']['net_profit_pct']:+.2f}%", flush=True)

    # Reveal test for the top-2 configs by validation Sharpe (d0) across model x horizon x ls/long,
    # plus the test IC of the top-2 models by validation IC t-stat.
    trade_cfgs = [(k, v) for k in models for v in ("ls", "long")]
    trade_cfgs.sort(key=lambda kv: models[kv[0]][f"{kv[1]}_d0_val"]["sharpe"], reverse=True)
    reveal_trade = trade_cfgs[:2]
    ic_rank = sorted(models, key=lambda k: models[k]["val_ic"]["ic_t"], reverse=True)[:2]
    revealed = {}
    for k, v in reveal_trade:
        revealed[f"{k}|{v}"] = {"d0": hidden_test[(k, v, 0)], "d1": hidden_test[(k, v, 1)]}
    test_ic = {k: weekly_ic(preds[k], Y[int(k.split('_h')[1])].to_numpy(), test_w, split) for k in ic_rank}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(args.out_dir, ts)
    os.makedirs(out, exist_ok=True)
    json.dump({"univariate": uni, "models": models, "revealed_trade_test": revealed, "revealed_test_ic": test_ic},
              open(os.path.join(out, "results.json"), "w", encoding="utf-8"), indent=2)

    # ------------------------------------------------------------ report
    tag = f" - PLACEBO seed {args.placebo_seed}" if args.placebo_seed is not None else ""
    L = [f"# Predictability study ({ts}){tag}\n",
         f"Validation {len(val_w)} weeks ({val_w[0]}..{val_w[-1]}), test {len(test_w)} weeks ({test_w[0]}..{test_w[-1]}). "
         f"Retrain every {args.retrain_every} weeks, expanding window, h-row embargo. IC = weekly Spearman "
         "(timing skill within each week, independent of drift); t = mean/std*sqrt(weeks). "
         "Phase 1 bar: val net >= +12.56% and Sharpe >= 2.43 (d0).\n"]

    L.append("## Noise calibration (pure-noise features, validation)\n")
    L.append("| feature | h | IC | t |")
    L.append("|---|---|---|---|")
    for k, v in uni.items():
        if v["feature"].startswith("noise_"):
            L.append(f"| {v['feature']} | {v['h']} | {v['ic_mean']:+.4f} | {v['ic_t']:+.2f} |")

    for hz in HORIZONS:
        rows = sorted([v for v in uni.values() if v["h"] == hz], key=lambda v: abs(v["ic_t"]), reverse=True)
        L.append(f"\n## Top univariate features, h={hz} (validation; sign stable = same sign in both halves)\n")
        L.append("| feature | IC | t | % weeks IC>0 | IC 1st half | IC 2nd half | stable |")
        L.append("|---|---|---|---|---|---|---|")
        for v in rows[:12]:
            stable = "yes" if np.sign(v["ic_mean_h1"]) == np.sign(v["ic_mean_h2"]) else "no"
            L.append(f"| {v['feature']} | {v['ic_mean']:+.4f} | {v['ic_t']:+.2f} | {v['ic_pos_pct']:.0f} | "
                     f"{v['ic_mean_h1']:+.4f} | {v['ic_mean_h2']:+.4f} | {stable} |")
        n_sig = sum(1 for v in rows if abs(v["ic_t"]) > 2 and not v["feature"].startswith("noise_"))
        L.append(f"\n{n_sig} of {len(rows) - 3} real features have |t| > 2 at h={hz} (about {0.05 * (len(rows) - 3):.1f} expected by chance).")

    L.append("\n## RL observation audit (the agent's own min-max features), validation IC t-stats\n")
    L.append("| feature | t h=1 | t h=4 | t h=16 |")
    L.append("|---|---|---|---|")
    for col in MARKET_FEATURE_COLUMNS:
        L.append(f"| rl_{col} | " + " | ".join(f"{uni[f'rl_{col}|h{hz}']['ic_t']:+.2f}" for hz in HORIZONS) + " |")

    L.append("\n## Walk-forward models (validation)\n")
    L.append("| model | IC | t | %wk+ | IC 1st/2nd half | hit % | ls net% d0 | ls Sharpe d0 | ls trades | long net% d0 | long Sharpe d0 | long exp | long net% d1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, r in models.items():
        ic = r["val_ic"]
        L.append(f"| {k} | {ic['ic_mean']:+.4f} | {ic['ic_t']:+.2f} | {ic['ic_pos_pct']:.0f} | {r['val_ic_h1']:+.4f}/{r['val_ic_h2']:+.4f} | "
                 f"{r['val_hit']:.1f} | {r['ls_d0_val']['net_profit_pct']:+.2f} | {r['ls_d0_val']['sharpe']:.2f} | "
                 f"{int(r['ls_d0_val']['trade_count'])} | {r['long_d0_val']['net_profit_pct']:+.2f} | "
                 f"{r['long_d0_val']['sharpe']:.2f} | {r['long_val_exposure']:.2f} | {r['long_d1_val']['net_profit_pct']:+.2f} |")

    L.append("\n## Test (revealed only for the top-2 validation-Sharpe trading configs and top-2 validation-IC models)\n")
    L.append("| config | test net% d0 | test Sharpe d0 | test maxDD d0 | test net% d1 |")
    L.append("|---|---|---|---|---|")
    for k, v in revealed.items():
        L.append(f"| {k} | {v['d0']['net_profit_pct']:+.2f} | {v['d0']['sharpe']:.2f} | {v['d0']['max_drawdown_pct']:.2f} | {v['d1']['net_profit_pct']:+.2f} |")
    L.append("\n| model | test IC | test t | %wk+ |")
    L.append("|---|---|---|---|")
    for k, v in test_ic.items():
        L.append(f"| {k} | {v['ic_mean']:+.4f} | {v['ic_t']:+.2f} | {v['ic_pos_pct']:.0f} |")

    md = "\n".join(L) + "\n"
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write(md)
    print("\n" + md)
    print(f"Wrote {out}/report.md")


if __name__ == "__main__":
    main()
