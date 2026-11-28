"""
Standalone backtester (no RL, no SB3 models): turns a per-bar target-position series into
the same walk-forward weekly equity curve, segment split and tearsheet metrics that
xau.py::run_wfo_pipeline reports for the SAC agent, so baselines and the agent sit on
one scoreboard.

Mirrors XAUEnv's accounting exactly (see research/parity_check.py, which replays the same
positions through the real XAUEnv and asserts identical results):
- Position units: 1.0 == 1 oz of gold. PnL is position * price change in $, on a $10k
  starting balance (so full size is only ~0.2-0.45x notional exposure over 2023-26).
- Spread: $0.30 * |new position|, charged only when opening from flat or reversing
  direction (resizing in the same direction and closing to flat are free).
- Deadzone: |target| <= 0.3 is flat, otherwise the target value is the position size.
- Each ISO week is its own episode: flat at the start, everything closed at the end,
  balance and peak carried across weeks, 20% drawdown from peak stops the rest of
  the week.
- Pretrain weeks (first 26) are skipped; walk-forward weeks with < 50 rows are skipped;
  the first 79 walk-forward weeks are validation, the rest test.

Execution timing (`delay`):
- delay=1 ("env" timing, the default for parity): the target decided from row k's data
  earns the move close[k+1] -> close[k+2]. That's how XAUEnv.step() actually works: the
  position earning step k's move is the one decided on the *previous* step. Also matches
  the env's quirk that each week's final bar move is never earned.
- delay=0 ("live" timing): the target decided at row k's close earns close[k] ->
  close[k+1]. That's what mt5bridge.py does live (decide at candle close, trade at once).
  Closing at the week's last close, every move in the week is earned.
Signals must only use information available at row k's close (no lookahead). That's
the caller's responsibility; research/baselines.py builds every signal causally.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from xau import build_segment_metrics

SPREAD_PER_UNIT = 0.30
DEADZONE = 0.3
INITIAL_BALANCE = 10_000.0
DD_STOP = 0.20


@dataclass
class WeekSplit:
    walk_forward_weeks: List[str]
    validation_weeks: set
    test_weeks: set
    # week label -> (start_row, end_row_exclusive) into the prepared df
    row_ranges: Dict[str, tuple] = field(default_factory=dict)


def split_weeks(df: pd.DataFrame, pretrain_weeks_count: int = 26, val_weeks_count: int = 79,
                min_week_rows: int = 50) -> WeekSplit:
    """Same split as run_wfo_pipeline. Weeks are sorted labels; rows within a week are
    contiguous because df is time-sorted."""
    weeks = sorted(df["week_label"].unique())
    wf = weeks[pretrain_weeks_count:]
    labels = df["week_label"].to_numpy()
    ranges: Dict[str, tuple] = {}
    # contiguous run boundaries
    change = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(labels)]])
    for s, e in zip(starts, ends):
        lab = labels[s]
        assert lab not in ranges, f"week {lab} is not contiguous in df"
        ranges[lab] = (int(s), int(e))
    kept = [w for w in wf if ranges[w][1] - ranges[w][0] >= min_week_rows]
    return WeekSplit(
        walk_forward_weeks=kept,
        validation_weeks=set(wf[:val_weeks_count]),
        test_weeks=set(wf[val_weeks_count:]),
        row_ranges=ranges,
    )


def _apply_deadzone(target: np.ndarray) -> np.ndarray:
    t = np.clip(np.asarray(target, dtype=np.float64), -1.0, 1.0)
    return np.where(np.abs(t) > DEADZONE, t, 0.0)


def simulate_week(close: np.ndarray, target: np.ndarray, balance: float, peak: float,
                  week_label: str, delay: int = 1, spread: float = SPREAD_PER_UNIT) -> Dict[str, Any]:
    """One week. `target` is aligned with `close` (one decision per row); only the first
    len(close)-1 decisions are used (the env takes n-1 steps per n-row week)."""
    n = len(close)
    steps = n - 1
    position = 0.0
    ep_pnl = 0.0
    trades: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    for k in range(steps):
        new_pos = target[k]
        pos_before = position
        d_before = np.sign(pos_before)
        d_after = np.sign(new_pos)
        sc = spread * abs(new_pos) if (d_after != 0 and d_after != d_before) else 0.0

        if delay == 1:
            nxt = close[k + 1] if k + 1 < steps else close[k]  # env: final step earns nothing
            price_pnl = pos_before * (nxt - close[k])
            earn_dir = d_before
        else:
            price_pnl = new_pos * (close[k + 1] - close[k])
            earn_dir = d_after

        step_ret = price_pnl - sc
        balance += step_ret
        ep_pnl += step_ret
        if balance > peak:
            peak = balance
        dd = (peak - balance) / peak if peak > 0 else 0.0
        position = new_pos

        # Trade bookkeeping, same grouping-by-direction rule as xau.rollout_week.
        if delay == 1:
            if d_before != 0 and cur is not None:
                cur["pnl"] += price_pnl
                cur["duration"] += 1
            if d_after != d_before:
                if cur is not None:
                    trades.append(cur)
                    cur = None
                if d_after != 0:
                    cur = {"week": week_label, "direction": int(d_after), "pnl": -sc, "duration": 0}
        else:
            if d_after != d_before:
                if cur is not None:
                    trades.append(cur)
                    cur = None
                if d_after != 0:
                    cur = {"week": week_label, "direction": int(d_after), "pnl": -sc, "duration": 0}
            if earn_dir != 0 and cur is not None:
                cur["pnl"] += price_pnl
                cur["duration"] += 1

        if dd > DD_STOP:
            break

    if cur is not None:
        trades.append(cur)
    return {"ep_pnl": ep_pnl, "balance": balance, "peak": peak, "trades": trades}


def run_backtest(df: pd.DataFrame, target: np.ndarray, split: WeekSplit, delay: int = 1,
                 spread: float = SPREAD_PER_UNIT) -> Dict[str, Any]:
    """target: per-row target position for the whole prepared df (NaN -> flat)."""
    target = _apply_deadzone(np.nan_to_num(np.asarray(target, dtype=np.float64)))
    close = df["close"].to_numpy()
    opens = df["open"].to_numpy()

    curve = [INITIAL_BALANCE]
    peak = INITIAL_BALANCE
    weeks_done: List[str] = []
    weekly_pnl: List[float] = []
    weekly_ret: List[float] = []
    w_open: List[float] = []
    w_close: List[float] = []
    trades: List[Dict[str, Any]] = []

    for w in split.walk_forward_weeks:
        s, e = split.row_ranges[w]
        start_bal = curve[-1]
        r = simulate_week(close[s:e], target[s:e], start_bal, peak, w, delay=delay, spread=spread)
        peak = r["peak"]
        curve.append(start_bal + r["ep_pnl"])
        weeks_done.append(w)
        weekly_pnl.append(r["ep_pnl"])
        weekly_ret.append(r["ep_pnl"] / start_bal if start_bal else 0.0)
        w_open.append(float(opens[s]))
        w_close.append(float(close[e - 1]))
        trades.extend(r["trades"])

    return _segment(curve, weeks_done, weekly_pnl, weekly_ret, w_open, w_close, trades, split)


def _segment(curve, weeks_done, weekly_pnl, weekly_ret, w_open, w_close, trades, split: WeekSplit):
    """Same validation/test slicing as run_wfo_pipeline."""
    out: Dict[str, Any] = {
        "equity_curve": curve, "weeks": weeks_done, "weekly_pnl": weekly_pnl,
        "full": build_segment_metrics(curve, weekly_ret, weekly_pnl, trades, w_open[0], w_close[-1]),
    }
    for name, wset in (("validation", split.validation_weeks), ("test", split.test_weeks)):
        seg_curve, seg_ret, seg_pnl, o, c = None, [], [], None, None
        prev_bal = curve[0]
        for w, bal, wr, wp, wo, wc in zip(weeks_done, curve[1:], weekly_ret, weekly_pnl, w_open, w_close):
            if w in wset:
                if seg_curve is None:
                    seg_curve = [prev_bal]
                    o = wo
                seg_curve.append(bal)
                seg_ret.append(wr)
                seg_pnl.append(wp)
                c = wc
            prev_bal = bal
        if seg_curve and len(seg_curve) > 1:
            seg_trades = [t for t in trades if t["week"] in wset]
            out[name] = build_segment_metrics(seg_curve, seg_ret, seg_pnl, seg_trades, o, c)
    return out
