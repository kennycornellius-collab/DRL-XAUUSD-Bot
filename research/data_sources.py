"""
Loaders for the external data in data/external/ (all gitignored; see progress.md for how
it was obtained):

- data/external/histdata/HISTDATA_COM_ASCII_<SYM>_M1<period>.zip: free HistData.com 1-minute
  bars for XAUUSD (2009-03..), XAGUSD (2009-05..), UDXUSD (US dollar index, 2010-11..).
  Timestamps are EST *without* daylight saving (fixed UTC-5, per HistData's spec), so
  UTC = stamp + 5h, all year. Volume is always 0 in these files.
- data/external/fred/fred_<ID>.csv: FRED daily series (DFII10 10y real yield, DGS10 10y
  nominal yield, DTWEXBGS broad trade-weighted dollar, VIXCLS VIX close). '.' = missing.

Usage:
    python -m research.data_sources            # build the cached parquet/CSV files below
Outputs (cached, gitignored):
    data/external/m1_<sym>.parquet   (UTC-indexed M1 OHLC)
    data/xauusd_m5_histdata.csv      (UTC M5 bars in data.csv's format, for prepare_data)
"""
import glob
import os
import re
import zipfile

import numpy as np
import pandas as pd

HIST_DIR = "data/external/histdata"
FRED_DIR = "data/external/fred"
SYMBOLS = ["XAUUSD", "XAGUSD", "UDXUSD"]


def load_m1(sym: str, use_cache: bool = True) -> pd.DataFrame:
    cache = f"data/external/m1_{sym.lower()}.parquet"
    if use_cache and os.path.exists(cache):
        return pd.read_parquet(cache)
    parts = []
    for f in sorted(glob.glob(os.path.join(HIST_DIR, f"HISTDATA_COM_ASCII_{sym}_M1*.zip"))):
        z = zipfile.ZipFile(f)
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        d = pd.read_csv(z.open(name), sep=";", header=None,
                        names=["ts", "open", "high", "low", "close", "volume"],
                        dtype={"ts": str})
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    ts = pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S") + pd.Timedelta(hours=5)  # fixed EST -> UTC
    df.index = pd.DatetimeIndex(ts).tz_localize("UTC")
    df = df[["open", "high", "low", "close"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    try:
        df.to_parquet(cache)
    except Exception:  # pyarrow may be missing; caching is optional
        pass
    return df


def resample_ohlc(m1: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = m1.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"})
    # Activity proxy: number of M1 bars in the period (HistData has no volume).
    out["volume"] = m1["close"].resample(rule, label="left", closed="left").count()
    return out.dropna(subset=["close"])


def daily_close(m1: pd.DataFrame, cutoff_hour_utc: int = 21) -> pd.Series:
    """Close at a fixed daily cutoff (default 21:00 UTC ~ NY 4-5pm), i.e. the last M1
    close before cutoff_hour_utc on each weekday. Labelled by the calendar date of the cutoff."""
    s = m1["close"]
    shifted = s.copy()
    shifted.index = shifted.index + pd.Timedelta(hours=24 - cutoff_hour_utc)  # cutoff -> midnight
    d = shifted.resample("1D").last().dropna()
    d.index = d.index.tz_localize(None).normalize()
    return d[d.index.dayofweek < 5]


def load_fred(series_id: str) -> pd.Series:
    d = pd.read_csv(os.path.join(FRED_DIR, f"fred_{series_id}.csv"))
    d.columns = ["date", series_id]
    d["date"] = pd.to_datetime(d["date"])
    d[series_id] = pd.to_numeric(d[series_id], errors="coerce")
    return d.set_index("date")[series_id].dropna()


def build_m5_csv(out: str = "data/xauusd_m5_histdata.csv") -> str:
    m5 = resample_ohlc(load_m1("XAUUSD"), "5min")
    m5.index.name = "timestamp"
    m5.reset_index().to_csv(out, index=False)
    return out


def main():
    for s in SYMBOLS:
        m1 = load_m1(s, use_cache=False)
        print(f"{s}: {len(m1):,} M1 bars, {m1.index.min()} .. {m1.index.max()}")
    out = build_m5_csv()
    print("wrote", out)


if __name__ == "__main__":
    main()
