"""
Convert a raw OHLCV CSV (timestamp, open, high, low, close, volume) to UTC timestamps.

The source timezone must be stated explicitly. The original version of this script just
labelled the raw timestamps as UTC without converting. Broker/MT5 exports are in *server
time* (often EET/EEST, UTC+2/+3 with EU daylight saving), so the resulting data.csv was
1 hour off for ~7 months a year. Never assume a feed is UTC; check it against a known-UTC
source (see research/data_sources.py, which builds the canonical HistData-based file).

Usage:
    python tools/converter.py input.csv --source-tz Europe/Athens [-o output.csv]
    python tools/converter.py input.csv --source-tz UTC              # only if it really is UTC
    python tools/converter.py input.csv --source-tz Etc/GMT+5         # fixed UTC-5 (note: sign is inverted in Etc/ names)

--source-tz accepts any IANA name. DST-aware zones handle the fall-back hour with
ambiguous="infer" (needs a contiguous, sorted series) and drop the non-existent
spring-forward hour.
"""
import argparse

import pandas as pd


def convert(input_file: str, output_file: str, source_tz: str, fmt: str = None) -> None:
    df = pd.read_csv(input_file)
    ts = pd.to_datetime(df["timestamp"], format=fmt)
    if ts.dt.tz is not None:
        raise SystemExit("Timestamps already carry a timezone; convert with tz_convert instead of this script.")
    if not ts.is_monotonic_increasing:
        raise SystemExit("Timestamps must be sorted ascending (needed to resolve the DST fall-back hour).")
    local = ts.dt.tz_localize(source_tz, ambiguous="infer", nonexistent="NaT")
    df["timestamp"] = local.dt.tz_convert("UTC")
    dropped = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    df.to_csv(output_file, index=False)
    print(f"Converted {len(df):,} rows from {source_tz} to UTC -> {output_file}"
          + (f" ({dropped} non-existent DST-gap rows dropped)" if dropped else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--source-tz", required=True, help="IANA timezone of the raw timestamps, e.g. Europe/Athens, UTC")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--format", default=None, help="strptime format of the raw timestamp, e.g. '%%Y-%%m-%%d %%H:%%M'")
    args = ap.parse_args()
    convert(args.input, args.output or args.input.replace(".csv", "_utc.csv"), args.source_tz, args.format)


if __name__ == "__main__":
    main()
