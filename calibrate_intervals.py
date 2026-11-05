"""
Empirical calibration of the 95% prediction intervals returned by HTCModel.

Given a CSV with the 32 model inputs (columns named as in `model.feature_order`)
and the measured HTC, reports the empirical coverage of the 95% interval and its
mean relative width, (upper - lower) / measured * 100, overall and, if the
columns are present, by `Fluid` and by gravity (`Gravity` in m s^-2; points below
5 m s^-2 are counted as microgravity).

Usage
-----
    python calibrate_intervals.py data.csv [--target HTC] [--out calibration.csv]
"""
import argparse
import numpy as np
import pandas as pd

from predict import HTCModel


def calibrate(model, df, target="HTC"):
    y = df[target].to_numpy(dtype=float)
    out = model.predict(df[model.feature_order])
    lo, hi, mu = out["HTC_lower95"], out["HTC_upper95"], out["HTC"]
    covered = (y >= lo) & (y <= hi)
    rel_width = (hi - lo) / y * 100
    ape = np.abs(mu - y) / y * 100

    def row(scope, mask):
        return dict(scope=scope, N=int(mask.sum()),
                    coverage95=covered[mask].mean() * 100,
                    rel_width=rel_width[mask].mean(),
                    MAPE=ape[mask].mean())

    rows = [row("All", np.ones(len(y), bool))]
    if "Gravity" in df.columns:
        micro = df["Gravity"].to_numpy(dtype=float) < 5.0
        rows += [row("Earth", ~micro), row("Microgravity", micro)]
    if "Fluid" in df.columns:
        for fl in sorted(df["Fluid"].unique()):
            rows.append(row(fl, (df["Fluid"] == fl).to_numpy()))
    return pd.DataFrame([r for r in rows if r["N"] > 0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", default="HTC")
    ap.add_argument("--model", default="denn_htc_pure.pkl")
    ap.add_argument("--out")
    a = ap.parse_args()
    table = calibrate(HTCModel(a.model, backend="numpy"), pd.read_csv(a.csv), a.target)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    if a.out:
        table.to_csv(a.out, index=False)
