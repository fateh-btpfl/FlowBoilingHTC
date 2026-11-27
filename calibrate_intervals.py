"""
Empirical calibration of the 95% prediction intervals returned by HTCModel.

Works with either bundle. Given a CSV with the model inputs (columns named as in
`model.feature_order`) and the measured HTC, reports the empirical coverage of
the 95% interval and its mean relative width, (upper - lower) / measured * 100,
overall and, if the columns are present, by `Fluid` and by gravity (`Gravity`
or `Grav` in m s^-2; points below 5 m s^-2 are counted as microgravity).

For the residual bundle (denn_htc_residual.pkl) the CSV must also hold the Kim
et al. (2024) correlation HTC for each row (column `HTC_Kim`, or --kim-col).

It also prints the single sd-scale factor s that would make the interval
mu +/- 1.96 s sd cover 95% of the rows (split-conformal quantile of |z|; z is
formed in the model's native space: HTC for the pure bundle, ln HTC for the
residual bundle).

Usage
-----
    python calibrate_intervals.py data.csv [--target HTC] [--out calibration.csv]
    python calibrate_intervals.py data.csv --model denn_htc_residual.pkl [--kim-col HTC_Kim]
"""
import argparse
import math
import numpy as np
import pandas as pd

from predict import HTCModel


def _gravity(df):
    for c in ("Gravity", "Grav"):
        if c in df.columns:
            return df[c].to_numpy(dtype=float)
    return None


def _conformal_scale(absz, level=0.95, z95=1.96):
    a = np.sort(np.asarray(absz))
    r = min(int(math.ceil((len(a) + 1) * level)), len(a))
    return a[r - 1] / z95


def calibrate(model, df, target="HTC", kim_col="HTC_Kim", return_scale=False):
    y = df[target].to_numpy(dtype=float)
    if model.model_type == "residual":
        if kim_col not in df.columns:
            raise ValueError(f"residual model: column '{kim_col}' (Kim correlation HTC) is required")
        out = model.predict(df[model.feature_order], htc_kim=df[kim_col].to_numpy(dtype=float))
        z = (np.log(y) - np.log(out["HTC_Kim"]) - out["ln_ratio"]) / out["ln_std"]
    else:
        out = model.predict(df[model.feature_order])
        z = (y - out["HTC"]) / out["HTC_std"]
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
    grav = _gravity(df)
    if grav is not None:
        micro = grav < 5.0
        rows += [row("Earth", ~micro), row("Microgravity", micro)]
    if "Fluid" in df.columns:
        for fl in sorted(df["Fluid"].unique()):
            rows.append(row(fl, (df["Fluid"] == fl).to_numpy()))
    table = pd.DataFrame([r for r in rows if r["N"] > 0])
    if return_scale:
        return table, _conformal_scale(np.abs(z))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--target", default="HTC")
    ap.add_argument("--model", default="denn_htc_pure.pkl")
    ap.add_argument("--kim-col", default="HTC_Kim",
                    help="column with the Kim correlation HTC (residual model only)")
    ap.add_argument("--out")
    a = ap.parse_args()
    table, s = calibrate(HTCModel(a.model, backend="numpy"), pd.read_csv(a.csv), a.target,
                         a.kim_col, return_scale=True)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\nsd-scale factor restoring 95% coverage on these rows: s = {s:.3f}")
    if a.out:
        table.to_csv(a.out, index=False)
