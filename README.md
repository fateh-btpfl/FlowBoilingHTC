# FlowBoilingHTC — Pure-ML Deep Ensemble

Trained model and inference code for predicting the **cryogenic flow-boiling heat
transfer coefficient (HTC)** from the CryoPAI study. This release ships the
**pure data-driven Deep Ensemble** (not the physics-assisted / residual variant).

The model is a 5-member probabilistic neural-network ensemble that returns a mean
HTC prediction together with a 95% uncertainty interval.

## Contents

| File | Description |
|------|-------------|
| `denn_htc_pure.pkl` | Self-contained model: ensemble weights + input/output scalers + feature list + metadata. |
| `predict.py` | Loads the pickle, rebuilds the ensemble, and predicts HTC (+95% CI). |
| `example_features.json` | One representative input vector (32 features) for a quick sanity check. |
| `requirements.txt` | Inference dependencies. |

## Install & quick start

```bash
pip install -r requirements.txt

# inspect the model
python predict.py denn_htc_pure.pkl

# predict on the example vector
python -c "import json; from predict import HTCModel; \
m=HTCModel('denn_htc_pure.pkl'); \
f=json.load(open('example_features.json')); \
o=m.predict(f); \
print('HTC = %.1f  (95%% CI %.1f - %.1f) W/m2K' % (o['HTC'][0], o['HTC_lower95'][0], o['HTC_upper95'][0]))"
```

```python
from predict import HTCModel
model = HTCModel("denn_htc_pure.pkl")

features = {...}                 # 32 values, keys == model.feature_order
out = model.predict(features)    # dict of numpy arrays
out["HTC"], out["HTC_lower95"], out["HTC_upper95"]
```

## Model inputs (important)

The network takes **32 features**, in `model.feature_order`:

- **26 dimensionless groups** (REFPROP-derived): `L_D, Re_fo, Re_go, Pr_f, Pr_g,
  We_fo, We_go, Bd, Fr_fo, Fr_go, Su_f, Su_g, Ja, Fa, Co, Ca, Bo, X_tt,
  P_reduced, Rho_ratio, Mu_ratio, k_ratio, Cp_ratio, Sin, xe, gge`
- **6 one-hot fluid flags**: `Fluid_Argon, Fluid_Helium, Fluid_Hydrogen,
  Fluid_Methane, Fluid_Neon, Fluid_Nitrogen` (use `model.build_ohe("Nitrogen")`).

> The model does **not** take raw `G, P, T_sc, x_e` directly. Converting raw
> operating conditions into the dimensionless groups requires fluid properties
> from REFPROP and is a separate feature-engineering step. A public web front-end
> that accepts raw parameters will need that conversion wired in first — this is
> the next milestone, not part of this release.

Supported fluids: LN2, LHe, LAr, LCH4, LNe, LH2.

## Performance (held-out 20% test set, N = 1426)

| Metric | Value |
|--------|-------|
| MAPE | 10.4% |
| R² (log space) | 0.959 |
| Within ±30% | 93.3% |

Architecture (Optuna-selected): 5-member ensemble, 6 hidden layers x 128 neurons,
tanh, Gaussian-NLL loss (each member outputs mean + variance). Exact figures for
this build are embedded in the pickle: `model.bundle['metadata']`. The pure Deep
Ensemble is the most accurate purely data-driven model in the study and
outperforms the best available physical correlation by a wide margin.

## Uncertainty calibration (95% interval)

Empirical coverage and mean relative width, (upper - lower) / measured, of the
95% interval returned by this model on the same held-out test set (N = 1426):

| Subset | N | Coverage (%) | Mean rel. width (%) | MAPE (%) |
|--------|---|--------------|---------------------|----------|
| All | 1426 | 91.2 | 47.6 | 10.4 |
| Earth gravity | 1380 | 90.9 | 45.2 | 10.0 |
| Microgravity (LN2) | 46 | 100.0 | 118.3 | 24.6 |
| Nitrogen | 1254 | 91.2 | 40.6 | 9.4 |
| Helium | 106 | 89.6 | 106.8 | 20.5 |
| Argon | 23 | 100.0 | 53.2 | 7.5 |
| Methane | 23 | 91.3 | 25.5 | 7.8 |
| Hydrogen | 15 | 80.0 | 251.5 | 39.9 |
| Neon | 5 | 100.0 | 22.0 | 4.8 |

The intervals slightly under-cover the nominal 95% (about 91% overall), so read
them as approximate. They widen where the model is least accurate (LH2, LHe,
microgravity) rather than collapsing there. Microgravity coverage is complete
only because the intervals are wide, and it rests on 46 points.

To compute the same table on your own data (a CSV with the 32 input columns,
measured `HTC`, and optionally `Fluid` and `Gravity` in m/s²):

```bash
python calibrate_intervals.py my_data.csv --out calibration.csv
```

## Web app (API + frontend)

`app/` contains a FastAPI service that accepts **raw experimental parameters**
(fluid, orientation, gravity, G, q", P, D, L, x_e, ΔT_sc), converts them to the
26 dimensionless groups through a CoolProp property layer (`app/features.py`,
a validated port of the study's REFPROP pipeline), and returns the predicted
HTC with a 95% uncertainty interval. A minimal single-page frontend is served
at `/`.

```bash
pip install -r requirements-app.txt          # no TensorFlow needed (NumPy engine)
uvicorn app.main:app --reload                # open http://127.0.0.1:8000
```

API:

```bash
curl -X POST http://127.0.0.1:8000/api/predict -H 'Content-Type: application/json' -d '{
  "fluid": "Nitrogen", "orientation": "vertical-up", "gravity": "earth",
  "G": 500, "q": 20000, "P_kpa": 400, "D_mm": 8.5, "L_mm": 680,
  "xe": 0.05, "Tsc": 2.0
}'
```

Responses include the computed dimensionless groups and warnings when the
request falls outside the training envelope (or for neon away from 150 kPa,
where its transport properties are anchored).

**Hosting:** `render.yaml` deploys this as a free web service on
[Render](https://render.com) (New → Blueprint → point at this repo). Any host
that can run `uvicorn app.main:app` works; the NumPy inference engine keeps the
footprint small enough for free tiers.

**Property layer note:** training features were generated with NIST REFPROP;
the app uses CoolProp (redistributable). Agreement is within ~1% across the
training envelope. CoolProp has no neon transport model, so neon viscosity and
conductivity are pinned to REFPROP-derived values at 150 kPa (the pressure of
all neon training data).

## Notes

- The pickle stores raw weight arrays (NumPy) rather than a serialized Keras
  object, so it loads across TensorFlow versions; `predict.py` rebuilds the graph.
- Training data is **not** included in this repository by design.
- Scalable layout: additional models (physics-assisted HTC, CHF, etc.) can be
  added as further `*.pkl` bundles loaded through the same `predict.py` interface.

## Citation

Cite the CryoPAI paper (add reference once published).
