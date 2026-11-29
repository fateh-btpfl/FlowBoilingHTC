# FlowBoilingHTC: Deep Ensemble models for cryogenic flow-boiling HTC

Trained models and inference code for predicting the **cryogenic flow-boiling heat
transfer coefficient (HTC)** from the CryoPAI study. Two models ship here, both
5-member probabilistic neural-network ensembles that return a mean HTC together
with a 95% uncertainty interval:

| Model | Bundle | Fluids | What the network predicts |
|-------|--------|--------|---------------------------|
| **Residual (Kim-anchored)**, the paper's final model | `denn_htc_residual.pkl` | N2, He, Ar, CH4, Ne (no H2) | ln(HTC / HTC_Kim); prediction = HTC_Kim × exp(network output) |
| **Pure data-driven** | `denn_htc_pure.pkl` | N2, He, Ar, CH4, Ne, H2 | HTC directly |

HTC_Kim is the flow-boiling correlation of Kim et al. (2024), implemented in
`kim_correlation.py`. Use the residual model for the five fluids it covers; use
the pure model for hydrogen.

## Contents

| File | Description |
|------|-------------|
| `denn_htc_residual.pkl` | Residual model: ensemble weights + scalers + feature list + training envelope + metadata. |
| `denn_htc_pure.pkl` | Pure model: same layout. |
| `predict.py` | `HTCModel`: loads either bundle, rebuilds the ensemble (NumPy or TensorFlow), predicts HTC (+95% interval). |
| `kim_correlation.py` | Kim et al. (2024) correlation from raw conditions and saturated fluid properties (no property library inside). |
| `calibrate_intervals.py` | Empirical coverage / width of the 95% interval on your own labelled data, for either bundle. |
| `example_features_residual.json` | One synthetic input vector for the residual model (31 features + `HTC_Kim`). |
| `example_features.json` | One synthetic input vector for the pure model (32 features). |
| `app/` | FastAPI web service + frontend that accepts raw operating conditions. |
| `requirements.txt` | Inference dependencies. |

## Install & quick start

```bash
pip install -r requirements.txt     # TensorFlow is optional: predict.py falls back to NumPy

# inspect a model
python predict.py denn_htc_residual.pkl
python predict.py denn_htc_pure.pkl

# residual model on its example vector (the vector carries HTC_Kim)
python -c "import json; from predict import HTCModel; \
m=HTCModel('denn_htc_residual.pkl'); \
o=m.predict(json.load(open('example_features_residual.json'))); \
print('HTC = %.1f  (95%% CI %.1f to %.1f) W/m2K, Kim = %.1f' % (o['HTC'][0], o['HTC_lower95'][0], o['HTC_upper95'][0], o['HTC_Kim'][0]))"

# pure model on its example vector
python -c "import json; from predict import HTCModel; \
m=HTCModel('denn_htc_pure.pkl'); \
o=m.predict(json.load(open('example_features.json'))); \
print('HTC = %.1f  (95%% CI %.1f to %.1f) W/m2K' % (o['HTC'][0], o['HTC_lower95'][0], o['HTC_upper95'][0]))"
```

### Residual model

```python
from predict import HTCModel
model = HTCModel("denn_htc_residual.pkl")

features = {...}                  # 31 values, keys == model.feature_order, plus "HTC_Kim"
out = model.predict(features)     # or model.predict(X, htc_kim=kim_values)
out["HTC"], out["HTC_lower95"], out["HTC_upper95"]
out["HTC_Kim"], out["ln_ratio"], out["ln_std"]   # anchor, network mean and sd in ln space
```

The network output is mean `mu` and sd `sd` of ln(HTC/HTC_Kim). The returned HTC
is HTC_Kim × exp(mu); the 95% interval is mu ± 1.96 sd formed in log space and
mapped back (HTC_Kim × exp(mu ± 1.96 sd)), so it is asymmetric in HTC.
`HTC_std` is the first-order HTC-unit equivalent, HTC × ln_std.

### Pure model

```python
model = HTCModel("denn_htc_pure.pkl")
features = {...}                  # 32 values, keys == model.feature_order
out = model.predict(features)     # HTC, HTC_std, HTC_lower95, HTC_upper95
```

## Model inputs (important)

Both models take **26 dimensionless groups** (REFPROP-derived in training), in
`model.feature_order`: `L_D, Re_fo, Re_go, Pr_f, Pr_g, We_fo, We_go, Bd, Fr_fo,
Fr_go, Su_f, Su_g, Ja, Fa, Co, Ca, Bo, X_tt, P_reduced, Rho_ratio, Mu_ratio,
k_ratio, Cp_ratio, Sin, xe, gge`, followed by one-hot fluid flags
(`model.build_ohe("Nitrogen")`):

| | Residual model | Pure model |
|---|---|---|
| One-hot flags | 5: `Fluid_Argon, Fluid_Helium, Fluid_Methane, Fluid_Neon, Fluid_Nitrogen` | 6: the same plus `Fluid_Hydrogen` |
| Gravity group `gge` | g_e / g (1 on Earth, about 1e4 in microgravity) | g / g_e (1 on Earth, about 1e-4 in microgravity) |
| Subcooling in `Ja` | measured ΔT_sc if positive, otherwise the subcooling implied by x_e at P (0 for x_e ≥ 0) | ΔT_sc as given |
| Extra input | `HTC_Kim` (Kim et al. 2024 correlation, W/m²K) | none |

The models do **not** take raw `G, q", P, ΔT_sc, x_e` directly. For raw operating
conditions use the web app's property layer (`app/features.py`, CoolProp):
`compute_features(...)` gives the pure model's inputs and
`compute_residual_inputs(...)` gives the residual model's inputs together with
HTC_Kim (from `kim_correlation.py`).

## Performance (held-out 20% test sets)

Both test sets come from an 80/20 split (`train_test_split`, seed 42, stratified
by fluid) of the database each model was trained on.

| Metric | Residual model | Pure model |
|--------|----------------|------------|
| Database | 6970 points, five cryogens | 7126 points, six cryogens |
| Test N | 1394 | 1426 |
| MAPE | 8.64% | 10.4% |
| R² (log space) | 0.973 | 0.959 |
| Within ±30% | 95.3% | 93.3% |

On the residual model's test set the Kim et al. (2024) correlation alone gives
31.0% MAPE.

Architectures: residual, 4 hidden layers × 256 neurons (tanh); pure, 6 hidden
layers × 128 neurons (tanh). Both are 5-member ensembles trained with a
Gaussian negative log-likelihood loss (each member outputs mean + variance).
Exact figures for each build are embedded in the bundle:
`model.bundle['metadata']`.

Both bundles are retrained on the paper's splits. The residual bundle is a
retraining of the paper's tuned residual configuration and gives 8.64% test
MAPE (paper: 8.53%). The pure bundle was tuned and trained separately: it has
6 hidden layers × 128 neurons, against 4 × 128 for the benchmark model reported
in the paper, and gives 10.4% test MAPE (paper: 10.3%).

## Uncertainty calibration (95% interval)

Empirical coverage and mean relative width, (upper - lower) / measured, of the
95% interval on each model's held-out test set.

**Residual model** (N = 1394):

| Subset | N | Coverage (%) | Mean rel. width (%) | MAPE (%) |
|--------|---|--------------|---------------------|----------|
| All | 1394 | 85.2 | 32.7 | 8.6 |
| Earth gravity | 1347 | 85.3 | 30.8 | 8.1 |
| Microgravity (LN2) | 47 | 83.0 | 85.5 | 22.9 |
| Nitrogen | 1255 | 84.9 | 32.0 | 8.6 |
| Helium | 88 | 89.8 | 48.7 | 10.5 |
| Argon | 23 | 91.3 | 27.8 | 7.8 |
| Methane | 23 | 91.3 | 14.7 | 3.2 |
| Neon | 5 | 40.0 | 15.4 | 6.1 |

The residual model's intervals are narrower than the pure model's and
under-cover the nominal 95% (about 85% overall). Multiplying `ln_std` by a single
factor s = 1.69 restores 95% coverage on this test set (mean relative width then
57%); that factor is fitted on the same test points, so treat it as a guide.
The neon row rests on 5 points.

**Pure model** (N = 1426):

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

The pure model's intervals slightly under-cover the nominal 95% (about 91%
overall; s = 1.27 would restore 95%), so read them as approximate. They widen
where the model is least accurate (LH2, LHe, microgravity) rather than
collapsing there. Microgravity coverage is complete only because the intervals
are wide, and it rests on 46 points.

To compute the same table on your own data (a CSV with the input columns,
measured `HTC`, optionally `Fluid` and `Gravity` in m/s², and for the residual
model `HTC_Kim`):

```bash
python calibrate_intervals.py my_data.csv --model denn_htc_residual.pkl --out calibration.csv
python calibrate_intervals.py my_data.csv --model denn_htc_pure.pkl
```

## Web app (API + frontend)

`app/` contains a FastAPI service that accepts **raw experimental parameters**
(fluid, orientation, gravity, G, q", P, D, L, x_e, ΔT_sc), converts them to the
dimensionless groups through a CoolProp property layer (`app/features.py`, a
validated port of the study's REFPROP pipeline), and returns the predicted HTC
with a 95% uncertainty interval. A minimal single-page frontend with a model
selector is served at `/`.

```bash
pip install -r requirements-app.txt          # no TensorFlow needed (NumPy engine)
uvicorn app.main:app --reload                # open http://127.0.0.1:8000
```

API (`"model"` is `"pure"` by default, or `"residual"`):

```bash
curl -X POST http://127.0.0.1:8000/api/predict -H 'Content-Type: application/json' -d '{
  "model": "residual",
  "fluid": "Nitrogen", "orientation": "vertical-up", "gravity": "earth",
  "G": 500, "q": 20000, "P_kpa": 400, "D_mm": 8.5, "L_mm": 680,
  "xe": 0.05, "Tsc": 2.0
}'
```

For `"model": "residual"` the service computes HTC_Kim from the same inputs and
returns it as `HTC_Kim` (plus `Tsc_used_K`, the subcooling used); hydrogen is
rejected with HTTP 422. Omitting `"model"` gives exactly the pure-model response.
Responses include the computed dimensionless groups and warnings when the
request falls outside the training envelope (or for neon away from 150 kPa,
where its transport properties are anchored).

**Hosting:** `render.yaml` deploys this as a free web service on
[Render](https://render.com) (New → Blueprint → point at this repo). Any host
that can run `uvicorn app.main:app` works; the NumPy inference engine keeps the
footprint small enough for free tiers.

**Property layer note:** training features and the training HTC_Kim were
generated with NIST REFPROP; the app uses CoolProp (redistributable). On the
residual model's test set the app layer reproduces the stored HTC_Kim with a
median relative difference below 0.001% and a maximum of 0.11% (neon), and the
26 groups with a maximum difference of 1.25%; the end-to-end test MAPE with
CoolProp inputs is 8.62% versus 8.62% with the stored REFPROP inputs on the
same 1393 points. CoolProp has no neon transport model, so neon viscosity and
conductivity are pinned to REFPROP-derived values at 150 kPa (the pressure of
all neon training data).

## Notes

- The pickles store raw weight arrays (NumPy) rather than serialized Keras
  objects, so they load across TensorFlow versions; `predict.py` rebuilds the graph.
- Training data is **not** included in this repository by design.
- Further models (e.g. CHF) can be added as additional `*.pkl` bundles loaded
  through the same `predict.py` interface and registered in `app/main.py`.

## Citation

Cite the CryoPAI paper (add reference once published). The anchor correlation:
Kim et al. (2024); Kim (2025), Ph.D. dissertation, Purdue University.
