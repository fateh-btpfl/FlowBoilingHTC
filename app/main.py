"""
FlowBoilingHTC web API.

FastAPI service that turns raw experimental parameters into the model's 26
dimensionless groups (CoolProp property layer, see features.py) and returns the
Deep Ensemble HTC prediction with a 95% uncertainty interval. Also serves the
static frontend from app/static/.

Two models: "pure" (default; six cryogens) and "residual" (five cryogens, no
hydrogen), which predicts a log-correction to the Kim et al. (2024) correlation;
for it the API also computes the correlation value (kim_correlation.py) and
returns it as HTC_Kim.

Run locally:
    uvicorn app.main:app --reload
Endpoints:
    GET  /api/health
    GET  /api/models
    POST /api/predict
"""
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from predict import HTCModel               # noqa: E402
from app.features import (                 # noqa: E402
    FLUIDS, ORIENTATIONS, G_EARTH, G_MICRO, NEON_ANCHOR_P_KPA, RESIDUAL_FLUIDS,
    compute_features, compute_residual_inputs,
)

# ---- model registry (add future models/studies here) ------------------------
MODEL_REGISTRY = {
    "denn-pure-htc": {
        "path": REPO_ROOT / "denn_htc_pure.pkl",
        "name": "Deep Ensemble (pure ML) — flow boiling HTC",
        "target": "HTC [W/m2K]",
    },
    "denn-residual-htc": {
        "path": REPO_ROOT / "denn_htc_residual.pkl",
        "name": "Deep Ensemble (residual on Kim et al. 2024 correlation), flow boiling HTC; "
                "N2, He, Ar, CH4, Ne",
        "target": "HTC [W/m2K]",
    },
}
# short "model" names accepted by /api/predict -> registry ids
MODEL_ALIASES = {"pure": "denn-pure-htc", "residual": "denn-residual-htc"}
_loaded: dict = {}


def get_model(model_id: str) -> HTCModel:
    if model_id not in MODEL_REGISTRY:
        raise HTTPException(404, f"unknown model '{model_id}'; see /api/models")
    if model_id not in _loaded:
        _loaded[model_id] = HTCModel(str(MODEL_REGISTRY[model_id]["path"]), backend="numpy")
    return _loaded[model_id]


# ---- request / response schemas ---------------------------------------------
class PredictRequest(BaseModel):
    fluid: str = Field(..., description=f"one of {sorted(FLUIDS)}")
    G: float = Field(..., gt=0, description="mass flux [kg/m2 s]")
    q: float = Field(..., gt=0, description="wall heat flux [W/m2]")
    P_kpa: float = Field(..., gt=0, description="local pressure [kPa]")
    D_mm: float = Field(..., gt=0, description="tube inner diameter [mm]")
    L_mm: float = Field(..., gt=0, description="heated length [mm]")
    xe: float = Field(0.0, ge=-0.5, le=1.0, description="thermodynamic equilibrium quality")
    Tsc: float = Field(0.0, ge=-1.0, le=50.0, description="inlet subcooling [K]")
    orientation: str = Field("vertical-up", description=f"one of {sorted(ORIENTATIONS)}")
    gravity: Union[str, float] = Field("earth", description="'earth', 'microgravity', or g in m/s2")
    model_id: str = Field("denn-pure-htc")
    model: Optional[str] = Field(
        None, description="'pure' (default, six fluids) or 'residual' (Kim-anchored, no hydrogen)")


def _resolve_gravity(gravity) -> float:
    if isinstance(gravity, str):
        key = gravity.lower()
        if key == "earth":
            return G_EARTH
        if key in ("microgravity", "micro", "ug"):
            return G_MICRO
        try:
            return float(gravity)
        except ValueError:
            raise HTTPException(422, "gravity must be 'earth', 'microgravity', or a number [m/s2]")
    return float(gravity)


def _resolve_model_id(req) -> str:
    if req.model is None:
        return req.model_id
    key = req.model.strip().lower()
    if key not in MODEL_ALIASES:
        raise HTTPException(422, f"model must be one of {sorted(MODEL_ALIASES)}")
    return MODEL_ALIASES[key]


app = FastAPI(title="FlowBoilingHTC API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/models")
def models():
    return {
        mid: {"name": m["name"], "target": m["target"]}
        for mid, m in MODEL_REGISTRY.items()
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.fluid not in FLUIDS:
        raise HTTPException(422, f"fluid must be one of {sorted(FLUIDS)}")
    if req.orientation not in ORIENTATIONS:
        raise HTTPException(422, f"orientation must be one of {sorted(ORIENTATIONS)}")
    g = _resolve_gravity(req.gravity)
    model_id = _resolve_model_id(req)
    residual = model_id == "denn-residual-htc"
    if residual and req.fluid not in RESIDUAL_FLUIDS:
        raise HTTPException(
            422,
            f"The residual model covers {', '.join(RESIDUAL_FLUIDS)} only; "
            f"{req.fluid} is not supported. Use model 'pure' for {req.fluid}.",
        )

    if residual:
        try:
            feats, props, htc_kim, tsc_used = compute_residual_inputs(
                req.fluid, G=req.G, q=req.q, P_kpa=req.P_kpa, D_mm=req.D_mm, L_mm=req.L_mm,
                xe=req.xe, Tsc=req.Tsc, g=g, angle_deg=ORIENTATIONS[req.orientation],
            )
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # CoolProp out-of-range etc.
            raise HTTPException(422, f"property evaluation failed: {e}")
        if not (np.isfinite(htc_kim) and htc_kim > 0):
            raise HTTPException(422, "Kim correlation could not be evaluated for these inputs")
    else:
        try:
            feats, props = compute_features(
                req.fluid, G=req.G, q=req.q, P_kpa=req.P_kpa, D_mm=req.D_mm, L_mm=req.L_mm,
                xe=req.xe, Tsc=req.Tsc, g=g, angle_deg=ORIENTATIONS[req.orientation],
            )
        except ValueError as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # CoolProp out-of-range etc.
            raise HTTPException(422, f"property evaluation failed: {e}")

    model = get_model(model_id)
    row = dict(feats)
    row.update({c: 0.0 for c in model.ohe_cols})
    row[f"Fluid_{req.fluid}"] = 1.0
    out = model.predict(row, htc_kim=htc_kim) if residual else model.predict(row)

    # extrapolation check: outside the training min/max range (stored in the pkl)
    warnings = []
    fmin = model.bundle.get("feature_min")
    fmax = model.bundle.get("feature_max")
    if fmin and fmax:
        far = []
        for c in model.cont_features:
            lo, hi = fmin[c], fmax[c]
            pad = 0.05 * (hi - lo)
            if not (lo - pad <= feats[c] <= hi + pad):
                far.append(c)
    else:  # fallback: z-score screen
        x = np.array([feats[c] for c in model.cont_features])
        z = (x - model.scaler_X.mean_) / model.scaler_X.scale_
        far = [c for c, zz in zip(model.cont_features, z) if abs(zz) > 4.0]
    if far:
        warnings.append(
            "Input lies outside the training envelope for: " + ", ".join(far)
            + ". Prediction is an extrapolation; treat with caution."
        )
    if req.fluid == "Neon" and abs(req.P_kpa - NEON_ANCHOR_P_KPA) > 0.25 * NEON_ANCHOR_P_KPA:
        warnings.append(
            f"All neon training data is at ~{NEON_ANCHOR_P_KPA:.0f} kPa; neon transport "
            "properties are anchored there. Prediction away from that pressure is unreliable."
        )

    result = {
        "model_id": model_id,
        "HTC": round(float(out["HTC"][0]), 1),
        "HTC_lower95": round(float(out["HTC_lower95"][0]), 1),
        "HTC_upper95": round(float(out["HTC_upper95"][0]), 1),
        "units": "W/m2K",
        "T_sat_K": round(float(props["T_sat"]), 2),
        "features": {k: float(v) for k, v in feats.items()},
        "warnings": warnings,
    }
    if residual:
        result["model"] = "residual"
        result["HTC_Kim"] = round(float(htc_kim), 1)
        result["Tsc_used_K"] = round(float(tsc_used), 3)
    return result


# static frontend (must be mounted last so /api/* wins)
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
