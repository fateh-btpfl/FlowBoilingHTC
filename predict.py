"""
Deep Ensemble inference for the cryogenic flow-boiling heat transfer coefficient.

One interface, two self-contained bundles:

* ``denn_htc_pure.pkl``      pure data-driven ensemble, six cryogens
  (N2, He, Ar, CH4, Ne, H2). Inputs: 26 dimensionless groups + 6 one-hot flags.
* ``denn_htc_residual.pkl``  residual-anchored ensemble, five cryogens
  (N2, He, Ar, CH4, Ne). Inputs: 26 dimensionless groups + 5 one-hot flags, plus
  the Kim et al. (2024) correlation value ``HTC_Kim`` for each point. The network
  predicts ln(HTC / HTC_Kim); the returned HTC is HTC_Kim * exp(mu) and the 95%
  interval is formed in log space and mapped back.

Both bundles store raw weight arrays, so the NumPy engine runs without
TensorFlow. The model does NOT take raw G/P/T; converting raw operating
conditions into the dimensionless groups (and HTC_Kim) is a separate step, see
README and ``app/features.py`` / ``kim_correlation.py``.

Usage
-----
    from predict import HTCModel
    model = HTCModel("denn_htc_pure.pkl")
    out = model.predict(features)          # dict / DataFrame / 2D array, feature_order

    res = HTCModel("denn_htc_residual.pkl")
    out = res.predict(features)            # features also carry "HTC_Kim"
    out = res.predict(features, htc_kim=k) # or pass the correlation value(s) here
    print(out["HTC"], out["HTC_lower95"], out["HTC_upper95"])
"""
import pickle
import numpy as np

try:
    import tensorflow as tf
    _HAS_TF = True
except ImportError:
    _HAS_TF = False  # NumPy fallback engine is used (identical math, no TF needed)


class HTCModel:
    def __init__(self, pkl_path="denn_htc_pure.pkl", backend="auto"):
        """backend: 'auto' (TF if installed, else NumPy), 'tf', or 'numpy'.

        The NumPy engine reproduces the Keras forward pass exactly
        (Dense/tanh chains), so servers can skip the TensorFlow dependency.
        """
        with open(pkl_path, "rb") as f:
            b = pickle.load(f)
        self.bundle = b
        self.arch = b["architecture"]
        self.scaler_X = b["scaler_X"]
        self.scaler_y = b["scaler_y"]
        self.feature_order = b["feature_order"]
        self.cont_features = b["cont_features"]
        self.ohe_cols = b["ohe_cols"]
        self.n_cont = b["n_cont"]
        self.fluids = b["fluids"]
        # "pure" bundles predict HTC directly; "residual" bundles predict
        # ln(HTC / HTC_Kim) and need the correlation value at predict time.
        self.model_type = b.get("model_type", "pure")
        self.anchor_key = b.get("anchor", {}).get("key", "HTC_Kim")
        if backend == "auto":
            backend = "tf" if _HAS_TF else "numpy"
        if backend == "tf" and not _HAS_TF:
            raise ImportError("TensorFlow not installed; use backend='numpy'")
        self.backend = backend
        if backend == "tf":
            self._members = [self._rebuild(w) for w in b["weights"]]
        else:
            self._weights = b["weights"]  # list of [W1,b1,...,Wout,bout] per member

    def _rebuild(self, weights):
        a = self.arch
        inp = tf.keras.Input(shape=(a["input_dim"],))
        x = inp
        for _ in range(a["n_layers"]):
            x = tf.keras.layers.Dense(a["neurons"], activation=a["activation"])(x)
        out = tf.keras.layers.Dense(2, activation="linear")(x)
        m = tf.keras.Model(inp, out)
        m.set_weights(weights)
        return m

    @staticmethod
    def _forward_numpy(weights, X):
        """Keras-equivalent forward pass: tanh hidden layers, linear head."""
        z = X.astype(np.float32)
        n_pairs = len(weights) // 2
        for i in range(n_pairs - 1):
            z = np.tanh(z @ weights[2 * i] + weights[2 * i + 1])
        return z @ weights[-2] + weights[-1]  # (N, 2) = [mu, log_var]

    # ---- input handling -----------------------------------------------------
    def _to_matrix(self, features):
        """Accept a dict, DataFrame, or 2D array; return (N, 32) in feature_order."""
        try:
            import pandas as pd
            if isinstance(features, pd.DataFrame):
                missing = [c for c in self.feature_order if c not in features.columns]
                if missing:
                    raise ValueError(f"Missing feature columns: {missing}")
                return features[self.feature_order].to_numpy(dtype=float)
            if isinstance(features, dict):
                return pd.DataFrame([features])[self.feature_order].to_numpy(dtype=float)
        except ImportError:
            if isinstance(features, dict):
                return np.array([[float(features[c]) for c in self.feature_order]])
        arr = np.asarray(features, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != len(self.feature_order):
            raise ValueError(f"Expected {len(self.feature_order)} columns, got {arr.shape[1]}")
        return arr

    def _scale(self, Xr):
        Z = Xr.copy().astype(float)
        Z[:, : self.n_cont] = self.scaler_X.transform(Xr[:, : self.n_cont])
        return Z.astype(np.float32)

    # ---- prediction ---------------------------------------------------------
    def predict(self, features, htc_kim=None):
        """Return dict of arrays: HTC (mean) and 95% interval [lower, upper].

        For a residual bundle the Kim correlation HTC is taken from `htc_kim`
        if given, else from the "HTC_Kim" key/column of `features`.
        """
        if self.model_type == "residual":
            return self._predict_residual(features, htc_kim)
        X = self._scale(self._to_matrix(features))
        mus, logvars = [], []
        if self.backend == "tf":
            preds = [m.predict(X, verbose=0) for m in self._members]
        else:
            preds = [self._forward_numpy(w, X) for w in self._weights]
        for p in preds:
            mus.append(p[:, 0])
            logvars.append(p[:, 1])
        mus = np.stack(mus)            # (M, N) in scaled space
        logvars = np.stack(logvars)
        mu = mus.mean(0)               # ensemble mean (scaled)
        # total variance = mean(aleatoric) + variance across members (epistemic)
        var = np.exp(np.clip(logvars, -10.0, 5.0)).mean(0) + mus.var(0)
        sd = np.sqrt(var)

        sy_scale = self.scaler_y.scale_[0]
        inv = lambda s: self.scaler_y.inverse_transform(np.asarray(s).reshape(-1, 1)).ravel()
        htc = np.clip(inv(mu), 1.0, None)
        lower = np.clip(inv(mu - 1.96 * sd), 1.0, None)
        upper = inv(mu + 1.96 * sd)
        # sd in physical units (scaler is linear): sd * scaler_y.scale_
        return dict(HTC=htc, HTC_std=sd * sy_scale, HTC_lower95=lower, HTC_upper95=upper)

    # ---- residual (Kim-anchored) bundle ---------------------------------------
    def _anchor(self, features, htc_kim, n):
        if htc_kim is None:
            key = self.anchor_key
            if isinstance(features, dict) and key in features:
                htc_kim = features[key]
            elif hasattr(features, "columns") and key in features.columns:
                htc_kim = features[key].to_numpy(dtype=float)
            else:
                raise ValueError(
                    f"This is a residual model: supply the Kim correlation HTC as "
                    f"features['{key}'] or predict(..., htc_kim=...)"
                )
        kim = np.atleast_1d(np.asarray(htc_kim, dtype=float)).ravel()
        if kim.size == 1 and n > 1:
            kim = np.full(n, kim[0])
        if kim.size != n:
            raise ValueError(f"{self.anchor_key} has {kim.size} values for {n} rows")
        if not np.all(np.isfinite(kim)) or np.any(kim <= 0):
            raise ValueError(f"{self.anchor_key} must be finite and positive")
        return kim

    def _predict_residual(self, features, htc_kim=None):
        """HTC = HTC_Kim * exp(mu), with mu = ensemble mean of ln(HTC/HTC_Kim).

        The 95% interval is mu +/- 1.96 sd in the network's (standardized) log
        space, inverse-scaled and mapped back through HTC_Kim * exp(.). It is
        therefore asymmetric in HTC. HTC_std is the first-order (delta-method)
        HTC-unit equivalent, HTC * ln_std; ln_std is the log-space sd itself.
        """
        Xr = self._to_matrix(features)
        kim = self._anchor(features, htc_kim, Xr.shape[0])
        X = self._scale(Xr)
        if self.backend == "tf":
            preds = [m.predict(X, verbose=0) for m in self._members]
        else:
            preds = [self._forward_numpy(w, X) for w in self._weights]
        mus = np.stack([p[:, 0] for p in preds])        # (M, N), scaled log space
        logvars = np.stack([p[:, 1] for p in preds])
        mu = mus.mean(0)
        sd = np.sqrt(np.exp(np.clip(logvars, -10.0, 5.0)).mean(0) + mus.var(0))

        inv = lambda s: self.scaler_y.inverse_transform(np.asarray(s).reshape(-1, 1)).ravel()
        ln_ratio = inv(mu)
        ln_lo, ln_hi = inv(mu - 1.96 * sd), inv(mu + 1.96 * sd)
        htc = np.clip(kim * np.exp(ln_ratio), 1.0, None)
        lower = np.clip(kim * np.exp(ln_lo), 1.0, None)
        upper = np.clip(kim * np.exp(ln_hi), 1.0, None)
        ln_std = sd * self.scaler_y.scale_[0]
        return dict(HTC=htc, HTC_std=htc * ln_std, HTC_lower95=lower, HTC_upper95=upper,
                    HTC_Kim=kim, ln_ratio=ln_ratio, ln_std=ln_std)

    def build_ohe(self, fluid):
        """Helper: return the one-hot flags (6 pure, 5 residual) for a fluid name."""
        fluid = fluid.capitalize()
        if fluid not in self.fluids:
            raise ValueError(f"fluid must be one of {self.fluids}")
        return {c: (1.0 if c == f"Fluid_{fluid}" else 0.0) for c in self.ohe_cols}


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "denn_htc_pure.pkl"
    model = HTCModel(path)
    print(f"Loaded {model.bundle['model_name']}")
    print(f"  architecture: {model.arch}")
    print(f"  model type: {model.model_type}")
    print(f"  fluids: {model.fluids}")
    print(f"  test metrics: {model.bundle['metadata']}")
    print(f"  expects {len(model.feature_order)} features: {model.feature_order}")
