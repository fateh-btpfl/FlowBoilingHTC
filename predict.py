"""
Pure-ML Deep Ensemble — cryogenic flow-boiling HTC inference.

Loads the self-contained pickle (denn_htc_pure.pkl), rebuilds the 5-member
probabilistic ensemble from stored weights, and predicts the heat transfer
coefficient (HTC, W m^-2 K^-1) with a 95% uncertainty interval.

The model expects 26 dimensionless groups (REFPROP-derived) plus 6 one-hot
fluid flags -- 32 inputs total, in `bundle['feature_order']`. It does NOT take
raw G/P/T; converting raw operating conditions into the dimensionless groups is
a separate feature-engineering step (see README).

Usage
-----
    from predict import HTCModel
    model = HTCModel("denn_htc_pure.pkl")

    # features: dict / DataFrame / 2D array with the 32 columns in feature_order
    out = model.predict(features)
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
    def predict(self, features):
        """Return dict of arrays: HTC (mean) and 95% interval [lower, upper]."""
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

    def build_ohe(self, fluid):
        """Helper: return the 6 one-hot flags for a fluid name."""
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
    print(f"  test metrics: {model.bundle['metadata']}")
    print(f"  expects {len(model.feature_order)} features: {model.feature_order}")
