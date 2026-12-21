"""
fte_models.py — model registry shared by local runs and the Colab v6 notebook.

Every model exposes fit(X, y, sample_weight, X_val, y_val) and predict_proba(X).
Families: ET, RF, HGB, MLP (scikit-learn); XGB, LGBM (optional packages); FTT (TensorFlow/Keras).
Neural families (MLP, FTT) receive quantile-normalised inputs (Gorishniy et al., 2021); the
v5 pipeline fed RobustScaler outputs reaching |x| = 1e8 to the Transformer.
"""
import numpy as np
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import f1_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier

# Hyperparameter grids searched on the dedicated tuning split (seed 0), 4 configurations per family.
GRIDS = {
    "HGB": [dict(learning_rate=lr, max_leaf_nodes=l, max_iter=300, l2_regularization=1e-4) for lr in (0.05, 0.1) for l in (31, 63)],
    "ET": [dict(n_estimators=200, max_features=mf, min_samples_leaf=ml) for mf in ("sqrt", 0.3) for ml in (1, 2)],
    "RF": [dict(n_estimators=200, max_features=mf, min_samples_leaf=ml) for mf in ("sqrt", 0.3) for ml in (1, 2)],
    "MLP": [dict(hidden_layer_sizes=h, alpha=a) for h in ((256, 128), (512, 256, 128)) for a in (1e-4, 1e-3)],
    "XGB": [dict(n_estimators=500, max_depth=d, learning_rate=lr, subsample=0.85, colsample_bytree=0.85) for d in (6, 10) for lr in (0.05, 0.1)],
    "LGBM": [dict(n_estimators=500, num_leaves=l, learning_rate=lr, subsample=0.85, subsample_freq=1, colsample_bytree=0.85) for l in (31, 63) for lr in (0.05, 0.1)],
    "FTT": [dict(n_blocks=b, learning_rate=lr) for b in (2, 3) for lr in (3e-4, 1e-3)],
}


def _tup(c):
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in c.items()}


class Wrapped:
    """Uniform interface around each family."""

    def __init__(self, family, cfg, seed):
        self.family, self.cfg, self.seed = family, _tup(cfg), seed
        self.qt = None

    def _q(self, X):
        return self.qt.transform(X) if self.qt is not None else X

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None, class_weight=None):
        f, c, s = self.family, self.cfg, self.seed
        if f in ("MLP", "FTT"):
            self.qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, subsample=200000, random_state=s).fit(X)
        if f == "HGB":
            self.m = HistGradientBoostingClassifier(random_state=s, **c).fit(X, y, sample_weight=sample_weight)
        elif f == "ET":
            self.m = ExtraTreesClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=s, **c).fit(X, y)
        elif f == "RF":
            self.m = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=s, **c).fit(X, y)
        elif f == "MLP":
            self.m = MLPClassifier(early_stopping=True, n_iter_no_change=8, max_iter=150, batch_size=512, random_state=s, **c)
            import inspect
            if "sample_weight" not in inspect.signature(self.m.fit).parameters:
                raise RuntimeError("MLPClassifier.fit needs sample_weight (scikit-learn >= 1.7). "
                                   "Run the first notebook cell, which installs scikit-learn 1.8.0 and restarts the runtime.")
            self.m.fit(self._q(X), y, sample_weight=sample_weight)
        elif f == "XGB":
            from xgboost import XGBClassifier
            self.m = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
                                   random_state=s, n_jobs=-1, **c).fit(X, y, sample_weight=sample_weight)
        elif f == "LGBM":
            from lightgbm import LGBMClassifier
            self.m = LGBMClassifier(class_weight=class_weight, random_state=s, n_jobs=-1, verbose=-1, **c).fit(X, y)
        elif f == "FTT":
            self.m = FTTransformer(n_features=X.shape[1], n_classes=int(np.max(y)) + 1, seed=s, **c)
            self.m.fit(self._q(X), y, sample_weight, self._q(X_val), y_val)
        return self

    def predict_proba(self, X):
        return np.asarray(self.m.predict_proba(self._q(X)), dtype=np.float64)


# ---------------------------------------------------------------------------------------------
# Feature-Token Transformer (v6). Changes relative to v5, each motivated by the v5 diagnosis:
#  * quantile-normal inputs (v5 fed values up to 1e8);
#  * tokenizer z_j = x_j * W_j + b_j  (v5 added a second per-feature vector e_j that is not
#    identifiable from b_j; b_j already encodes feature identity);
#  * learnable [CLS] token read out by the head, as in FT-Transformer (v5: avg+max pooling);
#  * FT-Transformer-style dropout (attention 0.2, FFN 0.1, residual 0.0) instead of 0.25 everywhere;
#  * cosine learning-rate decay with linear warm-up (v5's ReduceLROnPlateau with patience 2 on a
#    noisy Macro-F1 decayed the LR to 1.6e-6 by epoch 20, and training accuracy plateaued at 0.83);
#  * early stopping on validation Macro-F1 with patience 10, max 60 epochs, batch 512.
# ---------------------------------------------------------------------------------------------
class FTTransformer:
    def __init__(self, n_features, n_classes, n_blocks=3, d=64, heads=8, learning_rate=3e-4,
                 weight_decay=1e-5, epochs=60, batch_size=512, patience=10, warmup_epochs=2, seed=42):
        self.p = dict(n_features=n_features, n_classes=n_classes, n_blocks=n_blocks, d=d, heads=heads,
                      lr=learning_rate, wd=weight_decay, epochs=epochs, bs=batch_size, patience=patience,
                      warmup=warmup_epochs, seed=seed)

    def _build(self, steps_per_epoch):
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
        p = self.p
        tf.keras.utils.set_random_seed(p["seed"])

        class Tokenizer(layers.Layer):
            def build(self, shape):
                n = int(shape[-1])
                self.W = self.add_weight(name="W", shape=(n, p["d"]), initializer="glorot_uniform")
                self.b = self.add_weight(name="b", shape=(n, p["d"]), initializer="glorot_uniform")
                self.cls = self.add_weight(name="cls", shape=(1, 1, p["d"]), initializer="glorot_uniform")

            def call(self, x):
                tok = tf.expand_dims(x, -1) * tf.expand_dims(tf.convert_to_tensor(self.W), 0) + tf.expand_dims(tf.convert_to_tensor(self.b), 0)
                cls = tf.tile(tf.convert_to_tensor(self.cls), [tf.shape(x)[0], 1, 1])
                return tf.concat([cls, tok], axis=1)

        inp = keras.Input((p["n_features"],))
        h = Tokenizer()(inp)
        for i in range(p["n_blocks"]):
            a = layers.LayerNormalization(epsilon=1e-6)(h) if i > 0 else h
            a = layers.MultiHeadAttention(p["heads"], p["d"] // p["heads"], dropout=0.2)(a, a)
            h = layers.Add()([h, a])
            f = layers.LayerNormalization(epsilon=1e-6)(h)
            f = layers.Dense(int(p["d"] * 4 / 3) * 2, activation="gelu")(f)
            f = layers.Dropout(0.1)(f)
            f = layers.Dense(p["d"])(f)
            h = layers.Add()([h, f])
        c = layers.Lambda(lambda t: t[:, 0, :], output_shape=(p["d"],))(h)
        c = layers.LayerNormalization(epsilon=1e-6)(c)
        c = layers.Activation("relu")(c)
        out = layers.Dense(p["n_classes"], activation="softmax")(c)
        model = keras.Model(inp, out)
        total = steps_per_epoch * p["epochs"]
        warm = min(steps_per_epoch * p["warmup"], total - 1)   # always leave >= 1 decay step
        sched = keras.optimizers.schedules.CosineDecay(0.0, total - warm, alpha=0.01,
                                                       warmup_target=p["lr"], warmup_steps=warm)
        # jit_compile=False: XLA auto-compilation made this model ~10x slower than CPU on Colab T4 GPUs.
        model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=p["wd"], clipnorm=1.0),
                      loss="sparse_categorical_crossentropy", jit_compile=False)
        return model

    def fit(self, X, y, sample_weight, X_val, y_val):
        from tensorflow import keras
        p = self.p
        # float32 inputs (float64 forces slow host-side casts on the GPU)
        X = np.asarray(X, np.float32); X_val = np.asarray(X_val, np.float32); y = np.asarray(y, np.int32)
        sample_weight = None if sample_weight is None else np.asarray(sample_weight, np.float32)
        steps = int(np.ceil(len(X) / p["bs"]))
        self.model = self._build(steps)
        best, best_w, wait, self.history = -1.0, None, 0, []
        for ep in range(p["epochs"]):
            h = self.model.fit(X, y, sample_weight=sample_weight, batch_size=p["bs"], epochs=1, shuffle=True, verbose=0)
            pv = self.model.predict(X_val, batch_size=4096, verbose=0).argmax(1)
            s = f1_score(y_val, pv, average="macro")
            self.history.append({"epoch": ep + 1, "train_loss": float(h.history["loss"][0]), "val_macro_f1": float(s)})
            if s > best + 1e-4:
                best, best_w, wait = s, self.model.get_weights(), 0
            else:
                wait += 1
                if wait >= p["patience"]:
                    break
        self.model.set_weights(best_w)
        self.best_epoch = int(np.argmax([r["val_macro_f1"] for r in self.history]) + 1)
        return self

    def predict_proba(self, X):
        return self.model.predict(np.asarray(X, np.float32), batch_size=4096, verbose=0)
