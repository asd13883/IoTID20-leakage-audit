"""
fte_common.py — shared, leakage-audited pipeline for the revised IoTID20 study (v6).

Used identically by the local scikit-learn experiments and by the Colab v6 notebook
(which additionally runs XGBoost, LightGBM and the Feature-Token Transformer).
"""
import re, time, json, warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, label_binarize
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split, StratifiedKFold, StratifiedGroupKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, matthews_corrcoef, roc_auc_score, average_precision_score,
                             confusion_matrix)

warnings.filterwarnings("ignore")

IDENTIFIER_COLUMNS = ["Flow_ID", "Src_IP", "Dst_IP", "Timestamp", "Label", "Sub_Cat"]
TARGET = "Cat"
PORT_RAW = ["Src_Port", "Dst_Port"]
CLASS_ORDER = ["DoS", "MITM ARP Spoofing", "Mirai", "Normal", "Scan"]


# ----------------------------------------------------------------------------- data
def normalize_column_name(c):
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(c).strip()).strip("_")


def load_and_clean(path, protocol="feature_dedup"):
    """
    protocol='feature_dedup' (proposed): drop identifiers FIRST, then remove duplicate
        feature vectors (features + label) and drop feature vectors that carry >1 label.
    protocol='exact_dedup' (legacy v5 behaviour): drop rows identical across ALL columns
        (including Flow_ID/Timestamp/IPs), then drop identifiers.
    Returns X_raw (DataFrame), y_text (Series), meta (DataFrame: Src_IP, Dst_IP, Timestamp), audit (dict)
    """
    df = pd.read_csv(path, low_memory=False)
    df.columns = [normalize_column_name(c) for c in df.columns]
    audit = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1])}
    df[TARGET] = df[TARGET].astype("string").str.strip()
    df = df[df[TARGET].notna() & (df[TARGET] != "")]
    df = df.drop_duplicates().reset_index(drop=True)
    audit["after_exact_dedup"] = int(len(df))
    feats = [c for c in df.columns if c not in IDENTIFIER_COLUMNS + [TARGET]]
    if protocol == "feature_dedup":
        df = df.drop_duplicates(subset=feats + [TARGET]).reset_index(drop=True)
        audit["after_feature_label_dedup"] = int(len(df))
        n_lab = df.groupby(feats, dropna=False)[TARGET].transform("nunique")
        audit["conflicting_label_rows_removed"] = int((n_lab > 1).sum())
        df = df[n_lab.values == 1].reset_index(drop=True)
    audit["final_rows"] = int(len(df))
    audit["class_counts"] = {k: int(v) for k, v in df[TARGET].value_counts().items()}
    meta = pd.DataFrame({
        "Src_IP": df["Src_IP"].astype(str).values,
        "Dst_IP": df["Dst_IP"].astype(str).values,
        "Timestamp": pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %I:%M:%S %p", errors="coerce").values,
    })
    X_raw = df[feats].copy()
    return X_raw, df[TARGET].astype(str), meta, audit


def host_pair_groups(meta):
    a = np.where(meta.Src_IP < meta.Dst_IP, meta.Src_IP, meta.Dst_IP)
    b = np.where(meta.Src_IP < meta.Dst_IP, meta.Dst_IP, meta.Src_IP)
    return pd.Series(a).astype(str).str.cat(pd.Series(b).astype(str), sep="|").values


# ----------------------------------------------------------------------------- splits
def split_random(y, seed, train=0.70, val=0.15):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, train_size=train, random_state=seed, stratify=y)
    va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=y[tmp])
    return tr, va, te


def split_grouped(y, groups, seed, n_splits=7):
    """Host-pair-disjoint split: one StratifiedGroupKFold fold (~1/7) is test, a second
    fold is validation, the rest is training. No host pair appears in two partitions."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [va for _, va in sgkf.split(np.zeros(len(y)), y, groups)]
    te, va = folds[0], folds[1]
    tr = np.setdiff1d(np.arange(len(y)), np.concatenate([te, va]))
    return tr, va, te


def split_temporal_within_class(y, timestamps, train=0.70, val=0.15):
    """Every class was captured in its own time window, so a global chronological split
    would place whole classes in one partition. Instead each class is ordered by time and
    its earliest 70% -> train, next 15% -> validation, latest 15% -> test (forward-in-time)."""
    ts = pd.Series(pd.to_datetime(timestamps)).values.astype("datetime64[ns]").astype(np.int64)
    tr, va, te = [], [], []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        ci = ci[np.argsort(ts[ci], kind="stable")]
        n = len(ci); a = int(train * n); b = int((train + val) * n)
        tr.append(ci[:a]); va.append(ci[a:b]); te.append(ci[b:])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


# ----------------------------------------------------------------------------- preprocessing
def safe_ratio(num, den, eps=1e-8):
    return pd.to_numeric(num, errors="coerce") / (pd.to_numeric(den, errors="coerce").abs() + eps)


class SafeLog1p(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(np.maximum(np.asarray(X, dtype=np.float64), 0.0))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class LeakageSafePreprocessor:
    """All data-dependent steps fitted on the training rows passed to fit().
    feature_set: 'full' | 'no_ports' (removes raw ports and every port-derived feature)."""

    def __init__(self, k="all", feature_set="full", corr=0.9995, skew=2.0,
                 mi_max_rows=60000, random_state=42):
        self.k, self.feature_set, self.corr, self.skew = k, feature_set, corr, skew
        self.mi_max_rows, self.random_state = mi_max_rows, random_state

    # deterministic, record-level feature engineering
    @staticmethod
    def _port_range(s):
        s = pd.to_numeric(s, errors="coerce"); out = pd.Series("Unknown", index=s.index, dtype=object)
        out[(s >= 0) & (s <= 1023)] = "WellKnown"; out[(s >= 1024) & (s <= 49151)] = "Registered"
        out[(s >= 49152) & (s <= 65535)] = "Dynamic"; return out

    @staticmethod
    def _port_service(s):
        m = {20: "FTP_DATA", 21: "FTP", 22: "SSH", 23: "TELNET", 25: "SMTP", 53: "DNS", 67: "DHCP",
             68: "DHCP", 80: "HTTP", 123: "NTP", 443: "HTTPS", 445: "SMB", 1883: "MQTT",
             5683: "COAP", 8883: "MQTT_TLS"}
        return pd.to_numeric(s, errors="coerce").map(m).fillna("OTHER").astype(object)

    def _engineer(self, X):
        X = X.copy()
        for c in X.columns:
            if X[c].dtype == object or str(X[c].dtype).startswith("str"):
                X[c] = pd.to_numeric(X[c], errors="coerce")
        if self.feature_set == "full":
            for p in PORT_RAW:
                X[f"{p}_Range"] = self._port_range(X[p]); X[f"{p}_Service"] = self._port_service(X[p])
        else:
            X = X.drop(columns=PORT_RAW)
        pm = {1: "ICMP", 6: "TCP", 17: "UDP"}
        X["Protocol_Category"] = pd.to_numeric(X["Protocol"], errors="coerce").map(pm).fillna("OTHER").astype(object)
        X = X.drop(columns=["Protocol"])
        pairs = [("Fwd_Bwd_Packet_Ratio", "Tot_Fwd_Pkts", "Tot_Bwd_Pkts"),
                 ("Fwd_Bwd_Byte_Ratio", "TotLen_Fwd_Pkts", "TotLen_Bwd_Pkts"),
                 ("Fwd_Bwd_IAT_Ratio", "Fwd_IAT_Mean", "Bwd_IAT_Mean"),
                 ("Active_Idle_Ratio", "Active_Mean", "Idle_Mean"),
                 ("SYN_ACK_Ratio", "SYN_Flag_Cnt", "ACK_Flag_Cnt")]
        for n, a, b in pairs:
            X[n] = safe_ratio(X[a], X[b])
        tb = X["TotLen_Fwd_Pkts"] + X["TotLen_Bwd_Pkts"]; tp = X["Tot_Fwd_Pkts"] + X["Tot_Bwd_Pkts"]
        dur = X["Flow_Duration"].abs()
        X["Bytes_Per_Packet"] = tb / (tp.abs() + 1e-8)
        X["Packets_Per_Duration"] = tp / (dur + 1e-8)
        X["Bytes_Per_Duration"] = tb / (dur + 1e-8)
        X["PktLenMean_Fwd_Bwd_Diff"] = X["Fwd_Pkt_Len_Mean"] - X["Bwd_Pkt_Len_Mean"]
        X["PktLenStd_Fwd_Bwd_Diff"] = X["Fwd_Pkt_Len_Std"] - X["Bwd_Pkt_Len_Std"]
        X["PktsPerSec_Fwd_Bwd_Diff"] = X["Fwd_Pkts_s"] - X["Bwd_Pkts_s"]
        num = X.select_dtypes(include=[np.number]).columns
        X[num] = X[num].replace([np.inf, -np.inf], np.nan)
        return X

    def fit(self, X, y):
        X = self._engineer(X)
        self.constant_ = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
        X = X.drop(columns=self.constant_)
        num = X.select_dtypes(include=[np.number])
        corr = num.corr().abs(); up = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
        self.correlated_ = [c for c in up.columns if (up[c] > self.corr).any()]
        X = X.drop(columns=self.correlated_)
        self.cat_cols_ = X.select_dtypes(exclude=[np.number]).columns.tolist()
        numc = [c for c in X.columns if c not in self.cat_cols_]
        self.log_cols_, self.lin_cols_ = [], []
        for c in numc:
            s = X[c].dropna()
            if len(s) and abs(float(s.skew())) >= self.skew and s.min() >= 0 and s.nunique() > 20:
                self.log_cols_.append(c)
            else:
                self.lin_cols_.append(c)
        tfs = []
        if self.log_cols_:
            tfs.append(("log", Pipeline([("l", SafeLog1p()), ("i", SimpleImputer(strategy="median")),
                                         ("s", RobustScaler())]), self.log_cols_))
        if self.lin_cols_:
            tfs.append(("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", RobustScaler())]),
                        self.lin_cols_))
        if self.cat_cols_:
            tfs.append(("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                         ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                        self.cat_cols_))
        self.ct_ = ColumnTransformer(tfs, remainder="drop", sparse_threshold=0.0)
        Xp = self.ct_.fit_transform(X).astype(np.float32)
        self.names_ = np.asarray(self.ct_.get_feature_names_out(), dtype=object)
        disc = np.array([n.startswith("cat__") for n in self.names_])
        rng = np.random.RandomState(self.random_state)
        if len(y) > self.mi_max_rows:
            sub, _ = train_test_split(np.arange(len(y)), train_size=self.mi_max_rows,
                                      random_state=self.random_state, stratify=y)
        else:
            sub = np.arange(len(y))
        self.mi_ = mutual_info_classif(Xp[sub], np.asarray(y)[sub], discrete_features=disc,
                                       random_state=self.random_state)
        self.order_ = np.argsort(-np.nan_to_num(self.mi_, nan=-1))
        self.set_k(self.k)
        return self

    def set_k(self, k):
        n = len(self.names_)
        kk = n if k == "all" else min(int(k), n)
        self.k = k; self.sel_ = np.sort(self.order_[:kk]); return self

    def transform_all(self, X):
        return self.ct_.transform(self._engineer(X).drop(columns=self.constant_ + self.correlated_)).astype(np.float32)

    def transform(self, X):
        return self.transform_all(X)[:, self.sel_]

    @property
    def selected_names(self):
        return self.names_[self.sel_]


def select_k_cv(X_tr, y_tr, candidates=(30, 40, 50, 60, 70, "all"), feature_set="full", folds=5,
                probe_rows=40000, penalty=0.25, tol=0.002, seed=42, log=print):
    """Feature count chosen by 5-fold CV INSIDE the training partition; every fold refits
    preprocessing + MI ranking on the fold-training part only."""
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows = []
    for f, (a, b) in enumerate(skf.split(np.zeros(len(y_tr)), y_tr), 1):
        pp = LeakageSafePreprocessor(feature_set=feature_set, random_state=seed + f).fit(X_tr.iloc[a], y_tr[a])
        A = pp.transform_all(X_tr.iloc[a]); B = pp.transform_all(X_tr.iloc[b])
        if len(a) > probe_rows:
            s, _ = train_test_split(np.arange(len(a)), train_size=probe_rows, random_state=seed + f, stratify=y_tr[a])
        else:
            s = np.arange(len(a))
        for c in candidates:
            k = A.shape[1] if c == "all" else min(int(c), A.shape[1])
            cols = pp.order_[:k]
            et = ExtraTreesClassifier(160, max_features="sqrt", class_weight="balanced_subsample",
                                      random_state=seed + f, n_jobs=-1).fit(A[s][:, cols], y_tr[a][s])
            p = et.predict(B[:, cols])
            rows.append({"fold": f, "K": str(c), "K_eff": k, "macro_f1": f1_score(y_tr[b], p, average="macro"),
                         "bal_acc": balanced_accuracy_score(y_tr[b], p), "acc": accuracy_score(y_tr[b], p)})
    df = pd.DataFrame(rows)
    s = df.groupby("K").agg(K_eff=("K_eff", "mean"), f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                            ba_mean=("bal_acc", "mean"), ba_sd=("bal_acc", "std"),
                            acc_mean=("acc", "mean"), acc_sd=("acc", "std")).reset_index()
    s["robust"] = s.f1_mean - penalty * s.f1_sd
    best = s.robust.max()
    near = s[s.robust >= best - tol].sort_values(["K_eff", "f1_mean"], ascending=[False, False])
    chosen = near.iloc[0]["K"]
    s["selected"] = s.K == chosen
    s = s.sort_values("K_eff").reset_index(drop=True)
    return ("all" if chosen == "all" else int(chosen)), s, df


# ----------------------------------------------------------------------------- weights / metrics
def sqrt_balanced_weights(y):
    cl = np.unique(y); w = np.sqrt(compute_class_weight("balanced", classes=cl, y=y))
    return {int(c): float(v) for c, v in zip(cl, w)}


def sample_weights(y, wd):
    return np.asarray([wd[int(v)] for v in y], dtype=np.float64)


def metrics(y, p, proba=None, n_classes=5):
    r = {"accuracy": accuracy_score(y, p), "balanced_accuracy": balanced_accuracy_score(y, p),
         "macro_precision": precision_score(y, p, average="macro", zero_division=0),
         "macro_recall": recall_score(y, p, average="macro", zero_division=0),
         "macro_f1": f1_score(y, p, average="macro", zero_division=0),
         "weighted_f1": f1_score(y, p, average="weighted", zero_division=0),
         "mcc": matthews_corrcoef(y, p)}
    if proba is not None:
        yb = label_binarize(y, classes=np.arange(n_classes))
        r["macro_roc_auc_ovr"] = roc_auc_score(yb, proba, average="macro")
        r["macro_average_precision"] = average_precision_score(yb, proba, average="macro")
    return r


def per_class(y, p, proba, names):
    pr = precision_score(y, p, average=None, zero_division=0); rc = recall_score(y, p, average=None, zero_division=0)
    f = f1_score(y, p, average=None, zero_division=0); yb = label_binarize(y, classes=np.arange(len(names)))
    out = []
    for i, n in enumerate(names):
        out.append({"class": n, "precision": pr[i], "recall": rc[i], "f1": f[i], "support": int((y == i).sum()),
                    "roc_auc": roc_auc_score(yb[:, i], proba[:, i]), "ap": average_precision_score(yb[:, i], proba[:, i])})
    return out


def bootstrap_ci(y, p, stat=lambda a, b: f1_score(a, b, average="macro"), n=1000, seed=0, alpha=0.05):
    rng = np.random.RandomState(seed); m = len(y); vals = np.empty(n)
    for i in range(n):
        s = rng.randint(0, m, m); vals[i] = stat(y[s], p[s])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(y, p1, p2, n=1000, seed=0):
    """95% CI of macro-F1(p1) - macro-F1(p2) on identical resamples."""
    rng = np.random.RandomState(seed); m = len(y); d = np.empty(n)
    for i in range(n):
        s = rng.randint(0, m, m)
        d[i] = f1_score(y[s], p1[s], average="macro") - f1_score(y[s], p2[s], average="macro")
    return float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


# ----------------------------------------------------------------------------- ensemble
def coordinate_ascent_weights(val_probs, y_val, names, steps=11, sweeps=4, gate=1e-4):
    """Validation-only soft-vote weight search. Returns (strategy, weights, val_score, best_single, best_single_score)."""
    def score(w):
        P = sum(w[n] * val_probs[n] for n in names if w[n] > 0)
        return f1_score(y_val, P.argmax(1), average="macro")
    single = {n: f1_score(y_val, val_probs[n].argmax(1), average="macro") for n in names}
    best_single = max(single, key=single.get)
    w = {n: 1.0 / len(names) for n in names}; cur = score(w); grid = np.linspace(0, 1, steps)
    for _ in range(sweeps):
        improved = False
        for n in names:
            others = [o for o in names if o != n]; tot = sum(w[o] for o in others)
            for g in grid:
                t = {o: ((1 - g) * w[o] / tot if tot > 0 else (1 - g) / len(others)) for o in others}; t[n] = g
                s = score(t)
                if s > cur + 1e-6:
                    cur, w, improved = s, t, True
        if not improved:
            break
    # Note: within one coordinate update the remaining weights are rescaled by (1 - g) / T, where T is their
    # total at the start of that update, so the running weights need not sum exactly to one. The fused argmax,
    # ROC-AUC and AP are invariant to a common positive scale, so the returned weights are simply renormalised.
    s = sum(w.values()); w = {k: v / s for k, v in w.items()}
    if cur >= single[best_single] + gate:
        return "ensemble", w, cur, best_single, single[best_single], single
    return "single", {n: float(n == best_single) for n in names}, single[best_single], best_single, single[best_single], single


def blend(probs, w):
    return sum(w[n] * probs[n] for n in w if w[n] > 0)
