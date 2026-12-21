"""fte_runner.py — tuning and evaluation protocols (shared by local runs and the Colab v6 notebook)."""
import os, time, json, pickle, numpy as np
from sklearn.inspection import permutation_importance
from fte_common import *
from fte_models import Wrapped, GRIDS


def _fit(fam, cfg, seed, A, y, B, yv):
    wd = sqrt_balanced_weights(y)
    m = Wrapped(fam, cfg, seed)
    sw = None if fam in ("ET", "RF", "LGBM") else sample_weights(y, wd)
    return m.fit(A, y, sample_weight=sw, X_val=B, y_val=yv, class_weight=wd)


def _versions():
    import sys, sklearn
    v = {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__}
    for mod in ("xgboost", "lightgbm", "tensorflow"):
        try: v[mod] = __import__(mod).__version__
        except Exception: pass
    return v


def tune(X, y, families, out="tuning.json", seed=0, log=print):
    """Four configurations per family on a dedicated tuning split (seed 0, never an evaluation seed)."""
    import sklearn
    res = json.load(open(out)) if os.path.exists(out) else {"grid": {}, "best": {}}
    if res.get("sklearn") != sklearn.__version__:
        if res.get("best"):
            log(f"tuning file was made with scikit-learn {res.get('sklearn', 'unknown')}; restarting tuning with {sklearn.__version__}")
        res = {"grid": {}, "best": {}, "sklearn": sklearn.__version__}
    tr, va, te = split_random(y, seed)
    Xtr = X.iloc[tr].reset_index(drop=True)
    if "K" not in res:
        K, ks, _ = select_k_cv(Xtr, y[tr], seed=seed)
        res["K"] = K; res["ksum"] = ks.to_dict("records")
    pp = LeakageSafePreprocessor(k=res["K"], random_state=seed).fit(Xtr, y[tr])
    A, B = pp.transform(Xtr), pp.transform(X.iloc[va])
    for fam in families:
        if fam in res["best"]:
            continue
        rows = []
        for cfg in GRIDS[fam]:
            t = time.time(); m = _fit(fam, cfg, seed, A, y[tr], B, y[va])
            f = f1_score(y[va], m.predict_proba(B).argmax(1), average="macro")
            rows.append({"cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                         "val_macro_f1": float(f), "sec": time.time() - t})
            log(f"tune {fam} {cfg} {f:.5f} {time.time()-t:.0f}s")
        res["grid"][fam] = rows
        res["best"][fam] = max(rows, key=lambda r: r["val_macro_f1"])["cfg"]
        json.dump(res, open(out, "w"), indent=1, default=str)
    return res


def run(X, y, meta, classes, best_cfg, families, protocol, feature_set, seed, dedup="feature_dedup",
        csv_path=None, extras=False, out="runs", log=print, fuse=True, save_probs=False, k_override=None):
    """fuse=False + save_probs=True runs only the given families and stores their validation/test
    probabilities, so that runs made in different environments can be combined with merge_runs()."""
    os.makedirs(out, exist_ok=True)
    tag = f"{protocol}_{feature_set}_{dedup}_s{seed}"
    path = f"{out}/{tag}.json"
    if os.path.exists(path):
        log(f"skip {tag}"); return json.load(open(path))
    t0 = time.time()
    if dedup == "feature_dedup":
        Xr, yy, mm = X, y, meta
    else:
        Xr, ytxt, mm, aud2 = load_and_clean(csv_path, protocol="exact_dedup")
        yy = np.array([classes.index(v) for v in ytxt])
    if protocol == "random": tr, va, te = split_random(yy, seed)
    elif protocol == "grouped": tr, va, te = split_grouped(yy, host_pair_groups(mm), seed)
    else: tr, va, te = split_temporal_within_class(yy, mm.Timestamp.values)
    R = {"tag": tag, "protocol": protocol, "feature_set": feature_set, "seed": seed, "dedup": dedup,
         "families": families, "n": {"train": len(tr), "val": len(va), "test": len(te)},
         "versions": _versions(),
         "class_counts": {p: np.bincount(yy[i], minlength=5).tolist() for p, i in (("train", tr), ("val", va), ("test", te))}}
    if dedup != "feature_dedup":
        fc = list(Xr.columns)
        trk = set(map(tuple, Xr.iloc[tr][fc].astype(str).values))
        R["test_rows_with_identical_train_vector"] = float(np.mean([tuple(r) in trk for r in Xr.iloc[te][fc].astype(str).values]))
        R["audit"] = aud2
    Xtr = Xr.iloc[tr].reset_index(drop=True)
    if k_override is not None:   # K already chosen by the identical training-only CV in another environment
        K = k_override; R.update(K=K, k_summary=[], k_folds=[], k_from="override")
    else:
        K, ks, kf = select_k_cv(Xtr, yy[tr], feature_set=feature_set, seed=seed)
        R.update(K=K, k_summary=ks.to_dict("records"), k_folds=kf.to_dict("records"))
    pp = LeakageSafePreprocessor(k=K, feature_set=feature_set, random_state=seed).fit(Xtr, yy[tr])
    A, B, C = pp.transform(Xtr), pp.transform(Xr.iloc[va]), pp.transform(Xr.iloc[te])
    R["n_features_total"] = int(len(pp.names_)); R["selected_features"] = pp.selected_names.tolist()
    R["mi_top20"] = [(str(pp.names_[i]), float(pp.mi_[i])) for i in pp.order_[:20]]
    vp, tp, models, R["models"] = {}, {}, {}, {}
    for fam in families:
        t = time.time(); m = _fit(fam, best_cfg[fam], seed, A, yy[tr], B, yy[va]); fit_s = time.time() - t
        vp[fam] = m.predict_proba(B); t = time.time(); tp[fam] = m.predict_proba(C); pred_s = time.time() - t
        models[fam] = m
        info = {"val": metrics(yy[va], vp[fam].argmax(1), vp[fam]), "test": metrics(yy[te], tp[fam].argmax(1), tp[fam]),
                "fit_seconds": fit_s, "ms_per_1000_flows": 1e6 * pred_s / len(te)}
        try: info["model_bytes"] = len(pickle.dumps(m))
        except Exception: pass
        if fam == "FTT":
            info["history"] = m.m.history; info["best_epoch"] = m.m.best_epoch
        R["models"][fam] = info
        log(f"{tag} {fam} val={info['val']['macro_f1']:.4f} test={info['test']['macro_f1']:.4f} fit={fit_s:.0f}s")
    if protocol == "random" and feature_set == "full" and "HGB" in families:
        pa = LeakageSafePreprocessor(k="all", feature_set=feature_set, random_state=seed).fit(Xtr, yy[tr])
        m = _fit("HGB", best_cfg["HGB"], seed, pa.transform(Xtr), yy[tr], None, None)
        R["hgb_all_features_test"] = metrics(yy[te], m.predict_proba(pa.transform(Xr.iloc[te])).argmax(1))
        R["hgb_all_features_n"] = int(len(pa.names_))
    if save_probs:
        np.savez_compressed(f"{out}/{tag}_vt.npz", y_val=yy[va], y_test=yy[te],
                            **{f"val_{k}": v.astype(np.float32) for k, v in vp.items()},
                            **{f"test_{k}": v.astype(np.float32) for k, v in tp.items()})
    if fuse:
        fuse_and_score(R, vp, tp, yy[va], yy[te], families, classes)
    if extras:
        hg = models.get("HGB") or models[families[0]]
        pi = permutation_importance(hg.m, C[:8000], yy[te][:8000], scoring="f1_macro", n_repeats=5, random_state=seed, n_jobs=1)
        o = np.argsort(-pi.importances_mean)[:15]
        R["permutation_importance_top15"] = [(str(pp.selected_names[i]), float(pi.importances_mean[i]), float(pi.importances_std[i])) for i in o]
        np.savez_compressed(f"{out}/{tag}_probs.npz", y_test=yy[te], **{f"test_{k}": v for k, v in tp.items()})
    R["seconds"] = time.time() - t0
    json.dump(R, open(path, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"DONE {tag} {R['seconds']:.0f}s" + (f" final macro-F1={R['final']['test']['macro_f1']:.4f}" if fuse else " (probabilities saved)"))
    return R


def fuse_and_score(R, vp, tp, yva, yte, families, classes):
    """Validation-gated fusion, fusion ablations and final test metrics (writes R['ensembles'], R['final'])."""
    E = {}
    strat, w, vs, bs, bss, single = coordinate_ascent_weights(vp, yva, families)
    E["proposed_gated"] = {"strategy": strat, "weights": w, "val_macro_f1": vs, "best_single": bs, "best_single_val": bss}
    E["equal_weight_all"] = {"weights": {n: 1.0 / len(families) for n in families}}
    trees = [f for f in families if f not in ("MLP", "FTT")]
    _, w2, v2, *_ = coordinate_ascent_weights({k: vp[k] for k in trees}, yva, trees, gate=-1)
    E["optimized_trees_only"] = {"weights": {**{f: 0.0 for f in families}, **w2}, "val_macro_f1": v2}
    _, w3, v3, *_ = coordinate_ascent_weights(vp, yva, families, gate=-1)
    E["optimized_all_ungated"] = {"weights": w3, "val_macro_f1": v3}
    for k, e in E.items():
        P = blend(tp, e["weights"]); e["test"] = metrics(yte, P.argmax(1), P)
    R["ensembles"] = E
    Pf = blend(tp, w); pf = Pf.argmax(1); pb = tp[bs].argmax(1)
    R["final"] = {"test": metrics(yte, pf, Pf), "per_class": per_class(yte, pf, Pf, classes),
                  "confusion": confusion_matrix(yte, pf, labels=range(5)).tolist(),
                  "macro_f1_ci95": bootstrap_ci(yte, pf), "best_single_ci95": bootstrap_ci(yte, pb),
                  "ensemble_minus_best_single": paired_bootstrap_diff(yte, pf, pb)}
    return R


def merge_runs(parts, classes, out="runs", order=("ET", "RF", "HGB", "XGB", "LGBM", "MLP", "FTT"), log=print,
               fuse_families=None):
    """Combine partial runs of the same tag (same split, same features) made in different environments.
    parts: list of (json_path, npz_path). Checks that labels and K agree before fusing."""
    Rs = [json.load(open(j)) for j, _ in parts]; Ns = [np.load(n) for _, n in parts]
    base = Rs[0]
    for Rp, Np in zip(Rs[1:], Ns[1:]):
        assert Rp["tag"] == base["tag"] and Rp["K"] == base["K"], "parts come from different splits/feature sets"
        assert np.array_equal(Np["y_val"], Ns[0]["y_val"]) and np.array_equal(Np["y_test"], Ns[0]["y_test"]), "label order differs"
        assert Rp["selected_features"] == base["selected_features"], "selected features differ"
    M = dict(base); M["models"] = {}; vp, tp = {}, {}
    for Rp, Np in zip(Rs, Ns):
        for f, info in Rp["models"].items():
            M["models"][f] = info
            vp[f] = Np[f"val_{f}"].astype(np.float64); tp[f] = Np[f"test_{f}"].astype(np.float64)
        for k in ("permutation_importance_top15", "hgb_all_features_test", "hgb_all_features_n"):
            if k in Rp: M[k] = Rp[k]
    fams = [f for f in order if f in M["models"] and (fuse_families is None or f in fuse_families)]
    M["families"] = fams; M["evaluated_models"] = [f for f in order if f in M["models"]]
    M["merged_from"] = [j for j, _ in parts]
    M["versions"] = [Rp.get("versions") for Rp in Rs]
    fuse_and_score(M, vp, tp, Ns[0]["y_val"], Ns[0]["y_test"], fams, classes)
    os.makedirs(out, exist_ok=True)
    json.dump(M, open(f"{out}/{M['tag']}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    np.savez_compressed(f"{out}/{M['tag']}_probs.npz", y_test=Ns[0]["y_test"], **{f"test_{k}": v for k, v in tp.items()})
    log(f"merged {M['tag']}: {fams} final macro-F1={M['final']['test']['macro_f1']:.4f}")
    return M


PLAN = ([("random", "full", 1, "feature_dedup", True), ("random", "no_ports", 1, "feature_dedup", True),
         ("random", "full", 42, "exact_dedup", False),
         ("grouped", "full", 1, "feature_dedup", True), ("grouped", "no_ports", 1, "feature_dedup", False),
         ("temporal", "full", 1, "feature_dedup", True), ("temporal", "no_ports", 1, "feature_dedup", False)]
        + [("random", fs, s, "feature_dedup", False) for s in (2, 3, 4, 5) for fs in ("full", "no_ports")]
        + [("grouped", fs, s, "feature_dedup", False) for s in (2,) for fs in ("full", "no_ports")])
