"""Print the numbers of the manuscript tables from the released JSON result files (no data or GPU needed).
Usage:  python scripts/reproduce_tables.py
"""
import glob, json, os
import numpy as np

R = os.path.join(os.path.dirname(__file__), "..", "results")
ORDER = ["ET", "RF", "HGB", "XGB", "LGBM", "MLP", "FTT"]
NAME = dict(ET="ExtraTrees", RF="RandomForest", HGB="HistGradientBoosting", XGB="XGBoost", LGBM="LightGBM",
            MLP="MLP", FTT="FT-Transformer", FUSED="Validation-gated fusion")


def ms(v, sd=True):
    v = [x for x in v if x is not None]
    if not v: return "–"
    return f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if sd and len(v) > 1 else f"{np.mean(v):.4f}"


def rev(prefix, keys):
    out = {}
    for k in keys:
        p = f"{R}/revision_runs/{prefix}{k}__merged.json"
        if not os.path.exists(p): continue
        m = json.load(open(p))
        for f in ORDER:
            if f in m["models"]: out.setdefault(f, []).append(m["models"][f]["test"]["macro_f1"])
        out.setdefault("FUSED", []).append(m["final"]["test"]["macro_f1"])
    return out


def main_runs(pr, fs, dd="feature_dedup", metric="macro_f1"):
    out = {}
    for sub in ("six_families", "transformer"):
        for p in sorted(glob.glob(f"{R}/main_runs/{sub}/{pr}_{fs}_{dd}_s*.json")):
            m = json.load(open(p))
            for f, info in m["models"].items(): out.setdefault(f, []).append(info["test"][metric])
    merged = sorted(glob.glob(f"{R}/main_runs/merged/{pr}_{fs}_{dd}_s*.json"))
    if merged:
        out["FUSED"] = [json.load(open(p))["final"]["test"][metric] for p in merged]
    return out


def table(title, cols):
    print("\n" + title)
    print(f"{'Model':26s}" + "".join(f"{c:>22s}" for c in cols))
    for f in ORDER + ["FUSED"]:
        print(f"{NAME[f]:26s}" + "".join(f"{ms(cols[c].get(f, [])):>22s}" for c in cols))


S = [f"s{s}" for s in range(1, 6)]; F = [f"f{f}" for f in range(7)]
A = json.load(open(f"{R}/revision_runs/revision_audit.json"))
print("Table 3 - deduplication per representation")
for fs, a in A["representations"].items():
    print(f"  {fs:9s} rows after dedup {a['after_feature_label_dedup']:>7,}  conflicting vectors {a['conflicting_vectors']:>5,}"
          f"  conflicting rows {a['conflicting_rows']:>6,}  final {a['final_rows']:>7,}")
table("Table 7 - protocol A, all features (frozen); fusion needs scripts/merge_main_runs.py",
      {"Macro-F1": main_runs("random", "full")})
table("Table 9 - port ablations, protocol A", {
    "Full features": main_runs("random", "full"), "No ports": rev("A_noports_rededup_", S),
    "No Src_Port": rev("A_nosrc_", S), "No Dst_Port": rev("A_nodst_", S)})
table("Table 11 - protocol B (7 host-pair folds) and C, all features", {
    "B frozen": rev("B7_full_frozen_", F), "B per-run": rev("B7_full_select_", F),
    "C frozen": rev("C_full_frozen", [""]), "C per-run": rev("C_full_select", [""])})
table("Table 12 - without ports", {
    "A frozen": rev("A_noports_rededup_", S), "B per-run": rev("B7_no_ports_select_", F), "C per-run": rev("C_no_ports_select", [""])})
table("Table 6 (R4) - same rows, row-random vs vector-grouped", {
    "row-random": rev("R4_rowrandom_", S), "vector-grouped": rev("R4_vecgrouped_", S)})
sq = rev("A_full_sqrtw_", S)
sq["FUSED"] = json.load(open(f"{R}/revision_runs/revision_tables.json"))["A_full_sqrtw_fused"]["macro_f1"]["values"]
table("Table 16 - sensitivity analyses (sqrt-weight fusion re-optimised with the published other families)", {
    "Per-run": rev("A_full_select_", S), "Sqrt forest weights": sq,
    "Conflicts retained": rev("A_full_keepconf_", S)})
L = json.load(open(f"{R}/revision_runs/legacy_overlap.json"))
print(f"\nTable 6 (R3) - legacy test flows with a training copy: {L['overlap_share']:.3f} ({L['n_overlap']:,} with, {L['n_novel']:,} without)")
for f in ORDER + ["FUSED"]:
    if f in L["models"]:
        print(f"  {NAME[f]:26s} with copy {L['models'][f]['overlap']:.4f}   without copy {L['models'][f]['novel']:.4f}")
