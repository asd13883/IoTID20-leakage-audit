# Supplementary material: Evaluating the Evaluation in IoT Intrusion Detection: A Forensic Audit of Leakage, Shortcuts, and Generalization Collapse on IoTID20

Code and result files for the leakage-audited evaluation of five-class intrusion detection on the complete
IoTID20 release (625,783 flows). Every number in the manuscript's tables can be traced to a file in `results/`.

## Data

IoTID20 is not redistributed here. Download the complete release (`IoT Network Intrusion Dataset.csv`,
625,783 rows) from its authors at https://sites.google.com/view/iot-network-intrusion-dataset/home and
save it as `IoT.csv`. After cleaning, the pipeline must report `final_rows = 261305`; every notebook checks this.

## Contents

```
code/
  fte_common.py      data loading, deduplication, splits, training-only preprocessing, feature-count selection,
                     metrics, bootstrap, validation-gated fusion
  fte_models.py      the seven model families, including the Feature-Token Transformer
  fte_runner.py      equal-budget tuning, one evaluation run, merging of CPU and GPU parts of a run
notebooks/
  IOTID20_leakage_audited_v6_2.ipynb     main runs: six CPU families on the 17 runs of protocols A, B, C and R (Google Colab)
  IOTID20_leakage_audited_kaggle.ipynb   main runs: FT-Transformer on the same 17 runs (Kaggle, NVIDIA T4 GPU)
  IOTID20_revision_addendum.ipynb        additional analyses R1-R12 (Colab or Kaggle); contains fte_revision.py
scripts/
  reproduce_tables.py   prints the numbers of Tables 3, 6, 7, 9, 11, 12 and 16 from the JSON files (no data needed)
  merge_main_runs.py    fuses the CPU and GPU parts of each main run (needs the *_vt.npz files from Zenodo)
results/
  main_runs/six_families/   one JSON per main run (ET, RF, HGB, XGB, LGBM, MLP), tuning_v6.json, audit.json
  main_runs/transformer/    one JSON per main run (FT-Transformer)
  main_runs/merged/         fused predictor of each main run (output of merge_main_runs.py)
  revision_runs/            additional analyses: <run>__cpu/__mlp/__gpu.json (families trained in each environment),
                            <run>__merged.json (all families and the fused predictor),
                            revision_tables.json, revision_audit.json, legacy_overlap.json
```

Run names: `random_*` = protocol A (stratified random, seeds 1-5), `grouped_*` and `B7_*` = protocol B
(host-pair-disjoint; `B7_*_f0`-`f6` are the seven folds), `temporal_*` and `C_*` = protocol C (within-class
forward in time), `*_exact_dedup_s42` = legacy protocol R. `full`, `no_ports`, `no_src`, `no_dst` are the feature
sets; `frozen` / `select` are the frozen and per-run selection regimes.

## Where each table comes from

| Manuscript | File(s) |
|---|---|
| Table 2, Fig. 1 | `results/main_runs/six_families/audit.json`, `revision_runs/revision_audit.json` |
| Table 3 | `revision_runs/revision_audit.json` (`representations`, `published_arm_collisions`) |
| Table 4 | `results/main_runs/six_families/tuning_v6.json`; per-run choices in each `B7_*_select_*`, `C_*_select`, `A_full_select_*` file |
| Tables 5, 7, 8, 13, 15 | `main_runs/six_families`, `main_runs/transformer`, `main_runs/merged` |
| Table 6 | R3: `revision_runs/legacy_overlap.json`; R4: `revision_runs/R4_*__merged.json` |
| Table 9 | `main_runs` (full features), `revision_runs/A_noports_rededup_*`, `A_nosrc_*`, `A_nodst_*` |
| Table 10 | `revision_runs/revision_tables.json` (`*_per_class`) |
| Table 11 | `revision_runs/B7_full_*`, `C_full_*` |
| Table 12 | `revision_runs/A_noports_rededup_*`, `B7_no_ports_select_*`, `C_no_ports_select` |
| Table 14, Fig. 6 | `k_summary` in `main_runs/six_families/random_full_feature_dedup_s1.json` |
| Table 16 | `revision_runs/A_full_select_*`, `A_full_sqrtw_*`, `A_full_keepconf_*`, `revision_tables.json` (`A_full_sqrtw_fused`) |
| Bootstrap intervals, t-tests | `revision_runs/revision_tables.json` (`cluster_bootstrap*`, `*_corrected_t`, `*_ftt_vs_best_tree`) |

## Reproducing

* Check the tables from the released results: `python scripts/reproduce_tables.py`
* Re-run everything: run the three notebooks in the order listed above (each explains its runtime settings).
  Library versions: Python 3.12-3.13, scikit-learn 1.8.0, XGBoost 3.x, LightGBM 4.6.0, TensorFlow 2.20.0.
  Tree models reproduce exactly across machines; MLP and Transformer results vary slightly with the processor.

## Large files (Zenodo archive only)

The predicted validation and test probabilities and the row indices of every partition (`idx_val`, `idx_test`)
are stored in `.npz` files (about 700 MB in total) and are released in the Zenodo archive of this study
(https://doi.org/10.5281/zenodo.25475488), together with this folder. They are needed only for `merge_main_runs.py`, the bootstrap
analyses and for evaluating new models on identical partitions.

## License

Code: MIT. Result files: CC BY 4.0.
