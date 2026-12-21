"""Fuse the six CPU families and the FT-Transformer of each main run (Tables 5, 7, 8, 11, 13).

Needs the probability files (*_vt.npz) from the Zenodo archive next to the JSON files:
    results/main_runs/six_families/<tag>.json + <tag>_vt.npz
    results/main_runs/transformer/<tag>.json + <tag>_vt.npz
Writes results/main_runs/merged/<tag>.json (fused predictor, per-class results, bootstrap intervals).
Usage:  python scripts/merge_main_runs.py
"""
import glob, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from fte_runner import merge_runs

ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "main_runs")
CLASSES = ["DoS", "MITM ARP Spoofing", "Mirai", "Normal", "Scan"]
for j in sorted(glob.glob(f"{ROOT}/six_families/*_s*.json")):
    tag = os.path.basename(j)[:-5]
    parts = [(j, j.replace(".json", "_vt.npz"))]
    t = f"{ROOT}/transformer/{tag}.json"
    if os.path.exists(t):
        parts.append((t, t.replace(".json", "_vt.npz")))
    if not all(os.path.exists(n) for _, n in parts):
        print("skip", tag, "- probability files (*_vt.npz) not found; download them from the Zenodo archive"); continue
    merge_runs(parts, CLASSES, out=f"{ROOT}/merged")
