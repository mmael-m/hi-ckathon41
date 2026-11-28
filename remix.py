"""Re-mélange des composantes sauvegardées (inference_outputs.npz) et réglage automatique via eval.py.

Usage :
  python remix.py                      # écrit submission_remix.csv avec les paramètres par défaut (= pipeline actuel)
  python remix.py --tune               # coordinate descent sur eval.py, écrit submission_tuned.csv
  python remix.py --cap-v 0.7 --ts-a 0.3 --shrink-v 0.1 --out ma_sub.csv

Paramètres (un par cible, V et A) :
  cap    : plafond du poids de l'heuristique, w_ctx = cap * lex_rel          (défaut 0.85)
  ts     : part du modèle texte dans l'ensemble hors-NRC (le reste = Ridge)  (défaut 0.17 V / 0.18 A)
  shrink : rétrécissement des longs discours vers la moyenne de leur source   (défaut 0 = aucun)
La calibration (moyenne / écart-type) reste celle du pipeline : seules la corrélation et l'ordre varient.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

import numpy as np
import pandas as pd

NPZ = "inference_outputs.npz"
CAL_LEX_REL_THRESHOLD = 0.60
DEFAULTS = {"cap": [0.85, 0.85], "ts": [0.17, 0.18], "shrink": [0.0, 0.0]}
GRIDS = {
    "cap": [0.5, 0.6, 0.7, 0.85, 1.0],
    "ts": [0.0, 0.1, 0.17, 0.3, 0.5, 0.7, 1.0],
    "shrink": [0.0, 0.1, 0.2, 0.4],
}


def load(path: str = NPZ) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def blend_target(d: dict, k: int, cap: float, ts: float, shrink: float) -> np.ndarray:
    """k = 0 (valence) ou 1 (arousal)."""
    ctx = d["v_ctx"] if k == 0 else d["a_ctx"]
    rel = d["lex_rel"]
    pr = np.clip(d["pred_r"][:, k], 0.02, 0.98)
    pt = np.clip(d["pred_t"][:, k], 0.02, 0.98)
    non_nrc = (1.0 - ts) * pr + ts * pt
    w = cap * rel
    p = w * ctx + (1.0 - w) * non_nrc

    if shrink > 0.0:
        lw = d["log_n_words"]
        kk = 1.0 / (1.0 + shrink * np.maximum(lw - np.median(lw), 0.0))
        src = d["source"]
        for s in np.unique(src):
            m = src == s
            mu = p[m].mean()
            p[m] = mu + kk[m] * (p[m] - mu)

    # calibration identique au pipeline : on remet la dispersion de ctx (lignes fiables)
    cal = rel >= CAL_LEX_REL_THRESHOLD
    if not cal.any():
        cal = np.ones_like(rel, dtype=bool)
    ref_mean, ref_std = float(ctx[cal].mean()), float(ctx[cal].std())
    ps = float(p.std())
    if ps > 1e-6:
        p = ref_mean + (ref_std / ps) * (p - p.mean())
    return np.clip(p, 0.02, 0.98).astype(np.float32)


def build(d: dict, params: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": d["id"],
            "valence_chunks_weighted_mean": blend_target(d, 0, params["cap"][0], params["ts"][0], params["shrink"][0]),
            "arousal_chunks_weighted_mean": blend_target(d, 1, params["cap"][1], params["ts"][1], params["shrink"][1]),
        }
    )


def run_eval(csv_path: str, eval_cmd: str) -> tuple[float, float]:
    out = subprocess.run(eval_cmd.split() + [csv_path], capture_output=True, text=True).stdout
    mv = re.search(r"MOYENNE CCC Valence\s*:\s*(-?[\d.]+)", out)
    ma = re.search(r"MOYENNE CCC Arousal\s*:\s*(-?[\d.]+)", out)
    if not (mv and ma):
        print("Impossible de lire la sortie de eval.py :\n" + out)
        sys.exit(1)
    return float(mv.group(1)), float(ma.group(1))


def tune(d: dict, eval_cmd: str, sweeps: int, min_gain: float, out: str) -> dict:
    params = {k: list(v) for k, v in DEFAULTS.items()}
    cache: dict = {}

    def score(p: dict) -> tuple[float, float]:
        key = tuple(x for name in ("cap", "ts", "shrink") for x in p[name])
        if key not in cache:
            build(d, p).to_csv("tmp_tune.csv", index=False)
            cache[key] = run_eval("tmp_tune.csv", eval_cmd)
        return cache[key]

    cur = score(params)
    print(f"départ : V={cur[0]:.4f} A={cur[1]:.4f}")
    for sw in range(sweeps):
        changed = False
        for name, grid in GRIDS.items():
            # V et A sont indépendants : un même run évalue une valeur pour les deux cibles
            res = []
            for val in grid:
                both = {k: list(v) for k, v in params.items()}; both[name] = [val, val]
                sv = score(both)  # une évaluation donne le score de V et celui de A avec cette valeur
                res.append((val, sv))
            for k in (0, 1):
                best_val, best_sc = max(res, key=lambda r: r[1][k])
                cur_sc = score({kk: list(v) for kk, v in params.items()})[k]
                if best_sc[k] > cur_sc + min_gain and best_val != params[name][k]:
                    params[name][k] = best_val
                    changed = True
            cur = score(params)
            print(f"sweep {sw + 1} | {name:<6} -> {params[name]} | V={cur[0]:.4f} A={cur[1]:.4f}")
        if not changed:
            break
    build(d, params).to_csv(out, index=False)
    print(f"\nParamètres finaux : {params}\nÉcrit {out} (V={cur[0]:.4f}, A={cur[1]:.4f})")
    return params


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--eval-cmd", default="python3 eval.py")
    ap.add_argument("--sweeps", type=int, default=2)
    ap.add_argument("--min-gain", type=float, default=0.002, help="gain minimal sur la moyenne des 2 proxys pour changer un paramètre")
    ap.add_argument("--out", default=None)
    for name, (dv, da) in DEFAULTS.items():
        ap.add_argument(f"--{name}-v", type=float, default=dv)
        ap.add_argument(f"--{name}-a", type=float, default=da)
    a = ap.parse_args()
    data = load()
    if a.tune:
        tune(data, a.eval_cmd, a.sweeps, a.min_gain, a.out or "submission_tuned.csv")
    else:
        params = {n: [getattr(a, f"{n}_v"), getattr(a, f"{n}_a")] for n in DEFAULTS}
        out = a.out or "submission_remix.csv"
        build(data, params).to_csv(out, index=False)
        print(f"Écrit {out} avec {params}")
