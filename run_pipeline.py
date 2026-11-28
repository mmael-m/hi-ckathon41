"""
Pipeline complet d'entraînement et d'inférence (from scratch, sans modèle pré-entraîné).

Entraînement en flux (chunks de 50 000 lignes) sur les 869 896 discours de x_train_final.csv :
  1. Estimateur contextuel de Valence/Arousal (V_ctx, A_ctx) tenant compte des négations et du style procédural
  2. Régression Ridge L2 en streaming sur variables hors-NRC (GloVe + prosodie + thèmes + source)
  3. Modèle texte linéaire creux haché (1-2 grammes de mots + 4-grammes de caractères) entraîné par Adam
  4. Mélange adaptatif selon la fiabilité NRC + calibration CCC sur tranche fiable -> submission_vad.csv
"""

from __future__ import annotations

import argparse
import os
import time
from typing import List, Tuple

import numpy as np
import pandas as pd

from contextual_vad import compute_contextual_vad
from student_models import (
    SparseHashedTextStudent,
    StreamingRidge,
    extract_dense_features,
)
from topics import compile_topic_patterns, load_topic_dictionary

TRAIN_PATH = "x_train_final.csv"
TEST_PATH = "x_test_final.csv"
TEMPLATE_PATH = "y_test_zero.csv"
DICT_PATH = "dictionnaire_thematiques_parlement.xlsx"
OUT_PATH = "submission_vad.csv"
OUT_VALENCE_PATH = "submission_valence.csv"
OUT_AROUSAL_PATH = "submission_arousal.csv"

CHUNK_SIZE = 50_000
BATCH_SIZE = 512
MIN_TRAIN_LEX_REL = 0.0   # 0.0 = toutes les lignes avec cov > 0 (ancien comportement : 0.35)
WEIGHT_FLOOR = 0.10       # poids minimal d'une ligne d'entraînement (évite des poids ~0)
VAL_MOD = 20              # lignes de validation : id % 20 == 0 (~5 %), jamais utilisées pour entraîner
TEXT_DIM = 2 ** 20
TEXT_EPOCHS = 2
TEXT_LR = 0.04
LR_DECAY = 0.5            # lr de l'époque e = TEXT_LR * LR_DECAY**e
CAL_LEX_REL_THRESHOLD = 0.60


def build_targets(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calcule la matrice cible à 2 colonnes [v_ctx, a_ctx] et l'indice de fiabilité NRC."""
    v_ctx, a_ctx, lex_rel = compute_contextual_vad(df)
    Y = np.column_stack([v_ctx, a_ctx]).astype(np.float32)
    return Y, v_ctx, a_ctx, lex_rel


def get_dtypes(csv_path: str) -> dict[str, str]:
    """Détermine les types mémoire compacts (float32, int64, object) pour limiter la RAM lors de la lecture CSV."""
    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    dtypes: dict[str, str] = {}
    for c in cols:
        if c == "id":
            dtypes[c] = "int64"
        elif c in ("clean_text", "date", "source"):
            dtypes[c] = "object"
        else:
            dtypes[c] = "float32"
    return dtypes


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def validation_report(val: dict, ridge: StreamingRidge, text_student: SparseHashedTextStudent) -> None:
    """Corrélation des élèves avec v_ctx/a_ctx sur les lignes de validation, par tranche de fiabilité NRC.

    On n'évalue que les lignes avec cov > 0 (sinon v_ctx n'a aucun sens). Rappel : ça mesure
    la fidélité à l'heuristique, pas la corrélation avec la vraie cible.
    """
    X = np.vstack(val["X"])
    Y = np.vstack(val["Y"])
    rel = np.concatenate(val["rel"])
    cov = np.concatenate(val["cov"])
    texts = [t for chunk in val["texts"] for t in chunk]
    pr = ridge.predict(X)
    pt = text_student.predict(texts)
    pe = np.column_stack([0.83 * pr[:, 0] + 0.17 * pt[:, 0], 0.82 * pr[:, 1] + 0.18 * pt[:, 1]])

    bins = [(0.0, 0.15), (0.15, 0.35), (0.35, 0.60), (0.60, 1.01)]
    print("\n=== VALIDATION (corrélation avec v_ctx / a_ctx, lignes cov > 0) ===")
    print(f"{'tranche lex_rel':<16}{'n':>7} | {'V ridge':>8}{'V texte':>8}{'V ens.':>8} | {'A ridge':>8}{'A texte':>8}{'A ens.':>8}")
    for lo, hi in bins:
        m = (cov > 0) & (rel >= lo) & (rel < hi)
        if m.sum() < 50:
            continue
        row = [pearson(p[m, k], Y[m, k]) for k in (0, 1) for p in (pr, pt, pe)]
        print(f"[{lo:.2f}, {min(hi, 1.0):.2f}){'':<4}{int(m.sum()):>7} | {row[0]:>8.3f}{row[1]:>8.3f}{row[2]:>8.3f} | {row[3]:>8.3f}{row[4]:>8.3f}{row[5]:>8.3f}")
    m = cov > 0
    row = [pearson(p[m, k], Y[m, k]) for k in (0, 1) for p in (pr, pt, pe)]
    print(f"{'toutes':<16}{int(m.sum()):>7} | {row[0]:>8.3f}{row[1]:>8.3f}{row[2]:>8.3f} | {row[3]:>8.3f}{row[4]:>8.3f}{row[5]:>8.3f}\n")


def blend_predictions(
    v_ctx: np.ndarray,
    a_ctx: np.ndarray,
    lex_rel: np.ndarray,
    pred_ridge: np.ndarray,
    pred_text: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Combine l'estimateur contextuel NRC (v_ctx, a_ctx) avec les modèles hors-NRC (Ridge + texte haché).

    Lorsque la fiabilité lexicale lex_rel est élevée, on fait fortement confiance à v_ctx/a_ctx
    (85 % ctx + 15 % hors-NRC) ; lorsqu'elle est nulle, on bascule à 100 % sur l'ensemble hors-NRC.
    """
    pr = np.clip(pred_ridge, 0.02, 0.98)
    pt = np.clip(pred_text, 0.02, 0.98)

    # Ensemble hors-NRC : le Ridge sur variables denses domine, complété par le modèle texte haché
    v_non_nrc = 0.83 * pr[:, 0] + 0.17 * pt[:, 0]
    a_non_nrc = 0.82 * pr[:, 1] + 0.18 * pt[:, 1]

    # Pondération adaptative selon la fiabilité du lexique NRC sur la phrase
    w_ctx = 0.85 * lex_rel
    v_final = w_ctx * v_ctx + (1.0 - w_ctx) * v_non_nrc
    a_final = w_ctx * a_ctx + (1.0 - w_ctx) * a_non_nrc

    return (
        np.clip(v_final, 0.02, 0.98).astype(np.float32),
        np.clip(a_final, 0.02, 0.98).astype(np.float32),
    )


def calibrate_for_ccc(
    preds: np.ndarray,
    ref_mean: float,
    ref_std: float,
) -> np.ndarray:
    """Restaure la dispersion perdue par la moyenne d'ensemble pour optimiser le CCC de Lin.

    Une transformation affine vers (ref_mean, ref_std) conserve la corrélation de Pearson
    tout en évitant la contraction de variance qui pénalise le facteur d'échelle du CCC.
    """
    p_mean = float(np.mean(preds))
    p_std = float(np.std(preds))
    if p_std < 1e-6:
        return preds
    calibrated = ref_mean + (ref_std / p_std) * (preds - p_mean)
    return np.clip(calibrated, 0.02, 0.98).astype(np.float32)


def main(args: argparse.Namespace) -> None:
    t_start = time.time()
    min_rel, dim, epochs = args.train_min_rel, args.dim, args.epochs
    print(f"Config: train_min_rel={min_rel} dim={dim} epochs={epochs}")
    # Étape 1 : Chargement et compilation du dictionnaire thématique trilingue (FR/EN/IT)
    print("[1/5] Loading trilingual parliamentary topic dictionary...")
    topics = load_topic_dictionary(DICT_PATH)
    topic_patterns = compile_topic_patterns(topics)
    train_dtypes = get_dtypes(TRAIN_PATH)
    test_dtypes = get_dtypes(TEST_PATH)

    # Étape 2 (Passe 1 sur le train) : Calcul de la moyenne et de l'écart-type globaux de X pour le Ridge
    print("[2/5] Pass 1 over train to compute feature statistics...")
    ridge: StreamingRidge | None = None
    for i, chunk in enumerate(pd.read_csv(TRAIN_PATH, chunksize=CHUNK_SIZE, dtype=train_dtypes)):
        X = extract_dense_features(chunk, topic_patterns)
        if ridge is None:
            ridge = StreamingRidge(n_features=X.shape[1], alpha=120.0)
        ridge.partial_fit_stats(X)
        if (i + 1) % 5 == 0:
            print(f"  Stats pass: {(i + 1) * CHUNK_SIZE:,} rows...")
    assert ridge is not None
    ridge.finalize_stats()

    # Étape 3 : Ridge (une seule passe) + texte haché (plusieurs époques, lr décroissant)
    print("[3/5] Training StreamingRidge & SparseHashedTextStudent...")
    text_student = SparseHashedTextStudent(dim=dim, n_targets=2, l2=1e-4, lr=TEXT_LR)
    val: dict = {"X": [], "Y": [], "rel": [], "cov": [], "texts": []}
    rng = np.random.default_rng(42)

    for epoch in range(epochs):
        text_student.lr = TEXT_LR * (LR_DECAY ** epoch)
        n_used = n_seen = 0
        for i, chunk in enumerate(pd.read_csv(TRAIN_PATH, chunksize=CHUNK_SIZE, dtype=train_dtypes)):
            Y, _, _, lex_rel = build_targets(chunk)
            cov = chunk["nrc_word_coverage"].to_numpy(dtype=np.float32)
            is_val = (chunk["id"].to_numpy() % VAL_MOD) == 0
            texts = chunk["clean_text"].fillna("").astype(str).tolist()

            # Lignes d'entraînement : couverture NRC > 0, hors validation, poids = lex_rel (plancher WEIGHT_FLOOR)
            train_mask = (cov > 0.0) & (lex_rel >= min_rel) & ~is_val
            weights = np.maximum(lex_rel, WEIGHT_FLOOR).astype(np.float32)
            n_used += int(train_mask.sum())
            n_seen += len(chunk)

            if epoch == 0:
                X = extract_dense_features(chunk, topic_patterns)
                if np.any(train_mask):
                    ridge.partial_fit_accumulate(X[train_mask], Y[train_mask], sample_weight=weights[train_mask])
                if np.any(is_val):
                    val["X"].append(X[is_val])
                    val["Y"].append(Y[is_val])
                    val["rel"].append(lex_rel[is_val])
                    val["cov"].append(cov[is_val])
                    val["texts"].append([texts[j] for j in np.where(is_val)[0]])

            idx = np.where(train_mask)[0]
            rng.shuffle(idx)
            for start_b in range(0, len(idx), BATCH_SIZE):
                b_idx = idx[start_b : start_b + BATCH_SIZE]
                text_student.fit_batch([texts[j] for j in b_idx], Y[b_idx], weights=weights[b_idx])

            if (i + 1) % 3 == 0:
                print(f"  Epoch {epoch + 1}/{epochs}: {(i + 1) * CHUNK_SIZE:,} rows ({time.time() - t_start:.1f}s)...")
        print(f"  Epoch {epoch + 1}: {n_used:,} / {n_seen:,} lignes utilisées pour l'entraînement ({100 * n_used / max(n_seen, 1):.1f} %)")
        if epoch == 0:
            ridge.solve()  # le Ridge n'a besoin que d'une passe

    print(f"  Models trained in {time.time() - t_start:.1f}s")
    validation_report(val, ridge, text_student)
    if args.validate_only:
        return

    # Étape 4 (Passe 3 sur le test) : Prédictions par blocs puis calibration finale pour le CCC
    print("[4/5] Running inference on x_test_final.csv...")
    all_ids: List[np.ndarray] = []
    all_v: List[np.ndarray] = []
    all_a: List[np.ndarray] = []
    all_v_ctx: List[np.ndarray] = []
    all_a_ctx: List[np.ndarray] = []
    all_lex_rel: List[np.ndarray] = []
    all_pr: List[np.ndarray] = []
    all_pt: List[np.ndarray] = []
    all_lw: List[np.ndarray] = []
    all_src: List[np.ndarray] = []

    for i, chunk in enumerate(pd.read_csv(TEST_PATH, chunksize=CHUNK_SIZE, dtype=test_dtypes)):
        X_te = extract_dense_features(chunk, topic_patterns)
        v_ctx, a_ctx, lex_rel = compute_contextual_vad(chunk)
        pred_r = ridge.predict(X_te)
        pred_t = text_student.predict(chunk["clean_text"].fillna("").astype(str).tolist())

        v_pred, a_pred = blend_predictions(v_ctx, a_ctx, lex_rel, pred_r, pred_t)
        all_pr.append(pred_r)
        all_pt.append(pred_t.astype(np.float32))
        all_lw.append(chunk["log_n_words"].to_numpy(dtype=np.float32))
        all_src.append(chunk["source"].astype(str).to_numpy() if "source" in chunk.columns else np.full(len(chunk), "italia"))
        all_ids.append(chunk["id"].to_numpy(dtype=np.int64))
        all_v.append(v_pred)
        all_a.append(a_pred)
        all_v_ctx.append(v_ctx)
        all_a_ctx.append(a_ctx)
        all_lex_rel.append(lex_rel)

        if (i + 1) % 3 == 0:
            print(f"  Inference: {(i + 1) * CHUNK_SIZE:,} test rows...")

    v_cat = np.concatenate(all_v)
    a_cat = np.concatenate(all_a)
    v_ctx_cat = np.concatenate(all_v_ctx)
    a_ctx_cat = np.concatenate(all_a_ctx)
    lex_rel_cat = np.concatenate(all_lex_rel)

    # Sauvegarde des composantes brutes : remix.py peut re-mélanger / régler les poids en quelques secondes
    np.savez_compressed(
        "inference_outputs.npz",
        id=np.concatenate(all_ids),
        v_ctx=v_ctx_cat,
        a_ctx=a_ctx_cat,
        lex_rel=lex_rel_cat,
        pred_r=np.vstack(all_pr),
        pred_t=np.vstack(all_pt),
        log_n_words=np.concatenate(all_lw),
        source=np.concatenate(all_src).astype("U16"),
    )
    print("Saved inference_outputs.npz")

    # Calcul des statistiques de référence uniquement sur les lignes à forte fiabilité NRC (lex_rel >= 0.60)
    # afin d'éviter la distorsion due aux discours à couverture nulle ou à 1 seul mot reconnu.
    cal_mask = lex_rel_cat >= CAL_LEX_REL_THRESHOLD
    if not np.any(cal_mask):
        cal_mask = np.ones_like(lex_rel_cat, dtype=bool)

    v_cal = calibrate_for_ccc(
        v_cat,
        float(np.mean(v_ctx_cat[cal_mask])),
        float(np.std(v_ctx_cat[cal_mask])),
    )
    a_cal = calibrate_for_ccc(
        a_cat,
        float(np.mean(a_ctx_cat[cal_mask])),
        float(np.std(a_ctx_cat[cal_mask])),
    )

    sub = pd.DataFrame(
        {
            "id": np.concatenate(all_ids),
            "valence_chunks_weighted_mean": v_cal,
            "arousal_chunks_weighted_mean": a_cal,
        }
    )

    # Étape 5 : Vérification stricte de l'alignement avec y_test_zero.csv et écriture du CSV final
    print("[5/5] Verifying alignment & writing submission...")
    template = pd.read_csv(TEMPLATE_PATH, usecols=["id"])
    assert len(sub) == len(template), f"Row mismatch: {len(sub)} vs {len(template)}"
    assert (sub["id"].to_numpy() == template["id"].to_numpy()).all(), "ID ordering mismatch!"
    assert not sub.isna().any().any(), "NaN detected in submission!"

    sub.to_csv(OUT_PATH, index=False)
    sub[["id", "valence_chunks_weighted_mean"]].to_csv(OUT_VALENCE_PATH, index=False)
    sub[["id", "arousal_chunks_weighted_mean"]].to_csv(OUT_AROUSAL_PATH, index=False)
    print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1e6:.2f} MB) in {time.time() - t_start:.1f}s")
    print(f"Saved {OUT_VALENCE_PATH} & {OUT_AROUSAL_PATH}")
    print(sub[["valence_chunks_weighted_mean", "arousal_chunks_weighted_mean"]].describe())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-min-rel", type=float, default=MIN_TRAIN_LEX_REL, help="seuil lex_rel d'entraînement (ancien: 0.35)")
    ap.add_argument("--dim", type=int, default=TEXT_DIM, help="taille du hachage, puissance de 2 (ancien: 32768)")
    ap.add_argument("--epochs", type=int, default=TEXT_EPOCHS, help="époques du modèle texte (ancien: 1)")
    ap.add_argument("--validate-only", action="store_true", help="s'arrête après le rapport de validation (pas d'inférence test)")
    main(ap.parse_args())
