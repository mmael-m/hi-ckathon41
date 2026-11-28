"""
Pipeline complet d'entraînement et d'inférence (from scratch, sans modèle pré-entraîné).

Entraînement en flux (chunks de 50 000 lignes) sur les 869 896 discours de x_train_final.csv :
  1. Estimateur contextuel de Valence/Arousal (V_ctx, A_ctx) tenant compte des négations et du style procédural
  2. Régression Ridge L2 en streaming sur variables hors-NRC (GloVe + prosodie + thèmes + source)
  3. Modèle texte linéaire creux haché (1-2 grammes de mots + 4-grammes de caractères) entraîné par Adam
  4. Mélange adaptatif selon la fiabilité NRC + calibration CCC sur tranche fiable -> submission_vad.csv
"""

from __future__ import annotations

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
MIN_TRAIN_LEX_REL = 0.35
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


def main() -> None:
    t_start = time.time()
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

    # Étape 3 (Passe 2 sur le train) : Accumulation des équations normales (Ridge) + entraînement Adam (TextStudent)
    print("[3/5] Pass 2 over train: fitting StreamingRidge & SparseHashedTextStudent...")
    text_student = SparseHashedTextStudent(dim=32768, n_targets=2, l2=1e-4, lr=0.04)

    rng = np.random.default_rng(42)
    for i, chunk in enumerate(pd.read_csv(TRAIN_PATH, chunksize=CHUNK_SIZE, dtype=train_dtypes)):
        X = extract_dense_features(chunk, topic_patterns)
        Y, _, _, lex_rel = build_targets(chunk)

        # Sélection des lignes avec couverture NRC > 0 et fiabilité >= 0.35 (sans exclure les discours courts),
        # pondérées par lex_rel afin de limiter le biais de sélection.
        cov = chunk["nrc_word_coverage"].to_numpy(dtype=np.float32)
        train_mask = (cov > 0.0) & (lex_rel >= MIN_TRAIN_LEX_REL)

        if np.any(train_mask):
            ridge.partial_fit_accumulate(
                X[train_mask],
                Y[train_mask],
                sample_weight=lex_rel[train_mask],
            )

            # Mélange aléatoire des indices retenus du bloc pour former des mini-lots Adam équilibrés
            texts = chunk["clean_text"].fillna("").astype(str).tolist()
            hi_idx = np.where(train_mask)[0]
            rng.shuffle(hi_idx)
            for start in range(0, len(hi_idx), BATCH_SIZE):
                b_idx = hi_idx[start : start + BATCH_SIZE]
                b_texts = [texts[j] for j in b_idx]
                text_student.fit_batch(b_texts, Y[b_idx], weights=lex_rel[b_idx])

        if (i + 1) % 3 == 0:
            print(f"  Training pass: {(i + 1) * CHUNK_SIZE:,} rows ({time.time() - t_start:.1f}s)...")

    # Résolution exacte du système linéaire Ridge une fois tous les blocs accumulés
    ridge.solve()
    print(f"  Models trained in {time.time() - t_start:.1f}s")

    # Étape 4 (Passe 3 sur le test) : Prédictions par blocs puis calibration finale pour le CCC
    print("[4/5] Running inference on x_test_final.csv...")
    all_ids: List[np.ndarray] = []
    all_v: List[np.ndarray] = []
    all_a: List[np.ndarray] = []
    all_v_ctx: List[np.ndarray] = []
    all_a_ctx: List[np.ndarray] = []
    all_lex_rel: List[np.ndarray] = []

    for i, chunk in enumerate(pd.read_csv(TEST_PATH, chunksize=CHUNK_SIZE, dtype=test_dtypes)):
        X_te = extract_dense_features(chunk, topic_patterns)
        v_ctx, a_ctx, lex_rel = compute_contextual_vad(chunk)
        pred_r = ridge.predict(X_te)
        pred_t = text_student.predict(chunk["clean_text"].fillna("").astype(str).tolist())

        v_pred, a_pred = blend_predictions(v_ctx, a_ctx, lex_rel, pred_r, pred_t)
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
    main()
