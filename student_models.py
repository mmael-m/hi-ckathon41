"""Ingénierie de variables sans lexique NRC, régression Ridge en streaming et modèle texte haché pur NumPy."""

from __future__ import annotations

import re
import zlib
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from topics import compute_topic_features

# Tokenisation rapide des mots et séquences d'exclamation/interrogation pour le modèle texte
_WORD_RE = re.compile(r"\w+|[!?]+")


def extract_dense_features(
    df: pd.DataFrame,
    topic_patterns: Dict[str, Any],
) -> np.ndarray:
    """Construit la matrice dense des variables hors NRC/ctx (GloVe, prosodie, source, thèmes).

    On exclut explicitement toutes les colonnes commençant par `nrc_` ou `ctx_` afin que
    les modèles élèves sachent prédire la Valence/Arousal même lorsque la couverture NRC est faible ou nulle.
    """
    glove_cols = [f"glove_mean_{i:02d}" for i in range(50)]
    non_nrc_cols = [
        c
        for c in df.columns
        if c not in ("id", "clean_text", "date", "source")
        and not c.startswith("nrc_")
        and not c.startswith("ctx_")
    ]

    base = df[non_nrc_cols].to_numpy(dtype=np.float32)
    glove = df[glove_cols].to_numpy(dtype=np.float32)
    glove_norm = np.linalg.norm(glove, axis=1, keepdims=True)

    # Transformations non linéaires de la longueur, de la ponctuation et de la politesse
    log_words = df["log_n_words"].to_numpy(dtype=np.float32)
    exc_log = np.log1p(np.maximum(df["exclamation_density"].to_numpy(dtype=np.float32), 0.0))
    q_log = np.log1p(np.maximum(df["question_density"].to_numpy(dtype=np.float32), 0.0))
    rep_log = np.log1p(np.maximum(df["repeated_punctuation_density"].to_numpy(dtype=np.float32), 0.0))
    polite = df["en_polite_address_density"].to_numpy(dtype=np.float32)

    nonlinear = np.column_stack(
        [
            glove_norm[:, 0],
            log_words * log_words,
            exc_log,
            q_log,
            rep_log,
            polite * polite,
            exc_log / (1.0 + log_words),
            polite / (1.0 + log_words),
        ]
    ).astype(np.float32)

    # Encodage one-hot du parlement source (italia sert de catégorie de référence si absente)
    src = df["source"].to_numpy() if "source" in df.columns else np.full(len(df), "italia")
    src_ohe = np.column_stack(
        [
            (src == "assemblee").astype(np.float32),
            (src == "senat").astype(np.float32),
            (src == "uk_commons").astype(np.float32),
            (src == "us_congress").astype(np.float32),
        ]
    )

    # Extraction des 10 densités thématiques via topics.py
    topic_feats = compute_topic_features(
        df["clean_text"],
        df["source"] if "source" in df.columns else None,
        topic_patterns,
        log_words,
    )

    return np.hstack([base, nonlinear, src_ohe, topic_feats]).astype(np.float32)


class StreamingRidge:
    """Régression linéaire Ridge (L2) exacte par blocs via les équations normales (X^T X + αI)w = X^T Y."""

    def __init__(self, n_features: int, alpha: float = 50.0) -> None:
        self.n_features = n_features
        self.alpha = alpha
        self.count = 0
        self.sum_x = np.zeros(n_features, dtype=np.float64)
        self.sum_x2 = np.zeros(n_features, dtype=np.float64)
        # +1 pour la colonne de biais (intercept) en position 0
        self.xtx = np.zeros((n_features + 1, n_features + 1), dtype=np.float64)
        self.xty: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None

    def partial_fit_stats(self, X: np.ndarray) -> None:
        """Passe 1 : accumule les sommes et sommes des carrés pour centrer-réduire en streaming."""
        X64 = X.astype(np.float64)
        self.count += len(X64)
        self.sum_x += X64.sum(axis=0)
        self.sum_x2 += (X64 * X64).sum(axis=0)

    def finalize_stats(self) -> None:
        """Calcule la moyenne et l'écart-type globaux à l'issue de la passe 1."""
        self.mean_ = self.sum_x / max(self.count, 1)
        var = np.maximum(self.sum_x2 / max(self.count, 1) - self.mean_ ** 2, 1e-12)
        self.std_ = np.sqrt(var) + 1e-6

    def partial_fit_accumulate(self, X: np.ndarray, Y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        """Passe 2 : normalise le bloc, applique sqrt(poids) et accumule X^T X et X^T Y."""
        assert self.mean_ is not None and self.std_ is not None
        Xn = (X.astype(np.float64) - self.mean_) / self.std_
        Xd = np.column_stack([np.ones(len(Xn), dtype=np.float64), Xn])
        Y64 = Y.astype(np.float64)
        if sample_weight is not None:
            # Multiplier X et Y par sqrt(w) équivaut à résoudre les moindres carrés pondérés par w
            sw = np.sqrt(sample_weight.astype(np.float64))[:, None]
            Xd = Xd * sw
            Y64 = Y64 * sw
        self.xtx += Xd.T @ Xd
        if self.xty is None:
            self.xty = np.zeros((Xd.shape[1], Y64.shape[1]), dtype=np.float64)
        self.xty += Xd.T @ Y64

    def solve(self) -> None:
        """Résout le système linéaire régularisé (sans pénaliser l'intercept en [0, 0])."""
        assert self.xty is not None
        reg = np.eye(self.n_features + 1, dtype=np.float64) * self.alpha
        reg[0, 0] = 0.0
        self.weights_ = np.linalg.solve(self.xtx + reg, self.xty)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prédit les cibles après standardisation avec les statistiques du train."""
        assert self.mean_ is not None and self.std_ is not None and self.weights_ is not None
        Xn = (X.astype(np.float64) - self.mean_) / self.std_
        Xd = np.column_stack([np.ones(len(Xn), dtype=np.float64), Xn])
        return (Xd @ self.weights_).astype(np.float32)


class SparseHashedTextStudent:
    """Modèle linéaire creux pur NumPy (1-2 grammes de mots + 4-grammes de caractères) hachés et entraînés par Adam."""

    def __init__(self, dim: int = 2 ** 20, n_targets: int = 4, l2: float = 1e-5, lr: float = 0.02) -> None:
        assert dim & (dim - 1) == 0, "dim doit être une puissance de 2 (masque = dim - 1)"
        self.dim = dim
        self.n_targets = n_targets
        self.l2 = l2
        self.lr = lr
        self.W = np.zeros((dim, n_targets), dtype=np.float32)
        self.b = np.zeros(n_targets, dtype=np.float32)
        # États du premier et second moment pour l'optimiseur Adam
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.step = 0

    def _featurize_doc(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """Projette un texte dans un espace haché signé (feature hashing CRC32) puis applique TF sublinéaire + norme L2."""
        tokens = _WORD_RE.findall(text.lower()[:1600])
        counts: Dict[int, float] = {}
        mask = self.dim - 1

        # Unigrammes et bigrammes de mots (le bit 16 du hash donne un signe ±1 pour limiter les collisions)
        prev = None
        for tok in tokens:
            h = zlib.crc32(tok.encode("utf-8"))
            idx = h & mask
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            counts[idx] = counts.get(idx, 0.0) + sign
            if prev is not None:
                bh = zlib.crc32(f"{prev}_{tok}".encode("utf-8"))
                bidx = bh & mask
                bsign = 1.0 if ((bh >> 16) & 1) == 0 else -1.0
                counts[bidx] = counts.get(bidx, 0.0) + 0.8 * bsign
            prev = tok

        # 4-grammes de caractères (sur les 800 premiers caractères, pas de 2 pour rester rapide)
        clean_s = f" {text.lower()[:800]} "
        if len(clean_s) >= 4:
            for i in range(0, len(clean_s) - 3, 2):
                ch = clean_s[i : i + 4]
                h = zlib.crc32(ch.encode("utf-8"))
                idx = h & mask
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                counts[idx] = counts.get(idx, 0.0) + 0.45 * sign

        if not counts:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        idxs = np.fromiter(counts.keys(), dtype=np.int32, count=len(counts))
        vals = np.fromiter(counts.values(), dtype=np.float32, count=len(counts))
        # Compression logarithmique des fréquences + normalisation L2 par document
        vals = np.sign(vals) * (1.0 + np.log1p(np.abs(vals)))
        norm = float(np.linalg.norm(vals))
        if norm > 0.0:
            vals /= norm
        return idxs, vals

    def fit_batch(self, texts: List[str], Y: np.ndarray, weights: np.ndarray | None = None) -> float:
        """Exécute un pas d'Adam sur un mini-lot de textes en ne mettant à jour que les poids actifs."""
        n = len(texts)
        if n == 0:
            return 0.0
        docs = [self._featurize_doc(t) for t in texts]
        preds = np.broadcast_to(self.b, (n, self.n_targets)).copy()
        for i, (idxs, vals) in enumerate(docs):
            if len(idxs) > 0:
                preds[i] += vals @ self.W[idxs]

        # Calcul de la perte MSE pondérée (poids linéaires dans la loss, non élevés au carré)
        diff = preds - Y
        if weights is not None:
            w = weights[:, None]
            loss = float(np.mean(w * diff * diff))
            diff = diff * w
        else:
            loss = float(np.mean(diff * diff))
        grad_out = (2.0 / n) * diff

        # Accumulation des gradients par indice actif de chaque document du mini-lot
        grad_idx_list: List[np.ndarray] = []
        grad_val_list: List[np.ndarray] = []
        for i, (idxs, vals) in enumerate(docs):
            if len(idxs) > 0:
                grad_idx_list.append(idxs)
                grad_val_list.append(vals[:, None] * grad_out[i : i + 1, :])

        self.step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        lr_t = self.lr * np.sqrt(1.0 - beta2 ** self.step) / (1.0 - beta1 ** self.step)

        # Mise à jour Adam du biais
        gb = grad_out.sum(axis=0)
        self.mb = beta1 * self.mb + (1.0 - beta1) * gb
        self.vb = beta2 * self.vb + (1.0 - beta2) * (gb * gb)
        self.b -= lr_t * self.mb / (np.sqrt(self.vb) + eps)

        # Mise à jour Adam creuse des poids actifs uniquement : tri + reduceat plus rapides que np.add.at
        if grad_idx_list:
            all_idx = np.concatenate(grad_idx_list)
            all_g = np.vstack(grad_val_list)
            order = np.argsort(all_idx, kind="mergesort")
            s_idx = all_idx[order]
            s_g = all_g[order]
            is_new = np.empty(len(s_idx), dtype=bool)
            is_new[0] = True
            is_new[1:] = s_idx[1:] != s_idx[:-1]
            starts = np.flatnonzero(is_new)
            uniq_idx = s_idx[starts]
            g_sum = np.add.reduceat(s_g, starts, axis=0)
            g_sum += self.l2 * self.W[uniq_idx]

            self.mW[uniq_idx] = beta1 * self.mW[uniq_idx] + (1.0 - beta1) * g_sum
            self.vW[uniq_idx] = beta2 * self.vW[uniq_idx] + (1.0 - beta2) * (g_sum * g_sum)
            self.W[uniq_idx] -= lr_t * self.mW[uniq_idx] / (np.sqrt(self.vW[uniq_idx]) + eps)

        return loss

    def predict(self, texts: List[str]) -> np.ndarray:
        """Prédit (N, n_targets) à partir du texte brut uniquement."""
        n = len(texts)
        preds = np.broadcast_to(self.b, (n, self.n_targets)).copy()
        for i, t in enumerate(texts):
            idxs, vals = self._featurize_doc(t)
            if len(idxs) > 0:
                preds[i] += vals @ self.W[idxs]
        return preds
