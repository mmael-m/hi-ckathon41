import re
from typing import Tuple
import numpy as np
import pandas as pd

# Expression régulière pour détecter les formules parlementaires standards (FR, EN, IT)
# qui n'expriment aucune émotion réelle (ouverture de séance, votes, appels au règlement, etc.)
_PROCEDURAL_RE = re.compile(
    r"(?:"
    # --- FRANÇAIS (Assemblée Nationale / Sénat) ---
    r"la s[ée]ance est (?:ouverte|lev[ée]e|suspendue|reprise)|"
    r"l'ordre du jour appelle|la suite de la discussion|"
    r"la parole est [àa] |je donne la parole [àa]|"
    r"quel est l'avis d(?:u gouvernement|e la commission)|"
    r"je mets aux voix|qui est pour|qui est contre|abstentions|"
    r"l'amendement n[°o]|sous-amendement n[°o]|article premier|article \d+|"
    r"question pr[ée]alable|rappel au r[èe]glement|"
    r"(?:est|n'est pas) adopt[ée]e?|scrutin public|"
    # --- ANGLAIS (US Congress / UK Parliament) ---
    r"i ask unanimous consent|without objection,? so ordered|"
    r"order for the quorum call|the clerk will call the roll|"
    r"motion to (?:lay on the table|recommit|adjourn|proceed)|"
    r"(?:was|is) agreed to|the (?:ayes|noes) have it|division! clear the lobby|"
    r"addressed the chair|yield(?:s|ing)? (?:the floor|back|time|\d+ minutes)|"
    r"reclaim(?:s|ing)? my time|"
    r"to ask the secretary of state|if (?:he|she) will make a statement|"
    r"point of order|parliamentary inquiry|move to strike the last word|"
    # --- ITALIEN (Camera dei Deputati / Senato) ---
    r"la seduta [èe] (?:aperta|tolta|sospesa)|"
    r"chiedo di parlare|ne ha facolt[aà]|richiamo al regolamento|"
    r"l'ordine del giorno reca|passiamo ai voti|la votazione [èe] aperta|la votazione [èe] chiusa|"
    r"(?:la camera|il senato) approva|non [èe] approvato|emendamento \d+|"
    # --- FORMULES D'ADRESSE ISOLÉES (ex: "Monsieur le Président." ou "Merci, monsieur le président." seul) ---
    r"^\s*(?:(?:merci|grazie)(?:\s+beaucoup)?,?\s+)?"
    r"(?:mr\.|mrs\.|ms\.|madame|monsieur|signor|signora|onorevole)\s+"
    r"(?:president|speaker|chairman|chairwoman|le pr[ée]sident|la pr[ée]sidente|le ministre|la ministre|presidente)[\.,:;]?\s*$"
    r")",
    flags=re.IGNORECASE,
)


def detect_procedural_score(df: pd.DataFrame) -> np.ndarray:
    """Calcule une probabilité entre [0, 1] qu'une phrase soit purement administrative/procédurale."""
    # 1. Extraction des indices de structure et de politesse
    n_words = np.expm1(df["log_n_words"].to_numpy(dtype=np.float32))
    polite = df["en_polite_address_density"].to_numpy(dtype=np.float32)
    addr = df["native_address_density"].to_numpy(dtype=np.float32)
    title_frac = df["native_titlecase_word_fraction"].to_numpy(dtype=np.float32)
    
    # Indices d'émotion réelle (pour éviter de bloquer un vrai discours passionné)
    exc = df["exclamation_density"].to_numpy(dtype=np.float32)
    neg = df["native_negations_density"].to_numpy(dtype=np.float32)
    emo_mag = df["ctx_lexical_emotional_magnitude_mean"].to_numpy(dtype=np.float32)

    # 2. Recherche des formules parlementaires au DÉBUT et à la FIN du texte
    # (car les clôtures de vote ou de séance arrivent souvent dans les derniers mots)
    texts = df["clean_text"].fillna("").astype(str).tolist()
    regex_hit = np.fromiter(
        (
            1.0 if _PROCEDURAL_RE.search(t if len(t) <= 600 else f"{t[:300]} {t[-300:]}") else 0.0
            for t in texts
        ),
        dtype=np.float32,
        count=len(texts),
    )

    # 3. Pondération par la longueur : les phrases procédurales sont généralement courtes
    short_polite = np.clip((polite - 0.05) / 0.20, 0.0, 1.0) * np.clip(35.0 / np.maximum(n_words, 1.0), 0.35, 1.0)
    short_title = np.clip((title_frac - 0.22) / 0.35, 0.0, 1.0) * np.clip(20.0 / np.maximum(n_words, 1.0), 0.0, 1.0)

    # Score brut combinant regex, politesse et titres honorifiques
    raw = (
        0.75 * regex_hit * np.clip(60.0 / np.maximum(n_words, 5.0), 0.45, 1.0)
        + 0.45 * short_polite
        + 0.20 * short_title
        + 0.15 * np.clip(addr / 0.15, 0.0, 1.0)
    )

    # 4. Amortissement (sécurité) : si la phrase contient des '!', des négations ou des mots forts,
    # on réduit fortement la probabilité qu'elle soit neutre
    damp = np.exp(-0.9 * np.minimum(exc, 3.0) - 2.5 * np.maximum(emo_mag - 0.18, 0.0) - 3.0 * neg)
    
    return np.clip(raw * damp, 0.0, 0.95).astype(np.float32)


def compute_contextual_vad(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruit la Valence et l'Arousal corrigés dans [0, 1] à partir du lexique NRC et du contexte.
    
    Retourne :
        v_ctx : Valence corrigée (0 = très négatif, 0.5 = neutre, 1 = très positif)
        a_ctx : Arousal corrigé (0 = très calme, 1 = très intense/excité)
        lex_rel : Indice de confiance [0, 1] du dictionnaire NRC sur cette phrase
    """
    # --- 1. FIABILITÉ DU LEXIQUE NRC SUR LA PHRASE ---
    # Plus la phrase contient de mots reconnus par le dictionnaire NRC, plus lex_rel est proche de 1
    cov = df["nrc_word_coverage"].to_numpy(dtype=np.float32)
    hits = np.expm1(df["nrc_hit_count_log"].to_numpy(dtype=np.float32))
    n_words = np.expm1(df["log_n_words"].to_numpy(dtype=np.float32))
    lex_rel = np.clip(cov / 0.70, 0.0, 1.0) * (1.0 - np.exp(-hits / 3.5))
    lex_rel = np.where(cov <= 0.0, 0.0, lex_rel).astype(np.float32)

    # --- 2. CALCUL DE LA VALENCE (POSITIF VS NÉGATIF) ---
    v_mean = df["nrc_V_mean"].to_numpy(dtype=np.float32)
    v_med = df["nrc_V_median"].to_numpy(dtype=np.float32)
    v_q10 = df["nrc_V_q10"].to_numpy(dtype=np.float32)
    v_q90 = df["nrc_V_q90"].to_numpy(dtype=np.float32)
    v_hi = df["nrc_V_fraction_above_060"].to_numpy(dtype=np.float32)
    v_lo = df["nrc_V_fraction_below_040"].to_numpy(dtype=np.float32)
    v_d = df["nrc_D_mean"].to_numpy(dtype=np.float32)

    ext_pos = df["ctx_extreme_positive_fraction"].to_numpy(dtype=np.float32)
    ext_neg = df["ctx_extreme_negative_fraction"].to_numpy(dtype=np.float32)
    pos_hi_a = df["ctx_positive_high_arousal_fraction"].to_numpy(dtype=np.float32)
    neg_hi_a = df["ctx_negative_high_arousal_fraction"].to_numpy(dtype=np.float32)

    neg_hit = df["ctx_negation_scope_hit_fraction"].to_numpy(dtype=np.float32)
    neg_pos = df["ctx_negation_scope_positive_fraction"].to_numpy(dtype=np.float32)
    neg_neg = df["ctx_negation_scope_negative_fraction"].to_numpy(dtype=np.float32)
    neg_v_mean = df["ctx_negation_scope_valence_mean"].to_numpy(dtype=np.float32)
    nat_neg = df["native_negations_density"].to_numpy(dtype=np.float32)
    en_neg = df["en_negation_density"].to_numpy(dtype=np.float32)

    en_pos_f = df["en_positive_frame_density"].to_numpy(dtype=np.float32)
    en_neg_f = df["en_negative_frame_density"].to_numpy(dtype=np.float32)
    nat_pos_f = df["native_positive_frame_density"].to_numpy(dtype=np.float32)
    nat_neg_f = df["native_negative_frame_density"].to_numpy(dtype=np.float32)
    en_thanks = df["en_thanks_density"].to_numpy(dtype=np.float32)
    en_confront = df["en_confrontation_density"].to_numpy(dtype=np.float32)
    en_coop = df["en_cooperation_density"].to_numpy(dtype=np.float32)

    # A. Base lexicale : mélange moyenne, médiane et extrêmes (q10/q90)
    v_tail_mid = 0.5 * (v_q10 + v_q90)
    v_base = 0.58 * v_mean + 0.24 * v_med + 0.18 * v_tail_mid

    # B. Asymétrie des mots extrêmes (centrée autour des moyennes du corpus pour ne pas fausser la moyenne globale)
    v_asym = (
        0.10 * ((v_hi - v_lo) - 0.243)
        + 0.14 * ((ext_pos - ext_neg) - 0.132)
        + 0.12 * ((pos_hi_a - neg_hi_a) - 0.035)
        + 0.07 * (v_d - 0.549)
    )

    # C. Ton pragmatique (remerciements/coopération = bonus positif, confrontation = malus négatif)
    v_frame = (
        0.22 * np.clip(en_pos_f - en_neg_f, -0.2, 0.2)
        + 0.22 * np.clip(nat_pos_f - nat_neg_f, -0.2, 0.2)
        + 0.18 * np.clip(en_thanks, 0.0, 0.2)
        + 0.12 * np.clip(en_coop, 0.0, 0.2)
        - 0.28 * np.clip(en_confront, 0.0, 0.2)
    )

    v_pre_neg = v_base + v_asym + v_frame

    # D. Inversion par la négation : si un mot positif est précédé de "not/pas/non",
    # on retourne sa valence de l'autre côté de 0.5 (ex: 0.80 devient 0.20)
    neg_strength = np.clip(0.85 * neg_pos + 0.35 * neg_hit, 0.0, 0.78)
    has_pos_neg = (neg_pos > 0.02) | ((neg_hit > 0.05) & (neg_v_mean > 0.52))
    v_mirrored = 1.0 - (0.80 * neg_v_mean + 0.20 * v_pre_neg)
    v_flipped_pos = np.where(
        has_pos_neg,
        (1.0 - neg_strength) * v_pre_neg + neg_strength * v_mirrored,
        v_pre_neg,
    )
    # Si un mot négatif est nié (ex: "pas mauvais"), on adoucit légèrement vers 0.5
    v_neg_resolved = v_flipped_pos + 0.25 * neg_neg * np.maximum(0.5 - v_pre_neg, 0.0)
    # Pénalité résiduelle pour les négations restantes dans le texte
    avg_neg_dens = np.clip(0.5 * (nat_neg + en_neg), 0.0, 0.25)
    v_raw = v_neg_resolved - 0.12 * avg_neg_dens * np.maximum(v_neg_resolved - 0.5, 0.0)

    # --- 3. CALCUL DE L'AROUSAL (CALME VS EXCITÉ / INTENSE) ---
    a_mean = df["nrc_A_mean"].to_numpy(dtype=np.float32)
    a_med = df["nrc_A_median"].to_numpy(dtype=np.float32)
    a_q90 = df["nrc_A_q90"].to_numpy(dtype=np.float32)
    a_abs = df["nrc_A_mean_abs_neutral"].to_numpy(dtype=np.float32)
    hi_a_frac = df["ctx_high_arousal_fraction"].to_numpy(dtype=np.float32)
    emo_mag = df["ctx_lexical_emotional_magnitude_mean"].to_numpy(dtype=np.float32)
    emo_run = df["ctx_emotional_run_max"].to_numpy(dtype=np.float32)
    a_adj_chg = df["ctx_arousal_abs_adjacent_change"].to_numpy(dtype=np.float32)
    int_mag = df["ctx_intensifier_scope_magnitude_mean"].to_numpy(dtype=np.float32)
    bef_exc_a = df["ctx_before_exclamation_arousal_mean"].to_numpy(dtype=np.float32)

    exc_dens = np.log1p(np.maximum(df["exclamation_density"].to_numpy(dtype=np.float32), 0.0))
    q_dens = np.log1p(np.maximum(df["question_density"].to_numpy(dtype=np.float32), 0.0))
    rep_punc = np.log1p(np.maximum(df["repeated_punctuation_density"].to_numpy(dtype=np.float32), 0.0))
    upper_frac = df["uppercase_word_fraction"].to_numpy(dtype=np.float32)
    punc_ent = df["native_punctuation_entropy"].to_numpy(dtype=np.float32)

    applause = df["native_applause_cue"].to_numpy(dtype=np.float32)
    interrupt = df["native_interruption_cue"].to_numpy(dtype=np.float32)
    laughter = df["native_laughter_cue"].to_numpy(dtype=np.float32)
    exc_pres = df["exclamation_present"].to_numpy(dtype=np.float32)
    q_pres = df["question_present"].to_numpy(dtype=np.float32)

    # A. Intensité lexicale : met l'accent sur les pics d'émotion (q90, intensifieurs, mots avant '!')
    a_lex = (
        0.52 * a_mean
        + 0.18 * a_med
        + 0.30 * (a_q90 - 0.111)
        + 0.18 * (hi_a_frac - 0.095)
        + 0.22 * (emo_mag - 0.157)
        + 0.14 * (a_abs - 0.091)
        + 0.09 * (v_d - 0.549)
        + 0.008 * np.clip(emo_run - 2.27, -1.5, 8.0)
        + 0.08 * (a_adj_chg - 0.118)
        + 0.14 * (int_mag - 0.021)
        + 0.18 * (bef_exc_a - 0.496)
    )

    # B. Énergie prosodique et ambiance de salle : '!', '?', majuscules, applaudissements, interruptions
    a_prosody = (
        0.045 * np.clip(exc_dens, 0.0, 2.5)
        + 0.025 * exc_pres
        + 0.022 * np.clip(q_dens, 0.0, 2.0)
        + 0.010 * q_pres
        + 0.035 * np.clip(rep_punc, 0.0, 2.0)
        + 0.085 * np.clip(upper_frac, 0.0, 0.5)
        + 0.015 * np.clip(punc_ent - 0.85, -0.5, 1.5)
        + 0.035 * np.clip(applause + interrupt + 0.5 * laughter, 0.0, 1.5)
        + 0.22 * np.clip(en_confront, 0.0, 0.2)
        - 0.018
    )

    a_raw = a_lex + a_prosody

    # --- 4. NEUTRALISATION DES PHRASES PROCÉDURALES ---
    # Si une phrase est administrative (proc proche de 1), on la ramène vers un score neutre
    proc = detect_procedural_score(df)
    v_ctx = (1.0 - 0.72 * proc) * v_raw + (0.72 * proc) * 0.515
    a_ctx = (1.0 - 0.65 * proc) * a_raw + (0.65 * proc) * 0.395

    # --- 5. AMPLIFICATION DES COURTES EXCLAMATIONS (CORRIGÉ AVEC DES MULTIPLICATIONS) ---
    # Une exclamation courte et non procédurale (ex: "Bravo !") est poussée un peu plus loin de 0.5
    # pour préserver la variance (essentiel pour la métrique CCC)
    short_boost = (
        (1.0 - proc)
        * np.clip(10.0 / np.maximum(n_words, 2.0), 0.0, 1.0)
        * np.clip(exc_dens, 0.0, 1.5)
        * 0.025
    )
    v_ctx = v_ctx + np.sign(v_ctx - 0.5) * short_boost

    return (
        np.clip(v_ctx, 0.03, 0.97).astype(np.float32),
        np.clip(a_ctx, 0.03, 0.97).astype(np.float32),
        lex_rel,
    )