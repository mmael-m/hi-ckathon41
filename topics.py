"""Extraction du dictionnaire thématique parlementaire trilingue et calcul des variables thématiques."""

from __future__ import annotations

import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

# Découpage en tokens alphanumériques (\w+) utilisé à la fois pour indexer le lexique et scanner les textes
_TOKEN_RE = re.compile(r"\w+")
_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _cell_col_letter(ref: str) -> str:
    """Extrait la lettre de colonne Excel depuis la référence de cellule (ex: 'B4' -> 'B')."""
    return "".join(ch for ch in ref if ch.isalpha()).upper()


def _extract_cell_text(cell: ET.Element, strings: List[str], ns: Dict[str, str]) -> str:
    """Lit la valeur texte d'une cellule XML (chaîne partagée, inlineStr ou valeur brute)."""
    t = cell.attrib.get("t")
    if t == "inlineStr":
        return "".join(x.text or "" for x in cell.findall(".//s:t", ns))
    v = cell.find("s:v", ns)
    if v is None or v.text is None:
        return ""
    if t == "s":
        idx = int(v.text)
        return strings[idx] if 0 <= idx < len(strings) else ""
    return v.text


def load_topic_dictionary(xlsx_path: str) -> Dict[str, Dict[str, List[str]]]:
    """Parse le dictionnaire thématique parlementaire (.xlsx) sans dépendre d'openpyxl.

    Un fichier .xlsx est une archive ZIP contenant des XML :
      - xl/sharedStrings.xml : table globale des chaînes de texte indexées par entier ;
      - xl/_rels/workbook.xml.rels : correspondance rId -> chemin XML réel de chaque feuille ;
      - xl/workbook.xml : liste ordonnée des onglets et de leur r:id ;
      - xl/worksheets/sheet*.xml : lignes et cellules identifiées par leur attribut r (ex: B4, C4, D4).
    """
    ns = {"s": _MAIN_NS}
    with zipfile.ZipFile(xlsx_path) as zf:
        # 1. Chargement de la table des chaînes partagées (sharedStrings)
        strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            strings = [
                "".join(t.text or "" for t in si.findall(".//s:t", ns))
                for si in ss_root.findall("s:si", ns)
            ]

        # 2. Résolution des rId vers le fichier XML exact de chaque feuille
        rel_targets: Dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in zf.namelist():
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root.findall(f"{{{_PKG_REL_NS}}}Relationship"):
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    norm = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
                    rel_targets[rid] = norm

        # 3. Lecture de l'ordre officiel des feuilles dans workbook.xml
        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        sheets: List[Tuple[str, str]] = []
        for i, sh in enumerate(wb_root.findall(".//s:sheet", ns), 1):
            name = sh.attrib.get("name", f"sheet_{i}")
            rid = sh.attrib.get(f"{{{_REL_NS}}}id", "")
            path = rel_targets.get(rid, f"xl/worksheets/sheet{i}.xml")
            sheets.append((name, path))

        # 4. Extraction des termes FR (col. B), EN (col. C) et IT (col. D) après les 2 lignes d'en-tête
        topics: Dict[str, Dict[str, List[str]]] = {}
        for name, sheet_path in sheets:
            root = ET.fromstring(zf.read(sheet_path))
            fr_terms: List[str] = []
            en_terms: List[str] = []
            it_terms: List[str] = []
            for row in root.findall(".//s:row", ns)[2:]:
                row_cols: Dict[str, str] = {}
                for pos, cell in enumerate(row.findall("s:c", ns)):
                    # Utilisation de l'attribut r pour éviter tout décalage si des cellules vides sont omises du XML
                    col = _cell_col_letter(cell.attrib.get("r", ""))
                    if not col:
                        col = chr(ord("A") + pos)
                    row_cols[col] = _extract_cell_text(cell, strings, ns)
                fr_val = row_cols.get("B", "").strip().lower()
                en_val = row_cols.get("C", "").strip().lower()
                it_val = row_cols.get("D", "").strip().lower()
                if fr_val:
                    fr_terms.append(fr_val)
                if en_val:
                    en_terms.append(en_val)
                if it_val:
                    it_terms.append(it_val)
            topics[name] = {"fr": fr_terms, "en": en_terms, "it": it_terms}
    return topics


def compile_topic_patterns(topics: Dict[str, Dict[str, List[str]]]) -> Dict[str, Any]:
    """Construit, par langue, des tables de recherche rapides (unigrammes + expressions multi-mots).

    Pour éviter 10 × 3 appels regex par texte, chaque terme est tokenisé une fois :
      - uni_map[mot] -> tuple des indices de thèmes correspondants ;
      - phrase_by_first[premier_mot] -> liste des expressions multi-tokens triées de la plus longue à la plus courte.
    """
    topic_names = list(topics.keys())
    lang_matchers: Dict[str, Tuple[Dict[str, Tuple[int, ...]], Dict[str, List[Tuple[Tuple[str, ...], int, Tuple[int, ...]]]]]] = {}

    for lang_key in ("fr", "en", "it"):
        uni_acc: Dict[str, List[int]] = defaultdict(list)
        phrase_acc: Dict[Tuple[str, ...], List[int]] = defaultdict(list)

        for t_idx, tname in enumerate(topic_names):
            terms = topics[tname].get(lang_key, [])
            for term in set(terms):
                # On ignore les termes trop courts (< 2 caractères) qui génèrent du bruit
                if len(term) < 2:
                    continue
                toks = tuple(_TOKEN_RE.findall(term.lower()))
                if not toks:
                    continue
                if len(toks) == 1:
                    if len(toks[0]) >= 2:
                        uni_acc[toks[0]].append(t_idx)
                else:
                    phrase_acc[toks].append(t_idx)

        uni_map = {tok: tuple(sorted(set(idxs))) for tok, idxs in uni_acc.items()}
        phrase_by_first: Dict[str, List[Tuple[Tuple[str, ...], int, Tuple[int, ...]]]] = defaultdict(list)
        for p_toks, idxs in phrase_acc.items():
            phrase_by_first[p_toks[0]].append((p_toks, len(p_toks), tuple(sorted(set(idxs)))))
        # Tri décroissant sur la longueur pour privilégier l'expression la plus spécifique (glouton)
        for first_tok in phrase_by_first:
            phrase_by_first[first_tok].sort(key=lambda item: item[1], reverse=True)

        lang_matchers[lang_key] = (uni_map, dict(phrase_by_first))

    return {"topic_names": topic_names, "lang_matchers": lang_matchers}


def compute_topic_features(
    texts: pd.Series,
    sources: pd.Series | None,
    compiled_patterns: Dict[str, Any],
    log_n_words: np.ndarray,
) -> np.ndarray:
    """Calcule la matrice (N, K) des densités thématiques normalisées par la longueur du discours."""
    n = len(texts)
    topic_names: List[str] = compiled_patterns["topic_names"]
    lang_matchers = compiled_patterns["lang_matchers"]
    n_topics = len(topic_names)
    counts = np.zeros((n, n_topics), dtype=np.float32)

    # Routage linguistique selon le parlement source (FR, EN, ou IT par défaut / x_Italia)
    if sources is None:
        lang_groups = np.full(n, "it", dtype=object)
    else:
        src_arr = sources.to_numpy()
        lang_groups = np.where(
            np.isin(src_arr, ["assemblee", "senat"]),
            "fr",
            np.where(np.isin(src_arr, ["uk_commons", "us_congress"]), "en", "it"),
        )

    text_list = texts.fillna("").astype(str).tolist()
    denom = np.maximum(np.expm1(log_n_words.astype(np.float32)), 1.0)
    findall = _TOKEN_RE.findall

    # Une seule tokenisation par discours puis parcours glouton (expressions d'abord, unigrammes ensuite)
    for i, (txt, lg) in enumerate(zip(text_list, lang_groups)):
        uni_map, phrase_by_first = lang_matchers[lg]
        if not uni_map and not phrase_by_first:
            continue
        toks = tuple(findall(txt.lower()))
        nt = len(toks)
        if nt == 0:
            continue
        row = counts[i]
        idx = 0
        while idx < nt:
            tok = toks[idx]
            matched_len = 0
            cands = phrase_by_first.get(tok)
            if cands is not None:
                for p_toks, plen, t_idxs in cands:
                    if idx + plen <= nt and toks[idx : idx + plen] == p_toks:
                        for tj in t_idxs:
                            row[tj] += 1.0
                        matched_len = plen
                        break
            if matched_len:
                idx += matched_len
                continue
            u_idxs = uni_map.get(tok)
            if u_idxs is not None:
                for tj in u_idxs:
                    row[tj] += 1.0
            idx += 1

    # Normalisation logarithmique : log(1 + occurrences) / log(1 + nb_mots)
    return (np.log1p(counts) / np.log1p(denom)[:, None]).astype(np.float32)
