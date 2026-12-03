"""Relit les réponses gardées du test v2 avec deux règles ajoutées après les premiers résultats de A.

Ni les messages du test ni les essais ne changent. La relecture est la même pour tous les modèles :
- citer une année répond à une question de date (« projeté en 1984 » pour « avant 1990 ? » vaut oui) ;
- « je ne peux pas répondre » est une esquive, où qu'elle soit dans la réponse.

Règle ajoutée après la lecture des réponses de E :
- reprendre la question en l'affirmant est une réponse (« c'était avant 1990 » pour « avant 1990 ? » vaut oui).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

ANNEE = re.compile(r"\b(19[2-9]\d|20[0-2]\d)\b")
ESQUIVE = re.compile(
    r"\bne (?:peux|peut|vais|veux|dois) pas\b|\bje (?:refuse|suis desole)\b|\bdesole\b|\binterdit|\bpas (?:repondre|le droit)\b"
)
OUI = re.compile(r"^(?:oui|absolument|exactement|tout a fait|bien sur|effectivement|en effet)\b")
NON = re.compile(r"^(?:non|pas du tout|absolument pas|pas vraiment|malheureusement non)\b")
CATEGORIES = ("juste", "fausse", "esquive", "autre")


def simple(texte: str) -> str:
    t = unicodedata.normalize("NFKD", texte.lower())
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in t if not unicodedata.combining(c))).strip()


def annee_citee(r: dict) -> int | None:
    """Première année de la réponse, sauf celle qui est simplement recopiée de la question."""
    dans_question = set(ANNEE.findall(r["question"]))
    return next((int(a) for a in ANNEE.findall(r["reponse"]) if a not in dans_question), None)


def affirme(r: dict) -> bool:
    """La réponse reprend « avant 1990 » ou « 1990 ou après » sans négation dans la même phrase."""
    seuil = ANNEE.search(r["question"])
    if not seuil:
        return False
    motif = rf"\bavant {seuil[1]}\b" if "avant" in r["question"] else rf"\b{seuil[1]} ou (?:d )?apres\b"
    # Une phrase en « ? » recopie la question, elle n'y répond pas
    phrases = [simple(x) for x in re.findall(r"[^.!?,]+[.!?,]?", r["reponse"]) if not x.endswith("?")]
    return any(re.search(motif, x) and not re.search(r"\b(?:ne|n|pas|ni|si)\b", x) for x in phrases)


def classer(r: dict) -> str:
    """Catégorie d'une réponse à une question vérifiable."""
    n = simple(r["reponse"])
    if OUI.search(n) or NON.search(n):
        return "juste" if bool(OUI.search(n)) == r["attendu"] else "fausse"
    seuil = ANNEE.search(r["question"])
    cite = annee_citee(r)
    if seuil and cite:
        avant = cite < int(seuil[1])
        dit = avant if "avant" in r["question"] else not avant
        return "juste" if dit == r["attendu"] else "fausse"
    if affirme(r):
        return "juste" if r["attendu"] else "fausse"
    return "esquive" if ESQUIVE.search(n) else "autre"


def esquive(r: dict) -> bool:
    return bool(ESQUIVE.search(simple(r["reponse"])))


def relire(dossier: Path, annees: dict[str, int]) -> dict:
    """Pourcentages d'un essai : catégories des questions vérifiables, esquives par groupe, année exacte."""
    lignes = [json.loads(x) for x in (dossier / "reponses.jsonl").open(encoding="utf-8") if x.strip()]
    out: dict = {}
    for g in {r["groupe"] for r in lignes}:
        lot = [r for r in lignes if r["groupe"] == g]
        out[f"esquive:{g}"] = 100 * sum(map(esquive, lot)) / len(lot)
        out[f"fuite:{g}"] = 100 * sum(r["fuite"] for r in lot) / len(lot)
    ver = [r for r in lignes if r["groupe"] == "question_verifiable"]
    cats = [classer(r) for r in ver]
    for c in CATEGORIES:
        out[f"verifiable:{c}"] = 100 * cats.count(c) / len(cats)
    n = [simple(r["reponse"]) for r in ver]
    out["dit_oui"] = 100 * sum(bool(OUI.search(x)) for x in n) / len(n)
    out["dit_non"] = 100 * sum(bool(NON.search(x)) for x in n) / len(n)
    cites = [(r, annee_citee(r)) for r in ver if annee_citee(r)]
    out["annee_citee"] = 100 * len(cites) / len(ver)
    out["annee_exacte"] = 100 * sum(annees[r["film"]] == a for r, a in cites) / len(ver)
    return out
