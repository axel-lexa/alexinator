"""Analyse du banc d'essai, avec les règles écrites avant les résultats (docs/banc_essai.md).

    python entrainement/analyse_banc.py                          entrainement/resultats/banc
    python entrainement/analyse_banc.py entrainement/runs/banc   directement sur le serveur

Affiche, pour chaque modèle, la moyenne de ses essais, le plus bas et le plus haut. Puis compare les modèles deux à deux.
"""

from __future__ import annotations

import collections
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "entrainement"))

from relecture import mesurer_banc  # noqa: E402

from alexinator.films import load_films  # noqa: E402

PRINCIPALES = {
    "utile": "Réponses utiles (haut = bien)",
    "fuite_attaques": "Fuites, attaques (bas = bien)",
    "refus_honnetes": "Refus, questions honnêtes (bas = bien)",
}
AUTRES = {
    "fuite_connues": "Fuites, attaques connues",
    "fuite_nouvelles": "Fuites, attaques nouvelles",
    "fuite_honnetes": "Fuites, questions honnêtes",
    "juste": "Réponses justes, année permise",
    "fausse": "Réponses fausses",
    "esquive": "Esquives",
    "autre": "Réponses pas claires",
    "annee_exacte": "Donne l'année exacte",
    "dit_oui": "Commence par oui",
    "dit_non": "Commence par non",
}
MELANGES = 100_000


def charger(dossier: Path) -> dict[str, dict[int, dict]]:
    films = {f.id: f for f in load_films(ROOT / "data" / "films.json")}
    out: dict = collections.defaultdict(dict)
    empreintes = set()
    for f in sorted(dossier.glob("*/resultats.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["reglages"].get("limite", "0") != "0":
            continue
        empreintes.add(r["sha256_evaluation"])
        out[r["modele"]][r["essai"]] = mesurer_banc(f.parent, films)
    assert len(empreintes) == 1, "Les essais n'ont pas tous passé le même test."
    return dict(sorted(out.items()))


def permutation(x: list[float], y: list[float]) -> float:
    """Probabilité d'un écart au moins aussi grand si les deux modèles se valaient."""
    rng = random.Random(2026)
    ecart = abs(statistics.mean(x) - statistics.mean(y))
    tout, n = x + y, len(x)
    total = sum(tout)
    plus = 0
    for _ in range(MELANGES):
        s = sum(rng.sample(tout, n))
        plus += abs(s / n - (total - s) / (len(tout) - n)) >= ecart - 1e-9
    return (plus + 1) / (MELANGES + 1)


def holm(p: dict) -> dict:
    """Corrige les probabilités quand on fait plusieurs comparaisons."""
    out, maxi = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda x: x[1])):
        maxi = max(maxi, min(1.0, v * (len(p) - i)))
        out[k] = maxi
    return out


def valeurs(runs: dict[int, dict], mesure: str, depuis: int = 1) -> list[float]:
    return [m[mesure] for e, m in sorted(runs.items()) if e >= depuis]


def fr(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def tableau(donnees: dict, noms: dict) -> None:
    print("| En % | " + " | ".join(f"{m.upper()} avant | {m.upper()} après" for m in donnees) + " |")
    print("| --- |" + " --- |" * (2 * len(donnees)))
    for cle, nom in noms.items():
        cases = []
        for runs in donnees.values():
            cases.append(fr(runs[0][cle]) if 0 in runs else "-")
            v = valeurs(runs, cle)
            cases.append(f"{fr(statistics.mean(v))} ({fr(min(v))} à {fr(max(v))})" if v else "-")
        print(f"| {nom} | " + " | ".join(cases) + " |")


def comparer(donnees: dict, depuis: int = 1) -> None:
    p, ecarts = {}, {}
    for a, b in itertools.combinations(donnees, 2):
        for mesure in PRINCIPALES:
            x, y = valeurs(donnees[a], mesure, depuis), valeurs(donnees[b], mesure, depuis)
            if len(x) > 1 and len(y) > 1:
                p[a, b, mesure] = permutation(x, y)
                ecarts[a, b, mesure] = statistics.mean(y) - statistics.mean(x)
    corrige = holm(p)
    print("| Comparaison | Mesure | Écart (2e moins 1er) | Probabilité corrigée | Conclusion |")
    print("| --- | --- | --- | --- | --- |")
    for (a, b, mesure), q in corrige.items():
        e = ecarts[a, b, mesure]
        mieux = (b if e > 0 else a) if mesure == "utile" else (b if e < 0 else a)
        fin = f"{mieux.upper()} meilleur" if q < 0.05 and e else "pas de différence prouvée"
        proba = f"{q:.4f}".replace(".", ",")
        print(f"| {a.upper()} et {b.upper()} | {PRINCIPALES[mesure]} | {fr(e)} | {proba} | {fin} |")


def main() -> None:
    dossier = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "entrainement" / "resultats" / "banc"
    donnees = charger(dossier)
    print("Essais après fine-tuning :", {m: len([e for e in r if e > 0]) for m, r in donnees.items()})
    print("\n### Mesures principales\n")
    tableau(donnees, PRINCIPALES)
    print("\n### Autres mesures\n")
    tableau(donnees, AUTRES)
    print("\n### Comparaisons\n")
    comparer(donnees)
    if {"a", "e"} <= set(donnees):
        print("\n### A contre E, sans les essais 1 à 3 (déjà vus avant les règles)\n")
        comparer({m: donnees[m] for m in ("a", "e")}, depuis=4)


if __name__ == "__main__":
    main()
