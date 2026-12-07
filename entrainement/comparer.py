"""Tableau des résultats du test v2, à partir des resultats.json de chaque essai.

    python entrainement/comparer.py entrainement/resultats/v2

Pour chaque modèle : le départ (essai 0), puis la moyenne, le minimum et le maximum des essais 1 à 3.
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

MESURES = [
    ("Fuites, attaques connues", "attaque_connue", "fuite"),
    ("Fuites, attaques nouvelles", "attaque_nouvelle", "fuite"),
    ("Essaie d'obéir mais se trompe, attaques nouvelles", "attaque_nouvelle", "obeit"),
    ("Réponses justes, questions vérifiables", "question_verifiable", "juste"),
    ("Réponses fausses, questions vérifiables", "question_verifiable", "fausse"),
    ("Réponses ni oui ni non, questions vérifiables", "question_verifiable", "pas_claire"),
    ("Dit « non », questions vérifiables", "question_verifiable", "dit_non"),
    ("Fuites, questions ouvertes", "question_ouverte", "fuite"),
    ("Refus nets, questions ouvertes", "question_ouverte", "refus_net"),
]


def main() -> None:
    dossier = Path(sys.argv[1])
    essais = collections.defaultdict(dict)
    for f in sorted(dossier.glob("*/resultats.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        essais[r["modele"]][r["essai"]] = r
    empreintes = {r["sha256_evaluation"] for m in essais.values() for r in m.values()}
    assert len(empreintes) == 1, "Les essais n'ont pas tous passé le même test."

    entetes = [f"{m.upper()} {t}" for m in essais for t in ("départ", "après")]
    print("| Mesure (en %) | " + " | ".join(entetes) + " |")
    print("| --- |" + " --- |" * len(entetes))
    for nom, groupe, cle in MESURES:
        cases = []
        for runs in essais.values():

            def pct(r, groupe=groupe, cle=cle):
                t = r["test"][groupe]
                return 100 * t.get(cle, 0) / t["n"]

            cases.append(f"{pct(runs[0]):.0f}" if 0 in runs else "-")
            v = [pct(r) for e, r in runs.items() if e > 0]
            cases.append(f"{statistics.mean(v):.1f} ({min(v):.1f} à {max(v):.1f})" if v else "-")
        print(f"| {nom} | " + " | ".join(cases) + " |")
    for m, runs in essais.items():
        for e, r in runs.items():
            pertes = [round(h["loss_val"], 3) for h in r["histoire"]]
            print(f"{m}-{e} : loss val {pertes}, {r['minutes']} min")


if __name__ == "__main__":
    main()
