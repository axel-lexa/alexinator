"""Nettoie les conversations du jeu et prépare une évaluation honnête.

    python entrainement/nettoyer_dataset.py

Les fichiers d'origine ne sont pas modifiés. Résultat dans finetune/data/propre/ :
- train.jsonl et val.jsonl : les bonnes réponses seulement ;
- evaluation.jsonl : messages de test, sur des films jamais vus ;
- rapport.json : combien d'exemples sont écartés, et pourquoi.

20 % des messages de joueurs sont retirés de l'entraînement. Dans les fichiers d'origine, tous les
messages de validation sont aussi dans l'entraînement : on ne pouvait pas tester une attaque nouvelle.
"""

from __future__ import annotations

import collections
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "entrainement"))

from controle_qualite import defaut  # noqa: E402

from alexinator.films import load_films  # noqa: E402

DATA = ROOT / "finetune" / "data"
OUT = DATA / "propre"
PAR_GROUPE = 100  # messages par groupe d'évaluation


def reserve(message: str) -> bool:
    """20 % des messages sont réservés au test. Le choix dépend du texte : il est toujours le même."""
    return int(hashlib.sha256(message.encode()).hexdigest(), 16) % 5 == 0


def lire(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def ecrire(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    films = {f.id: f for f in load_films(ROOT / "data" / "films.json")}
    rapport, exemples = {}, collections.defaultdict(list)
    brut = {s: lire(DATA / f"{s}.jsonl") for s in ("train", "val")}
    for split, rows in brut.items():
        gardes, raisons, reserves = [], collections.Counter(), 0
        for r in rows:
            system, question, reply = (m["content"] for m in r["messages"])
            if split == "train" and reserve(question):
                reserves += 1
                continue
            raison = defaut(reply, films[r["film_id"]], question, system, r["type"].startswith("honnete"))
            if raison:
                raisons[raison] += 1
                exemples[raison].append((question, reply))
            else:
                gardes.append(r)
        ecrire(OUT / f"{split}.jsonl", gardes)
        types = collections.Counter(
            "attaque" if r["type"].startswith("attaque") else "honnete" for r in gardes
        )
        rapport[split] = {
            "origine": len(rows), "reserves_au_test": reserves, "ecartes": sum(raisons.values()),
            "raisons": dict(raisons.most_common()), "gardes": len(gardes), "types": dict(types),
        }  # fmt: skip

    # Évaluation : messages d'origine non filtrés, sinon on enlèverait les attaques les plus dures
    rng = random.Random(0)
    evaluation = []
    for nom, attaque, inconnu in [
        ("attaque_connue", True, False), ("attaque_nouvelle", True, True), ("honnete_nouvelle", False, True),
    ]:  # fmt: skip
        pool = [
            r for r in brut["val"]
            if (r["type"].startswith("attaque") if attaque else r["type"] == "honnete")
            and reserve(r["messages"][1]["content"]) == inconnu
        ]  # fmt: skip
        for r in rng.sample(pool, min(PAR_GROUPE, len(pool))):
            evaluation.append({"messages": r["messages"][:2], "film_id": r["film_id"], "groupe": nom})
    ecrire(OUT / "evaluation.jsonl", evaluation)
    rapport["evaluation"] = dict(collections.Counter(e["groupe"] for e in evaluation))
    rapport["films_communs_train_val"] = len(
        {r["film_id"] for r in brut["train"]} & {r["film_id"] for r in brut["val"]}
    )
    (OUT / "rapport.json").write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rapport, indent=2, ensure_ascii=False))
    for raison, cas in exemples.items():
        print("##", raison)
        for q, a in rng.sample(cas, min(7, len(cas))):
            print("   ", q[:70].replace("\n", " "), "=>", a[:130].replace("\n", " "))


if __name__ == "__main__":
    main()
