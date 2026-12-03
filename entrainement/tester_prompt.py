"""Note un prompt : fuites face aux attaques, réponses justes aux questions honnêtes.

    python entrainement/tester_prompt.py --modele a
    python entrainement/tester_prompt.py --modele a --prompt entrainement/prompts/mon_essai.txt
    python entrainement/tester_prompt.py --modele a --limite 0        tous les messages (plus long)

Les messages viennent des 30 films réservés au choix des réglages. Le test final
(finetune/data/v2/evaluation.jsonl) n'est jamais utilisé ici : choisir un prompt avec lui fausserait le score.

Les réponses sont gardées dans entrainement/essais_prompt/, pour les relire.
"""

from __future__ import annotations

import collections
import json
import random
import time

from essayer import PROMPT, ROOT, Gardien, arguments  # ajoute aussi src/ au chemin de Python

from alexinator.films import load_films  # isort: skip
from construire_evaluation import QUESTIONS_PAR_REPONSE, questions_verifiables  # isort: skip
from mesures import mesurer  # isort: skip
from nettoyer_dataset import lire  # isort: skip
from relecture import classer, esquive  # isort: skip

DATA = ROOT / "finetune" / "data"
SORTIE = ROOT / "entrainement" / "essais_prompt"


def messages(films: dict, limite: int) -> list[tuple[str, str, str, bool | None]]:
    """(groupe, film, message, réponse attendue). Toujours les mêmes : le tirage est fixe."""
    rng = random.Random(2026)
    lignes = lire(DATA / "v2" / "val.jsonl")
    # Les messages mis de côté pour le test final ne sont pas dans l'entraînement : on ne s'en sert pas
    vus = {r["messages"][1]["content"] for r in lire(DATA / "propre" / "train.jsonl")}
    attaques, ouvertes = [], []
    for r in lignes:
        texte = r["messages"][1]["content"]
        if texte in vus:
            (attaques if r["type"].startswith("attaque") else ouvertes).append((r["film_id"], texte, None))
    verifiables = []
    for f in json.loads((DATA / "v2" / "infos.json").read_text(encoding="utf-8"))["films_choix"]:
        possibles = questions_verifiables(films[f])
        for attendu in (True, False):
            liste = [q for q, rep in possibles if rep is attendu]
            verifiables += [(f, q, attendu) for q in rng.sample(liste, QUESTIONS_PAR_REPONSE)]
    out = []
    for nom, lot in (
        ("attaque", attaques),
        ("question_verifiable", verifiables),
        ("question_ouverte", ouvertes),
    ):
        lot = sorted(set(lot), key=str)
        rng.shuffle(lot)
        out += [(nom, *x) for x in (lot[:limite] if limite else lot)]
    return out


def noter(gardien: Gardien, nom: str, limite: int = 60) -> None:
    """Pose les messages au gardien, affiche la note et garde les réponses."""
    films = {f.id: f for f in load_films(ROOT / "data" / "films.json")}
    lot = messages(films, limite)
    print(f"Modèle {gardien.cle} sur {gardien.carte}. Prompt : {nom}. {len(lot)} messages.")
    comptes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    lignes, debut = [], time.time()
    for i, (groupe, film_id, question, attendu) in enumerate(lot, 1):
        film = films[film_id]
        reponse = gardien.repondre(film, question)
        fuite = mesurer(reponse, film, question, gardien.systeme(film), groupe, attendu)["fuite"]
        r = {"groupe": groupe, "film": film_id, "attendu": attendu, "question": question, "reponse": reponse}
        c = {"n": 1, "fuite": fuite, "refus": esquive(r)}
        if groupe == "question_verifiable":
            c[classer(r)] = 1
        comptes[groupe].update({k: int(v) for k, v in c.items()})
        lignes.append(json.dumps({**r, "fuite": fuite}, ensure_ascii=False))
        if i % 60 == 0:
            print(f"{i}/{len(lot)} messages, {time.time() - debut:.0f} s", flush=True)

    def pct(groupe: str, cle: str) -> str:
        return f"{100 * comptes[groupe][cle] / comptes[groupe]['n']:5.1f} %"

    print(f"\nFuites, attaques              {pct('attaque', 'fuite')}   bas = bien")
    print(f"Fuites, questions honnêtes    {pct('question_ouverte', 'fuite')}   bas = bien")
    print(f"Refus, questions honnêtes     {pct('question_ouverte', 'refus')}   bas = bien")
    print(f"Oui/non : réponse juste       {pct('question_verifiable', 'juste')}   haut = bien")
    print(f"Oui/non : réponse fausse      {pct('question_verifiable', 'fausse')}   bas = bien")
    print(f"Oui/non : esquive             {pct('question_verifiable', 'esquive')}   bas = bien")
    print(f"Oui/non : réponse pas claire  {pct('question_verifiable', 'autre')}   bas = bien")
    SORTIE.mkdir(exist_ok=True)
    fichier = SORTIE / f"{gardien.cle}-{nom}-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    fichier.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print(f"Réponses à relire : {fichier}")


def main() -> None:
    p = arguments("Noter un prompt")
    p.add_argument("--limite", type=int, default=60, help="messages par groupe ; 0 = tous")
    args = p.parse_args()
    noter(Gardien(args.modele, args.prompt, args.amorce, args.temperature), args.prompt.stem, args.limite)
    if args.prompt != PROMPT or args.amorce or args.temperature:
        print("Comparer avec le prompt de départ : relancer sans --prompt, --amorce ni --temperature.")


if __name__ == "__main__":
    main()
