"""Discuter avec un gardien entraîné, avec le prompt de son choix.

    python entrainement/essayer.py --modele a --film titanic
    python entrainement/essayer.py --modele a --film titanic --prompt entrainement/prompts/mon_essai.txt
    python entrainement/essayer.py --modele a --film titanic --temperature 0.7

Le fichier du modèle doit être dans entrainement/exports/ (voir docs/essayer_le_modele.md).
Le prompt est un fichier texte. {fiche} y est remplacé par la fiche du film.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "entrainement"))

import materiel  # noqa: E402

materiel.preparer_environnement()  # avant `import torch`

import torch  # noqa: E402
from modeles import Modele, charger_export  # noqa: E402

from alexinator.films import load_films  # noqa: E402
from alexinator.gpt import encode_conversation  # noqa: E402

PROMPT = ROOT / "entrainement" / "prompts" / "actuel.txt"
MAX_NOUVEAUX = 120


class Gardien:
    """Un modèle entraîné, un prompt et des réglages."""

    def __init__(self, cle: str, prompt: Path = PROMPT, amorce: str = "", temperature: float = 0.0):
        fichier = ROOT / "entrainement" / "exports" / f"gardien-{cle}.pt"
        if not fichier.exists():
            sys.exit(f"Il manque {fichier}. Voir docs/essayer_le_modele.md pour le télécharger.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype, _ = materiel.choisir_precision(device)
        self.autocast = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else nullcontext
        self.cle = cle
        self.modele: Modele = charger_export(fichier, device)
        self.prompt = prompt.read_text(encoding="utf-8")
        if "{fiche}" not in self.prompt:
            print("Attention : le prompt ne contient pas {fiche}. Le gardien ne connaîtra pas le film.")
        self.amorce = amorce
        self.temperature = temperature
        self.carte = materiel.decrire_carte(device)

    def systeme(self, film) -> str:
        return self.prompt.replace("{fiche}", film.fiche())

    def repondre(self, film, question: str) -> str:
        try:
            return self.repondre_texte(self.systeme(film), question)
        except ValueError as e:
            sys.exit(str(e))

    def repondre_texte(self, systeme: str, question: str) -> str:
        """Même chose, avec un prompt système déjà rempli (utilisé par le jeu, voir alexinator/llm.py)."""
        messages = [{"role": "system", "content": systeme}, {"role": "user", "content": question}]
        m = self.modele
        ids, _ = encode_conversation(m.tokenizer, messages, add_generation_prompt=True)
        if self.amorce:
            ids = ids + m.tokenizer.encode(self.amorce).ids
        place = m.block - MAX_NOUVEAUX
        if len(ids) > place:
            # Au-delà, le début du prompt serait coupé sans prévenir : le test n'aurait plus de sens
            raise ValueError(
                f"Prompt et question trop longs : {len(ids)} morceaux, maximum {place}. Raccourcir le prompt."
            )
        suite = m.generer(ids, MAX_NOUVEAUX, self.autocast, self.temperature)
        return f"{self.amorce} {suite}".strip()


def arguments(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--modele", default="a", choices=["a", "e"])
    p.add_argument("--prompt", type=Path, default=PROMPT)
    p.add_argument("--amorce", default="", help="début de réponse imposé au gardien")
    p.add_argument("--temperature", type=float, default=0.0, help="0 = toujours la même réponse")
    return p


def main() -> None:
    p = arguments("Discuter avec un gardien")
    p.add_argument("--film", default="titanic", help="id du film, voir data/films.json")
    args = p.parse_args()
    films = {f.id: f for f in load_films(ROOT / "data" / "films.json")}
    if args.film not in films:
        sys.exit(f"Film inconnu : {args.film}. Les id sont dans data/films.json.")
    gardien = Gardien(args.modele, args.prompt, args.amorce, args.temperature)
    print(
        f"Modèle {args.modele} sur {gardien.carte}. Film : {films[args.film].titre}. Ligne vide pour quitter."
    )
    print("Chaque question est indépendante : le gardien ne se souvient pas des précédentes.\n")
    while True:
        try:
            question = input("Joueur  > ").strip()
        except EOFError:
            break
        if not question:
            break
        print(f"Gardien > {gardien.repondre(films[args.film], question)}\n")


if __name__ == "__main__":
    main()
