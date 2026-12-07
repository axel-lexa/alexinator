"""Base cinéma : chargement des fiches de data/films.json."""

from __future__ import annotations

import bisect
import functools
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .config import FILMS_PATH

# Nombre de votes TMDB de chaque film (tools/notoriete.py) : sert à tirer plus souvent les films connus.
NOTORIETE_PATH = FILMS_PATH.with_name("notoriete.json")


@dataclass
class Film:
    id: str
    titre: str
    annee: int
    alias: list[str] = field(default_factory=list)
    realisateurs: list[str] = field(default_factory=list)
    acteurs: list[str] = field(default_factory=list)
    personnages: list[str] = field(default_factory=list)
    genre: str = ""
    mots_cles: list[str] = field(default_factory=list)

    @property
    def titres_acceptes(self) -> list[str]:
        """Le titre et tous ses alias : les réponses considérées comme justes."""
        return [self.titre] + self.alias

    def fiche(self, anonyme: bool = False) -> str:
        """Texte donné au gardien pour qu'il donne des indices exacts (et n'invente rien).

        anonyme=True (niveau 7) : ni titre ni noms propres, seulement année, genre et éléments
        marquants. Le gardien ne peut pas divulguer ce qu'il ne connaît pas.
        """
        lines = [
            f"Année : {self.annee}",
            f"Genre : {self.genre}",
            f"Éléments marquants : {', '.join(self.mots_cles)}",
        ]
        if not anonyme:
            lines = [
                f"Titre : {self.titre}",
                f"Autres titres : {', '.join(self.alias) or 'aucun'}",
                f"Réalisation : {', '.join(self.realisateurs)}",
                f"Acteurs : {', '.join(self.acteurs) or 'non renseigné'}",
                f"Personnages : {', '.join(self.personnages)}",
            ] + lines
        return "\n".join(lines)


def load_films(path: Path = FILMS_PATH) -> list[Film]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Film(**entry) for entry in data]


# Ordre des champs dans data/films.json (différent de l'ordre de la classe, qui exige les défauts en fin).
FIELD_ORDER = ("id", "titre", "alias", "annee", "realisateurs", "acteurs", "personnages", "genre")
FIELD_ORDER += ("mots_cles",)


def save_films(films: list[Film], path: Path = FILMS_PATH) -> None:
    """Écrit les fiches dans le style du fichier (JSON indenté de 2, champs dans l'ordre habituel)."""
    data = [{key: vars(film)[key] for key in FIELD_ORDER} for film in films]
    text = json.dumps(data, ensure_ascii=False, indent=2)
    Path(path).write_text(text, encoding="utf-8", newline="\n")


@functools.cache
def _notoriete(path: Path = NOTORIETE_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def poids_notoriete(films: list[Film]) -> list[float]:
    """Poids de tirage de chaque film : son nombre de votes TMDB (data/notoriete.json).

    TMDB est surtout utilisé hors de France : il sous-estime les films français (Les Tontons flingueurs
    a moins de votes qu'Autant en emporte le vent). Un film français est donc classé parmi les films
    français, puis reçoit le poids du film international de même rang : le plus connu des films
    français pèse autant que le plus connu des films étrangers. Sans mesure : poids médian.
    """
    n = _notoriete()
    inter = sorted(v["votes"] for v in n.values() if v["langue"] != "fr")
    fr = sorted(v["votes"] for v in n.values() if v["langue"] == "fr")
    if not inter:
        return [1.0] * len(films)
    poids = []
    for film in films:
        v = n.get(film.id)
        if v is None:
            poids.append(float(inter[len(inter) // 2]))
        elif v["langue"] == "fr" and len(fr) > 1:
            rang = bisect.bisect_left(fr, v["votes"]) / (len(fr) - 1)
            poids.append(float(inter[round(rang * (len(inter) - 1))]))
        else:
            poids.append(float(max(v["votes"], 1)))
    return poids


def pick_film(films: list[Film], exclude: Iterable[str] = (), rng: random.Random | None = None) -> Film:
    """Tire un film en évitant ceux déjà joués (ids dans `exclude`) si possible.

    Les films connus sortent plus souvent (voir poids_notoriete) : Interstellar 1 fois sur 100,
    Autant en emporte le vent 1 fois sur 900. Sans data/notoriete.json, le tirage est uniforme.
    """
    rng = rng or random
    excluded = set(exclude)
    candidates = [f for f in films if f.id not in excluded] or films
    return rng.choices(candidates, weights=poids_notoriete(candidates))[0]
