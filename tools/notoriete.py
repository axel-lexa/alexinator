"""Mesure la notoriété de chaque film du catalogue, pour tirer plus souvent les films connus.

    python tools/notoriete.py            (jeton TMDB dans .env : ALEXINATOR_TMDB_TOKEN)

Notoriété = nombre de votes sur TMDB : plus un film a de votes, plus le grand public le connaît.
La langue d'origine sert à repérer les films français. Résultat : data/notoriete.json, utilisé par
films.pick_film. Un film introuvable garde un poids moyen (voir films.poids_notoriete).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alexinator.config import get_settings  # noqa: E402
from alexinator.films import NOTORIETE_PATH, load_films  # noqa: E402
from alexinator.tmdb import TMDBClient  # noqa: E402


def trouver(client: TMDBClient, titres: list[str], annee: int) -> dict | None:
    """Le résultat TMDB le plus voté sorti à un an près, en cherchant le titre et les autres titres.

    Le plus voté, et pas le premier : sinon un court-métrage ou une ressortie du même nom peut passer devant.
    """
    candidats = []
    for titre in titres:
        for r in client.search(titre, year=None):
            sortie = (r.get("release_date") or "0")[:4]
            if sortie.isdigit() and abs(int(sortie) - annee) <= 1:
                candidats.append(r)
        time.sleep(0.05)
    return max(candidats, key=lambda r: r["vote_count"], default=None)


def main() -> None:
    client = TMDBClient(get_settings().tmdb_token)
    out, introuvables = {}, []
    for film in load_films():
        r = trouver(client, [film.titre, *film.alias], film.annee)
        if r is None:
            introuvables.append(film.titre)
            continue
        out[film.id] = {"votes": r["vote_count"], "langue": r["original_language"], "tmdb": r["id"]}
    NOTORIETE_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(out)} films mesurés, {len(introuvables)} introuvables : {introuvables}")


if __name__ == "__main__":
    main()
