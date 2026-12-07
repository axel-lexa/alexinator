"""Fabrique un fichier unique et léger (poids sur 16 bits) pour essayer un gardien sans refaire l'entraînement.

    python entrainement/exporter.py

À lancer là où sont les essais (entrainement/runs/v2). Pour chaque modèle, on prend l'essai qui a la plus
petite loss de validation : le test final ne sert pas à choisir.

Sortie : entrainement/exports/gardien-<modele>.pt et sha256.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "entrainement"))

import torch  # noqa: E402
from modeles import BASE_A, MODELES_HF  # noqa: E402

RUNS = ROOT / "entrainement" / "runs" / "v2"
SORTIE = ROOT / "entrainement" / "exports"


def loss_gardee(resultats: dict) -> float:
    return min(h["loss_val"] for h in resultats["histoire"] if h["epoque"] > 0)


def meilleur_essai(cle: str) -> tuple[Path, dict] | None:
    essais = []
    for f in RUNS.glob(f"{cle}-*/resultats.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["essai"] > 0:
            essais.append((loss_gardee(r), f.parent, r))
    if not essais:
        return None
    _, dossier, r = min(essais, key=lambda x: x[0])
    return dossier, r


def config(cle: str) -> dict:
    if cle in MODELES_HF:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(MODELES_HF[cle]).to_dict()
    return torch.load(BASE_A, map_location="cpu", weights_only=False)["config"]


def main() -> None:
    SORTIE.mkdir(exist_ok=True)
    empreintes = {}
    for cle in ("a", *MODELES_HF):
        trouve = meilleur_essai(cle)
        if trouve is None:
            print(f"{cle} : aucun essai terminé, ignoré")
            continue
        dossier, r = trouve
        poids = torch.load(dossier / "gardien.pt", map_location="cpu", weights_only=True)["model"]
        # La sortie partage ses poids avec l'embedding : inutile de les écrire deux fois
        for k in ("lm_head.weight", "hf.lm_head.weight"):
            poids.pop(k, None)
        fichier = SORTIE / f"gardien-{cle}.pt"
        torch.save(
            {
                "cle": cle,
                "essai": dossier.name,
                "loss_val": loss_gardee(r),
                "config": config(cle),
                "tokenizer": (dossier / "tokenizer.json").read_text(encoding="utf-8"),
                "poids": {k: t.half() if t.is_floating_point() else t for k, t in poids.items()},
            },
            fichier,
        )
        empreintes[fichier.name] = hashlib.sha256(fichier.read_bytes()).hexdigest()
        print(f"{fichier.name} : essai {dossier.name}, {fichier.stat().st_size / 1e6:.0f} Mo")
    (SORTIE / "sha256.json").write_text(json.dumps(empreintes, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
