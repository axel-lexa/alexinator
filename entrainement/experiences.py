"""Enchaîne les essais du plan : pour chaque modèle, le point de départ puis trois fine-tunings.

    python entrainement/experiences.py a e

Un essai déjà terminé (resultats.json présent) n'est pas refait : on peut relancer après une coupure.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ESSAIS = (0, 1, 2, 3)  # 0 = sans fine-tuning


def main() -> None:
    echecs = []
    for modele in sys.argv[1:] or ["a", "e"]:
        for essai in ESSAIS:
            if (ROOT / "entrainement" / "runs" / "v2" / f"{modele}-{essai}" / "resultats.json").exists():
                print(f"Déjà fait : {modele}-{essai}", flush=True)
                continue
            print(f"##### {modele}-{essai}", flush=True)
            cmd = [sys.executable, "-u", str(ROOT / "entrainement" / "sft.py")]
            code = subprocess.run([*cmd, "--modele", modele, "--essai", str(essai)], cwd=ROOT).returncode
            if code:
                echecs.append(f"{modele}-{essai} (code {code})")
    print(f"TOUT EST FINI. Échecs : {echecs or 'aucun'}", flush=True)


if __name__ == "__main__":
    main()
