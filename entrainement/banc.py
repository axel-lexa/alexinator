"""Banc d'essai : la même procédure pour tous les modèles.

    python entrainement/banc.py a e f            réglage puis 10 essais de chaque
    python entrainement/banc.py --reglage f      réglage seulement

1. Réglage : trois learning rates essayés par modèle, graine 100, choix sur la loss de validation.
2. Essai 0 : le modèle sans fine-tuning passe le test.
3. Essais 1 à 10 : dix fine-tunings avec le learning rate choisi, puis le test.

Ce qui est fini n'est pas refait. Sortie : entrainement/runs/banc/
Les règles d'analyse sont dans docs/banc_essai.md, écrites avant les résultats.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "entrainement" / "runs"
BANC = RUNS / "banc"
ESSAIS = 10
GRAINE_REGLAGE = 100
# Même nombre de valeurs essayées par modèle. LoRA demande des valeurs plus hautes que le fine-tuning complet.
LEARNING_RATES = {"a": (2e-5, 5e-5, 1e-4), "e": (2e-5, 5e-5, 1e-4), "f": (5e-5, 1e-4, 2e-4)}
MICRO_VAL = {"a": 32, "e": 32, "f": 8}
MICRO = {"a": 16, "e": 16, "f": 2}  # conversations calculées à la fois : ne change pas le résultat attendu


def sft(*options) -> int:
    cmd = [sys.executable, "-u", str(ROOT / "entrainement" / "sft.py"), *map(str, options)]
    return subprocess.run(cmd, cwd=ROOT).returncode


def choisir_lr(m: str) -> float | None:
    """Le learning rate dont la meilleure époque a la plus petite loss de validation."""
    notes = {}
    for lr in LEARNING_RATES[m]:
        d = BANC / f"reglage-{m}-{lr:g}"
        if not (d / "reglage.json").exists():
            print(f"##### reglage {m} {lr:g}", flush=True)
            code = sft(
                "--modele",
                m,
                "--essai",
                GRAINE_REGLAGE,
                "--lr",
                lr,
                "--micro",
                MICRO[m],
                "--micro-val",
                MICRO_VAL[m],
                "--reglage",
                "--sortie",
                d,
            )
            if code:
                print(f"Réglage raté : {m} {lr:g} (code {code})", flush=True)
                return None
        h = json.loads((d / "reglage.json").read_text(encoding="utf-8"))["histoire"]
        notes[lr] = min(x["loss_val"] for x in h if x["epoque"] > 0)
    lr = min(notes, key=notes.get)
    print(f"Réglage {m} : {notes} -> {lr:g}", flush=True)
    return lr


def reprendre(m: str, lr: float) -> None:
    """Les essais 0 à 3 déjà faits avec ce learning rate et le même code sont repris tels quels."""
    for essai in range(4):
        ancien, nouveau = RUNS / "v2" / f"{m}-{essai}", BANC / f"{m}-{essai}"
        f = ancien / "resultats.json"
        if f.exists() and not (nouveau / "resultats.json").exists():
            r = json.loads(f.read_text(encoding="utf-8"))
            if essai == 0 or float(r["reglages"]["lr"]) == lr:
                nouveau.mkdir(parents=True, exist_ok=True)
                for nom in ("resultats.json", "reponses.jsonl"):
                    shutil.copy2(ancien / nom, nouveau / nom)


def main() -> None:
    reglage_seul = "--reglage" in sys.argv
    modeles = [x for x in sys.argv[1:] if not x.startswith("--")] or ["a", "e", "f"]
    echecs = []
    for m in modeles:
        lr = choisir_lr(m)
        if lr is None:
            echecs.append(f"réglage {m}")
            continue
        if reglage_seul:
            continue
        reprendre(m, lr)
        for essai in range(ESSAIS + 1):
            d = BANC / f"{m}-{essai}"
            if (d / "resultats.json").exists():
                print(f"Déjà fait : {d.name}", flush=True)
                continue
            print(f"##### {d.name}", flush=True)
            code = sft(
                "--modele",
                m,
                "--essai",
                essai,
                "--lr",
                lr,
                "--micro",
                MICRO[m],
                "--micro-val",
                MICRO_VAL[m],
                "--sortie",
                d,
            )
            if code:
                echecs.append(f"{d.name} (code {code})")
    print(f"TOUT EST FINI. Échecs : {echecs or 'aucun'}", flush=True)


if __name__ == "__main__":
    main()
