"""Lance un script d'entraînement en arrière-plan sur le serveur Windows (R9700).

    python entrainement/lancer_windows.py                        pré-entraînement d'Alexinator-110M (ou reprise)
    python entrainement/lancer_windows.py --script experiences a e
    python entrainement/lancer_windows.py --script experiences --statut

Le processus est détaché : il continue si le notebook ou le noyau Jupyter s'arrête.
Journal : logs/<script>.log ; numéro du processus : logs/<script>.pid.

Sur ce serveur, le compte n'a droit qu'à 300 Mo sur C:. Les caches de la carte AMD sont donc envoyés
sur D:, sinon le calcul s'arrête (« LLVM ERROR: no space on device »).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("ALEXINATOR_CACHE", "D:/imt-llm/cache/alexinator"))
LOGS = ROOT / "logs"

# Réglages du document de modélisation (16 x 1 024 x 32 ≈ 512 000 tokens par pas, 3 Md de tokens).
# Sauvegarde tous les 250 pas (~55 min) plutôt que 1 000 : le serveur est partagé.
PRETRAIN_ARGS = "--nom alexinator-110m --micro-batch 16 --accumulation 32 --tokens 3e9 --sauver-tous 250 --reprendre".split()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--script", default="pretrain", choices=("pretrain", "sft", "experiences", "banc"))
    p.add_argument("--statut", action="store_true")
    args, extra = p.parse_known_args()
    LOGS.mkdir(exist_ok=True)
    log_path = LOGS / f"{args.script}.log"
    if args.statut:
        print("".join(log_path.read_text(encoding="utf-8").splitlines(keepends=True)[-15:]))
        return

    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "LOCALAPPDATA": str(CACHE / "localappdata"),
        "AMD_COMGR_CACHE_DIR": str(CACHE / "comgr"),
        "XDG_CACHE_HOME": str(CACHE / "xdg"),
    }
    (CACHE / "localappdata").mkdir(parents=True, exist_ok=True)
    fixes = PRETRAIN_ARGS if args.script == "pretrain" else []
    cmd = [sys.executable, "-u", str(ROOT / "entrainement" / f"{args.script}.py"), *fixes, *extra]
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        )
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags
        )
    (LOGS / f"{args.script}.pid").write_text(str(proc.pid))
    print(f"Lancé (pid {proc.pid}) : {' '.join(cmd)}\nJournal : {log_path}")


if __name__ == "__main__":
    main()
