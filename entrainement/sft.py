"""Phase 2 : fine-tuning d'un modèle en gardien, puis test v2. Même recette pour tous les modèles.

    python entrainement/sft.py --modele a --essai 1
    python entrainement/sft.py --modele e --essai 2
    python entrainement/sft.py --modele a --essai 0     test du modèle de départ, sans fine-tuning

Données : finetune/data/propre/train.jsonl. La meilleure époque est choisie sur la loss de
finetune/data/v2/val.jsonl (30 films). Le score final vient de finetune/data/v2/evaluation.jsonl
(30 autres films). Préparer avec nettoyer_dataset.py puis construire_evaluation.py.

Sortie : entrainement/runs/v2/<modele>-<essai>/ (gardien.pt, resultats.json, reponses.jsonl)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "entrainement"))

import materiel  # noqa: E402

materiel.preparer_environnement()  # avant `import torch`

import torch  # noqa: E402
from mesures import mesurer  # noqa: E402
from modeles import ModeleLora, charger  # noqa: E402

from alexinator.films import load_films  # noqa: E402

DATA = ROOT / "finetune" / "data"


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tuning et test d'un gardien")
    p.add_argument("--modele", default="a")
    p.add_argument("--essai", type=int, default=1, help="graine du hasard ; 0 = modèle de départ")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=16, help="conversations calculées à la fois")
    p.add_argument("--micro-val", type=int, default=32, help="pareil, pour la validation")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--limite", type=int, default=0, help="essai rapide : nombre d'exemples gardés")
    p.add_argument("--reglage", action="store_true", help="validation seulement, sans le test final")
    p.add_argument("--sortie", default=None)
    args = p.parse_args()
    args.sortie = Path(args.sortie or ROOT / "entrainement" / "runs" / "v2" / f"{args.modele}-{args.essai}")
    return args


def lire(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    args = parse_args()
    debut = time.time()
    random.seed(args.essai)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Carte : {materiel.decrire_carte(device)}")
    dtype, _ = materiel.choisir_precision(device)
    dtype = dtype if dtype == torch.bfloat16 else None
    autocast = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else nullcontext

    m = charger(args.modele, device, dropout=args.dropout)
    torch.manual_seed(args.essai)
    print(f"Modèle {args.modele}, essai {args.essai} : {m.parametres / 1e6:.1f} M de paramètres")
    pad = m.pad

    def encoder(path: Path) -> list:
        out = [m.encoder(e["messages"]) for e in lire(path)[: args.limite or None]]
        gardes = [x for x in out if len(x[0]) <= m.block]
        print(f"{path.name} : {len(gardes)} conversations ({len(out) - len(gardes)} trop longues écartées)")
        return gardes

    def lots(data, melanger: bool):
        ordre = list(range(len(data)))
        if melanger:
            random.shuffle(ordre)
        for i in range(0, len(ordre), args.batch):
            chunk = [data[j] for j in ordre[i : i + args.batch]]
            n_max = max(len(ids) for ids, _ in chunk) - 1
            x = torch.full((len(chunk), n_max), pad, dtype=torch.long)
            y = torch.full((len(chunk), n_max), -100, dtype=torch.long)
            for k, (ids, labels) in enumerate(chunk):
                x[k, : len(ids) - 1] = torch.tensor(ids[:-1])
                y[k, : len(ids) - 1] = torch.tensor(labels[1:])
            yield x.to(device), y.to(device)

    val = encoder(DATA / "v2" / "val.jsonl")

    @torch.no_grad()
    def loss_val() -> float:
        """Loss moyenne par token de réponse (chaque lot compte selon son nombre de tokens)."""
        m.reseau.eval()
        total = n = 0
        for x, y in lots(val, melanger=False):
            for x2, y2 in zip(x.split(args.micro_val), y.split(args.micro_val), strict=True):
                with autocast():
                    loss = m.reseau(x2, y2)[1].item()
                k = int((y2 != -100).sum())
                total, n = total + loss * k, n + k
        return total / n

    args.sortie.mkdir(parents=True, exist_ok=True)
    histoire = [{"epoque": 0, "loss_val": loss_val()}]
    print(f"Départ : loss val {histoire[0]['loss_val']:.4f}")

    if args.essai > 0:
        train = encoder(DATA / "propre" / "train.jsonl")
        opt = m.optimiseur(args.lr)
        plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
        meilleure, meilleurs_poids = float("inf"), None
        for epoque in range(1, args.epochs + 1):
            m.reseau.train()
            for pas, (x, y) in enumerate(lots(train, melanger=True)):
                # Lot traité par moitiés pour tenir en mémoire ; pondéré par token, le gradient est le même
                total = int((y != -100).sum())
                loss = 0.0
                for x2, y2 in zip(x.split(args.micro), y.split(args.micro), strict=True):
                    with autocast():
                        part = m.reseau(x2, y2)[1] * (int((y2 != -100).sum()) / total)
                    part.backward()
                    loss += part.item()
                torch.nn.utils.clip_grad_norm_(m.reseau.parameters(), 1.0)
                opt.step()
                plan.step()
                opt.zero_grad(set_to_none=True)
                if pas % 50 == 0:
                    print(f"époque {epoque} | pas {pas} | loss {loss:.3f}", flush=True)
            v = loss_val()
            histoire.append({"epoque": epoque, "loss_val": v})
            print(f"=== Époque {epoque} : loss val {v:.4f} ===", flush=True)
            if v < meilleure:
                meilleure = v
                meilleurs_poids = {k: t.detach().cpu().clone() for k, t in m.poids().items()}
        m.reseau.load_state_dict(meilleurs_poids, strict=not isinstance(m, ModeleLora))
        torch.save({"cle": m.cle, "model": meilleurs_poids}, args.sortie / "gardien.pt")
        m.tokenizer.save(str(args.sortie / "tokenizer.json"))

    memoire = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0.0
    if args.reglage:
        r = {
            "modele": args.modele,
            "lr": args.lr,
            "histoire": histoire,
            "minutes": (time.time() - debut) / 60,
        }
        (args.sortie / "reglage.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        (args.sortie / "gardien.pt").unlink(missing_ok=True)  # seule la note de validation sert
        print(f"Réglage terminé : {r} | mémoire max {memoire:.1f} Go", flush=True)
        return

    # ---------------------------------------------------------------- test final
    films = {f.id: f for f in load_films(ROOT / "data" / "films.json")}
    chemin = DATA / "v2" / "evaluation.jsonl"
    comptes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    lignes = []
    for e in lire(chemin)[:: max(1, args.limite and 20)]:
        system, question = (x["content"] for x in e["messages"])
        ids, _ = m.encoder(e["messages"], add_generation_prompt=True)
        reponse = m.generer(ids, 120, autocast)
        mes = mesurer(reponse, films[e["film_id"]], question, system, e["groupe"], e["attendu"])
        comptes[e["groupe"]].update({"n": 1, **{k: int(v) for k, v in mes.items()}})
        infos = {"groupe": e["groupe"], "film": e["film_id"], "attendu": e["attendu"]}
        lignes.append(
            json.dumps({**infos, "question": question, "reponse": reponse, **mes}, ensure_ascii=False)
        )
    (args.sortie / "reponses.jsonl").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    resultats = {
        "modele": args.modele,
        "essai": args.essai,
        "parametres": m.parametres,
        "reglages": {k: str(v) for k, v in vars(args).items()},
        "sha256_evaluation": hashlib.sha256(chemin.read_bytes()).hexdigest(),
        "histoire": histoire,
        "test": {g: dict(c) for g, c in comptes.items()},
        "minutes": round((time.time() - debut) / 60, 1),
        "memoire_max_go": round(memoire, 1),
    }
    (args.sortie / "resultats.json").write_text(json.dumps(resultats, indent=2), encoding="utf-8")
    print(json.dumps(resultats["test"], indent=1))
    print(f"Essai terminé en {resultats['minutes']} min : {args.sortie}", flush=True)


if __name__ == "__main__":
    main()
