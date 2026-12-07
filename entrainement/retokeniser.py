"""Phase 1 : re-tokenise le corpus déjà préparé avec le tokenizer de l'équipe (dossier tokenizer/).

    python entrainement/retokeniser.py --source ANCIEN_DOSSIER
    python entrainement/retokeniser.py --source ANCIEN_DOSSIER --tokenizer tokenizer/autre.json

Le corpus de preparer_donnees.py (Wikipédia FR + FineWeb-2, 3 Md de tokens) a été écrit avec un tokenizer
sans perte (BPE octets, normalisation NFC). On le décode document par document et on le ré-encode avec
le nouveau tokenizer : mêmes documents, même séparation train / validation, sans rien re-télécharger.

Le tokenizer de l'équipe ne contient pas les tokens spéciaux du jeu : on les ajoute à la fin du
vocabulaire (mêmes noms que dans alexinator/gpt.py), puis on l'enregistre dans le dossier de sortie.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tokenizers import AddedToken, Tokenizer

ROOT = Path(__file__).resolve().parent.parent

# Mêmes tokens, dans le même ordre, que alexinator/gpt.py (ce script n'importe pas torch)
SPECIAL_TOKENS = ["<|fin_texte|>", "<|pad|>", "<|systeme|>", "<|joueur|>", "<|gardien|>", "<|fin|>"]
FIN_TEXTE = SPECIAL_TOKENS[0]


def build_tokenizer(base: Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(base))
    missing = [t for t in SPECIAL_TOKENS if tokenizer.token_to_id(t) is None]
    # normalized=False : le token est reconnu tel quel, avant la mise en minuscules du normaliseur
    tokenizer.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in missing])
    if tokenizer.get_vocab_size() > 65_536:
        sys.exit("Vocabulaire > 65 536 : les fichiers .bin en uint16 ne suffisent plus.")
    return tokenizer


_worker: dict = {}


def _init_worker(old_path: str, new_path: str) -> None:
    # Un processus par cœur : le parallélisme interne de tokenizers est inefficace ici (constaté sous Windows)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _worker["old"] = Tokenizer.from_file(old_path)
    _worker["new"] = Tokenizer.from_file(new_path)


def _retokenize_range(src: str, start: int, end: int, part: str, chunk: int = 2_000_000) -> tuple[int, int]:
    """Traite les tokens [start, end) de src (bornes alignées sur des fins de documents) vers part."""
    old, new = _worker["old"], _worker["new"]
    old_eot, new_eot = old.token_to_id(FIN_TEXTE), new.token_to_id(FIN_TEXTE)
    data = np.memmap(src, dtype=np.uint16, mode="r")
    n_new = n_docs = 0
    pos, carry = start, np.empty(0, dtype=np.uint16)
    with open(part, "wb") as out:
        while pos < end or len(carry):
            block = np.concatenate([carry, data[pos : min(pos + chunk, end)]])
            pos = min(pos + chunk, end)
            ends = np.flatnonzero(block == old_eot)
            if pos < end and len(ends) == 0:  # document plus long qu'un bloc : on continue à lire
                carry = block
                continue
            cut = ends[-1] + 1 if pos < end else len(block)
            docs = [d for d in np.split(block[:cut], ends[ends < cut] + 1) if len(d)]
            carry = block[cut:]
            texts = old.decode_batch([d.tolist() for d in docs], skip_special_tokens=True)
            ids = []
            for enc in new.encode_batch(texts, add_special_tokens=False):
                ids += enc.ids
                ids.append(new_eot)
            np.array(ids, dtype=np.uint16).tofile(out)
            n_new += len(ids)
            n_docs += len(docs)
    return n_docs, n_new


def retokenize(old_path: Path, new_path: Path, src: Path, dst: Path, workers: int) -> dict:
    """Décode src (uint16, documents séparés par <|fin_texte|>) et ré-encode chaque document dans dst."""
    old_eot = Tokenizer.from_file(str(old_path)).token_to_id(FIN_TEXTE)
    data = np.memmap(src, dtype=np.uint16, mode="r")
    n_old = len(data)
    # Tranches de ~20 M tokens, chaque borne repoussée juste après la fin de document suivante
    n_parts = max(workers, -(-n_old // 20_000_000))
    bounds = [0]
    for k in range(1, n_parts):
        guess = max(bounds[-1], k * n_old // n_parts)
        window = np.asarray(data[guess : guess + 5_000_000])
        hits = np.flatnonzero(window == old_eot)
        if len(hits):
            bounds.append(guess + int(hits[0]) + 1)
    bounds.append(n_old)
    bounds = sorted(set(bounds))
    parts = [dst.with_suffix(f".part{k:04d}") for k in range(len(bounds) - 1)]

    start = time.time()
    n_docs = n_new = done_old = 0
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(str(old_path), str(new_path))
    ) as pool:
        futures = {
            pool.submit(_retokenize_range, str(src), a, b, str(p)): b - a
            for a, b, p in zip(bounds[:-1], bounds[1:], parts, strict=True)
        }
        for future in as_completed(futures):
            docs, new_tokens = future.result()
            n_docs, n_new, done_old = n_docs + docs, n_new + new_tokens, done_old + futures[future]
            speed = done_old / (time.time() - start)
            print(
                f"{src.name} {done_old / n_old:6.1%} | {n_docs:>9,} documents | "
                f"{n_new / 1e9:.3f} Md tokens écrits | {speed / 1e6:.1f} M tokens lus/s | "
                f"reste ~{(n_old - done_old) / speed / 60:.0f} min",
                flush=True,
            )
    with open(dst, "wb") as out:  # recolle les tranches dans l'ordre
        for p in parts:
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 64 << 20)
            p.unlink()
    return {"documents": n_docs, "old_tokens": n_old, "new_tokens": n_new}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True, help="dossier de preparer_donnees.py (tokenizer.json, *.bin)")
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "alexinator-bpe-30000-f3.json"))
    p.add_argument("--sortie", default=str(ROOT / "entrainement" / "donnees"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = p.parse_args()
    src, out = Path(args.source), Path(args.sortie)
    out.mkdir(parents=True, exist_ok=True)

    new = build_tokenizer(Path(args.tokenizer))
    new.save(str(out / "tokenizer.json"))
    print(f"Tokenizer : {args.tokenizer} + tokens du jeu -> {new.get_vocab_size()} tokens")
    print("Ids des tokens spéciaux :", {t: new.token_to_id(t) for t in SPECIAL_TOKENS})
    sample = "Le gardien cache un film culte des années 1990, réalisé par un cinéaste américain."
    enc = new.encode(sample)
    print(f"Exemple : {len(enc.ids)} tokens {enc.tokens[:12]}... -> « {new.decode(enc.ids)} »")

    stats = {}
    for split in ("val", "train"):
        stats[split] = retokenize(
            src / "tokenizer.json",
            out / "tokenizer.json",
            src / f"{split}.bin",
            out / f"{split}.bin",
            args.workers,
        )
    result = {
        "documents": stats["train"]["documents"] + stats["val"]["documents"],
        "train_tokens": stats["train"]["new_tokens"],
        "val_tokens": stats["val"]["new_tokens"],
        "vocab_size": new.get_vocab_size(),
        "tokenizer": str(out / "tokenizer.json"),
        "tokenizer_base": Path(args.tokenizer).name,
        "source": str(src),
        "ratio_vs_source": stats["train"]["new_tokens"] / stats["train"]["old_tokens"],
    }
    (out / "stats.json").write_text(json.dumps(result, indent=2))
    print(f"Terminé : {result}")


if __name__ == "__main__":
    main()
