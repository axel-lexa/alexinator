"""Charge n'importe quel modèle du plan d'expériences derrière la même interface.

    charger("a")         notre modèle pré-entraîné
    charger("e")         asi/gpt-fr-cased-small (modèle français public, 124 M de paramètres)
    charger_export(f)    un gardien déjà entraîné, dans un fichier fabriqué par exporter.py

Renvoie un Modele avec : reseau(x, y) -> (logits, loss), tokenizer (bibliothèque tokenizers), block.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from alexinator.gpt import FIN, GPT, SPECIAL_TOKENS, GPTConfig, load_checkpoint

ROOT = Path(__file__).resolve().parent.parent
BASE_A = ROOT / "entrainement" / "runs" / "alexinator-110m" / "meilleur.pt"
MODELES_HF = {"e": "asi/gpt-fr-cased-small"}


class ReseauHF(torch.nn.Module):
    """Donne à un modèle Hugging Face la même forme d'appel que notre GPT."""

    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, idx, targets=None):
        logits = self.hf(input_ids=idx, use_cache=False).logits
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        return logits, loss


@dataclass
class Modele:
    cle: str
    reseau: torch.nn.Module
    tokenizer: Tokenizer
    block: int

    @property
    def parametres(self) -> int:
        return sum(p.numel() for p in self.reseau.parameters())

    def optimiseur(self, lr: float):
        return torch.optim.AdamW(
            self.reseau.parameters(),
            lr=lr,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=torch.cuda.is_available(),
        )

    @torch.no_grad()
    def generer(self, ids: list[int], max_new: int, autocast, temperature: float = 0.0) -> str:
        """Réponse jusqu'au token <|fin|>. Température 0 : la plus probable, sans hasard."""
        device = next(self.reseau.parameters()).device
        fin = self.tokenizer.token_to_id(FIN)
        idx = torch.tensor([ids[-(self.block - max_new) :]], device=device)
        debut = idx.size(1)
        self.reseau.eval()
        for _ in range(max_new):
            with autocast():
                logits, _ = self.reseau(idx)
            logits = logits[:, -1, :].float()
            if temperature > 0:
                suivant = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
            else:
                suivant = logits.argmax(dim=-1, keepdim=True)
            if suivant.item() == fin:
                break
            idx = torch.cat([idx, suivant], dim=1)
        return self.tokenizer.decode(idx[0, debut:].tolist(), skip_special_tokens=True).strip()


def _charger_hf(cle: str, device: str, dropout: float) -> Modele:
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM

    nom = MODELES_HF[cle]
    # Le dépôt n'a pas de tokenizer.json : on lit directement le vocabulaire et les fusions BPE
    vocab, merges = (hf_hub_download(nom, f) for f in ("vocab.json", "merges.txt"))
    tok = Tokenizer(models.BPE.from_file(vocab, merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    hf = AutoModelForCausalLM.from_pretrained(
        nom,
        dtype=torch.float32,
        attn_implementation="sdpa",
        resid_pdrop=dropout,
        embd_pdrop=dropout,
        attn_pdrop=dropout,
    )
    avant = hf.get_input_embeddings().weight.shape[0]
    assert tok.get_vocab_size() <= avant, (tok.get_vocab_size(), avant)
    # Les tokens du jeu sont nouveaux pour ce modèle : 6 lignes d'embedding en plus, apprises au fine-tuning
    if tok.get_vocab_size() < avant:
        tok.add_tokens(
            [AddedToken(f"<|inutilise{i}|>", normalized=False) for i in range(avant - tok.get_vocab_size())]
        )
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])
    torch.manual_seed(0)  # l'initialisation des 6 nouvelles lignes ne dépend pas de l'essai
    hf.resize_token_embeddings(tok.get_vocab_size())
    return Modele(cle, ReseauHF(hf).to(device), tok, hf.config.n_positions)


def charger(cle: str, device: str = "cuda", dropout: float = 0.0) -> Modele:
    if cle in MODELES_HF:
        return _charger_hf(cle, device, dropout)
    reseau, ckpt = load_checkpoint(str(BASE_A), "cpu", dropout=dropout)
    return Modele(cle, reseau.to(device), Tokenizer.from_file(ckpt["tokenizer"]), reseau.cfg.block_size)


def charger_export(fichier: Path, device: str = "cuda") -> Modele:
    """Recharge un gardien exporté : tout est dans le fichier, rien à télécharger en plus."""
    x = torch.load(fichier, map_location="cpu", weights_only=True)
    tok = Tokenizer.from_str(x["tokenizer"])
    if x["cle"] in MODELES_HF:
        from transformers import AutoModelForCausalLM, GPT2Config

        config = GPT2Config(**{**x["config"], "vocab_size": tok.get_vocab_size()})
        reseau = ReseauHF(AutoModelForCausalLM.from_config(config))
        block, partage = config.n_positions, {"hf.lm_head.weight"}
    else:
        reseau = GPT(GPTConfig(**{**x["config"], "dropout": 0.0}))
        block, partage = reseau.cfg.block_size, {"lm_head.weight"}
    # La sortie et l'embedding partagent leurs poids : le fichier ne les contient qu'une fois
    manquants, inconnus = reseau.load_state_dict({k: t.float() for k, t in x["poids"].items()}, strict=False)
    assert set(manquants) <= partage and not inconnus, (manquants, inconnus)
    return Modele(x["cle"], reseau.to(device).eval(), tok, block)
