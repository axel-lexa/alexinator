"""Charge n'importe quel modèle du plan d'expériences derrière la même interface.

    charger("a")         notre modèle pré-entraîné
    charger("e")         asi/gpt-fr-cased-small (modèle français public, 124 M de paramètres)
    charger("f")         Qwen2.5-7B-Instruct (7,6 milliards de paramètres), adapté avec LoRA
    charger_export(f)    un gardien déjà entraîné, dans un fichier fabriqué par exporter.py

Renvoie un Modele avec : reseau(x, y) -> (logits, loss), tokenizer (bibliothèque tokenizers), block.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

from alexinator.gpt import (
    FIN,
    GPT,
    PAD,
    SPECIAL_TOKENS,
    GPTConfig,
    encode_conversation,
    load_checkpoint,
    sanitize,
)

ROOT = Path(__file__).resolve().parent.parent
BASE_A = ROOT / "entrainement" / "runs" / "alexinator-110m" / "meilleur.pt"
MODELES_HF = {"e": "asi/gpt-fr-cased-small"}
GROS = {"f": "Qwen/Qwen2.5-7B-Instruct"}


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

    pad: int = -1

    def __post_init__(self):
        if self.pad < 0:
            self.pad = self.tokenizer.token_to_id(PAD)

    def encoder(self, messages: list[dict[str, str]], add_generation_prompt: bool = False):
        """Conversation -> (tokens, tokens à apprendre)."""
        return encode_conversation(self.tokenizer, messages, add_generation_prompt)

    def poids(self) -> dict:
        """Les poids à garder après le fine-tuning."""
        return self.reseau.state_dict()

    @property
    def parametres(self) -> int:
        return sum(p.numel() for p in self.reseau.parameters())

    def optimiseur(self, lr: float):
        return torch.optim.AdamW(
            [p for p in self.reseau.parameters() if p.requires_grad],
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


class ReseauLora(torch.nn.Module):
    """Gros modèle gelé + petits adaptateurs LoRA. La loss ne calcule que les positions à apprendre."""

    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, idx, targets=None):
        interne = self.hf.get_base_model()
        h = interne.model(input_ids=idx, use_cache=False).last_hidden_state
        if targets is None:
            return interne.lm_head(h[:, -1:]), None
        masque = targets != -100
        logits = interne.lm_head(h[masque])
        return logits, F.cross_entropy(logits.float(), targets[masque])


class ModeleLora(Modele):
    """Même interface, avec le format de conversation du gros modèle (ChatML)."""

    def encoder(self, messages, add_generation_prompt=False):
        ids, labels = [], []
        debut, fin = (self.tokenizer.token_to_id(t) for t in ("<|im_start|>", "<|im_end|>"))
        saut = self.tokenizer.encode("\n").ids
        for m in messages:
            # sanitize : le joueur ne peut pas écrire lui-même un token spécial (comme pour A et E)
            contenu = self.tokenizer.encode(sanitize(m["content"])).ids
            entete = [debut, *self.tokenizer.encode(m["role"]).ids, *saut]
            appris = m["role"] == "assistant"
            ids += [*entete, *contenu, fin, *saut]
            labels += [-100] * len(entete) + (contenu + [fin] if appris else [-100] * (len(contenu) + 1))
            labels += [-100] * len(saut)
        if add_generation_prompt:
            entete = [debut, *self.tokenizer.encode("assistant").ids, *saut]
            ids += entete
            labels += [-100] * len(entete)
        return ids, labels

    def poids(self):
        return {k: p for k, p in self.reseau.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def generer(self, ids, max_new, autocast, temperature=0.0):
        """Réponse la plus probable. Le cache évite de relire toute la conversation à chaque token."""
        device = next(self.reseau.parameters()).device
        idx = torch.tensor([ids[-(self.block - max_new) :]], device=device)
        self.reseau.eval()
        reglages = (
            {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        )
        fins = [self.tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")]
        with autocast():
            # repetition_penalty=1 : Qwen met 1,05 par défaut, A et E n'en ont pas
            sortie = self.reseau.hf.generate(
                input_ids=idx,
                attention_mask=torch.ones_like(idx),
                max_new_tokens=max_new,
                repetition_penalty=1.0,
                top_k=None,
                top_p=None,
                eos_token_id=fins,
                pad_token_id=self.pad,
                use_cache=True,
                **reglages,
            )
        return self.tokenizer.decode(sortie[0, idx.size(1) :].tolist(), skip_special_tokens=True).strip()


def _charger_gros(cle: str, device: str, dropout: float) -> Modele:
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    nom = GROS[cle]
    tok = Tokenizer.from_file(hf_hub_download(nom, "tokenizer.json"))
    hf = AutoModelForCausalLM.from_pretrained(nom, dtype=torch.bfloat16, attn_implementation="sdpa")
    hf = hf.to(device)
    for p in hf.parameters():
        p.requires_grad = False
    torch.manual_seed(0)  # le départ des adaptateurs ne dépend pas de l'essai (comme pour E)
    hf = get_peft_model(
        hf,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    # 1 024 : même longueur maximale que A et E, pour garder les mêmes conversations
    return ModeleLora(cle, ReseauLora(hf), tok, 1024, tok.token_to_id("<|endoftext|>"))


def charger(cle: str, device: str = "cuda", dropout: float = 0.0) -> Modele:
    if cle in GROS:
        return _charger_gros(cle, device, dropout)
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
