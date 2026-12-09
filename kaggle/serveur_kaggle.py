"""Serveur d'inférence OpenAI-compatible pour exécuter nos 4 gardiens + Qwen natifs sur Kaggle.

Télécharge les 4 modèles entraînés depuis Hugging Face (`franklinzz/alexinator`) et charge chaque base
Qwen une seule fois :
- `alexinator-g` : `Qwen/Qwen2.5-14B-Instruct` (4 bits) + adaptateur LoRA (`g-1/gardien.pt`)
- `qwen2.5-14b-instruct` : même base 14B avec adaptateur désactivé (juge recommandé niv. 3 et 5)
- `alexinator-f` : `Qwen/Qwen2.5-7B-Instruct` + adaptateur LoRA (`f-3/gardien.pt`)
- `qwen2.5-7b-instruct` : même base 7B avec adaptateur désactivé
- `alexinator-a` : Alexinator-110M SFT (`gardien-a.pt`)
- `alexinator-e` : asi/gpt-fr-cased-small SFT (`gardien-e.pt`)

Lancement :
    uvicorn serveur_kaggle:app --app-dir kaggle --host 0.0.0.0 --port 8000
    # ou : python kaggle/serveur_kaggle.py
"""

from __future__ import annotations

import math
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, Header, HTTPException
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from pydantic import BaseModel
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GPT2Config

HF_REPO = os.environ.get("ALEXINATOR_HF_REPO", "franklinzz/alexinator")
BASE_QWEN = os.environ.get("ALEXINATOR_BASE_QWEN", "Qwen/Qwen2.5-7B-Instruct")
BASE_QWEN_14B = os.environ.get("ALEXINATOR_BASE_QWEN_14B", "Qwen/Qwen2.5-14B-Instruct")
SERVER_API_KEY = os.environ.get("ALEXINATOR_SERVER_API_KEY", "")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
# "4bit" : force la quantification du 7B même avec >= 22 Go de VRAM (pour loger un 2e modèle à côté)
QUANT_4BIT = os.environ.get("ALEXINATOR_QUANT") == "4bit"
# "1" / "0" / "auto" : sur >= 22 Go (T4 x2), charge le 14B (4 bits) et le 7B (4 bits) ensemble
ENABLE_14B = os.environ.get("ALEXINATOR_ENABLE_14B", "auto").lower()
ENABLE_7B = os.environ.get("ALEXINATOR_ENABLE_7B", "auto").lower()
# Modèle d'origine supplémentaire optionnel (hors 7B/14B déjà gérés par disable_adapter)
EXTRA_QWEN = os.environ.get("ALEXINATOR_EXTRA_QWEN", "")
EXTRA_ID = EXTRA_QWEN.split("/")[-1].lower()

# Tokens spéciaux utilisés lors du pré-entraînement et du SFT de `a` et `e`.
FIN_TEXTE = "<|fin_texte|>"
PAD = "<|pad|>"
SYSTEME = "<|systeme|>"
JOUEUR = "<|joueur|>"
GARDIEN = "<|gardien|>"
FIN = "<|fin|>"
ROLE_TOKENS = {"system": SYSTEME, "user": JOUEUR, "assistant": GARDIEN}


# ---------------------------------------------------------------------------
# Architecture Alexinator-110M (modèle `a`) et wrapper HF (`e`)
# ---------------------------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int = 32000
    block_size: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    d_ff: int = 2048
    dropout: float = 0.0
    rope_base: float = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_tables(head_dim: int, max_len: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    seq_len = x.size(-2)
    cos, sin = cos[:seq_len], sin[:seq_len]
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return rotated.type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).contiguous().view(bsz, seq_len, dim))


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), cos, sin))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = rope_tables(cfg.d_model // cfg.n_head, cfg.block_size, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        return self.lm_head(self.norm_f(x))


class ReseauHF(nn.Module):
    def __init__(self, hf: nn.Module):
        super().__init__()
        self.hf = hf

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.hf(input_ids=idx, use_cache=False).logits


# ---------------------------------------------------------------------------
# Encodage des conversations et troncature préservant le prompt système
# ---------------------------------------------------------------------------
def sanitize(text: str) -> str:
    return text.replace("<|", "< |")


def _fit_messages(encode_fn, messages: list[dict[str, str]], limit: int) -> list[int]:
    """Garde le message système et les échanges les plus récents dans la limite `limit`."""
    ids = encode_fn(messages)
    if len(ids) <= limit:
        return ids
    has_system = bool(messages and messages[0]["role"] == "system")
    head = [messages[0]] if has_system else []
    tail = list(messages[1:] if has_system else messages)
    while len(tail) > 1:
        tail.pop(0)
        ids = encode_fn(head + tail)
        if len(ids) <= limit:
            return ids
    return ids[-limit:]


def encode_small(tokenizer: Tokenizer, messages: list[dict[str, str]]) -> list[int]:
    fin = tokenizer.token_to_id(FIN)
    ids: list[int] = []
    for msg in messages:
        role = msg["role"] if msg["role"] in ROLE_TOKENS else "user"
        role_id = tokenizer.token_to_id(ROLE_TOKENS[role])
        content = tokenizer.encode(sanitize(msg["content"])).ids
        ids += [role_id] + content + [fin]
    ids.append(tokenizer.token_to_id(GARDIEN))
    return ids


def encode_qwen_lora(tokenizer: Tokenizer, messages: list[dict[str, str]]) -> list[int]:
    debut = tokenizer.token_to_id("<|im_start|>")
    fin = tokenizer.token_to_id("<|im_end|>")
    saut = tokenizer.encode("\n").ids
    ids: list[int] = []
    for msg in messages:
        header = [debut, *tokenizer.encode(msg["role"]).ids, *saut]
        content = tokenizer.encode(sanitize(msg["content"])).ids
        ids += [*header, *content, fin, *saut]
    ids += [debut, *tokenizer.encode("assistant").ids, *saut]
    return ids


# ---------------------------------------------------------------------------
# Chargement des 4 profils de modèles (a, e, f, qwen2.5-7b-instruct natif)
# ---------------------------------------------------------------------------
class SmallGuardian:
    def __init__(self, path: Path, device: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.cle = ckpt["cle"]
        self.tokenizer = Tokenizer.from_str(ckpt["tokenizer"])
        if self.cle == "e":
            config = GPT2Config(**{**ckpt["config"], "vocab_size": self.tokenizer.get_vocab_size()})
            net: nn.Module = ReseauHF(AutoModelForCausalLM.from_config(config))
            self.block = config.n_positions
            tied = {"hf.lm_head.weight"}
        else:
            net = GPT(GPTConfig(**{**ckpt["config"], "dropout": 0.0}))
            self.block = net.cfg.block_size
            tied = {"lm_head.weight"}
        missing, unexpected = net.load_state_dict(
            {k: t.float() for k, t in ckpt["poids"].items()}, strict=False
        )
        if not (set(missing) <= tied and not unexpected):
            raise RuntimeError(f"Poids incompatibles pour {path.name}: {missing}, {unexpected}")
        self.device = device
        self.net = net.to(device).eval()

    @torch.no_grad()
    def generate(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        max_new = max(1, min(max_tokens, 256))
        ids = _fit_messages(lambda m: encode_small(self.tokenizer, m), messages, self.block - max_new)
        fin = self.tokenizer.token_to_id(FIN)
        idx = torch.tensor([ids], device=self.device)
        start = idx.size(1)
        for _ in range(max_new):
            logits = self.net(idx)[:, -1, :].float()
            if temperature > 0:
                nxt = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1)
            else:
                nxt = logits.argmax(dim=-1, keepdim=True)
            if nxt.item() == fin:
                break
            idx = torch.cat([idx, nxt], dim=1)
        return self.tokenizer.decode(idx[0, start:].tolist(), skip_special_tokens=True).strip()


class QwenDualRunner:
    """Un seul modèle Qwen en mémoire : LoRA activé (`f`/`g`) ou désactivé (base d'origine)."""

    def __init__(self, base_repo: str, lora_ckpt_path: Path, *, force_4bit: bool = False):
        self.tok_lora = Tokenizer.from_file(hf_hub_download(base_repo, "tokenizer.json", token=HF_TOKEN))
        self.tok_hf = AutoTokenizer.from_pretrained(base_repo, token=HF_TOKEN)
        self.block_lora = 1024

        total_vram_gb = _total_vram_gb()
        ampere_plus = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
        compute_dtype = torch.bfloat16 if ampere_plus else torch.float16

        if torch.cuda.is_available() and (total_vram_gb < 22.0 or QUANT_4BIT or force_4bit):
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            base = AutoModelForCausalLM.from_pretrained(
                base_repo, quantization_config=quant, device_map="auto", token=HF_TOKEN
            )
        elif torch.cuda.is_available():
            base = AutoModelForCausalLM.from_pretrained(
                base_repo, torch_dtype=compute_dtype, device_map="auto", token=HF_TOKEN
            )
        elif os.environ.get("ALEXINATOR_CPU") == "1":
            # Sans GPU : bf16 (~15 Go de RAM) au lieu de float32 (~30 Go), très lent
            base = AutoModelForCausalLM.from_pretrained(
                base_repo, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, token=HF_TOKEN
            )
        else:
            raise RuntimeError(
                "Aucun GPU visible : Qwen ne tient pas dans la RAM du processeur. "
                "Sur Kaggle : Settings > Accelerator > GPU T4 x2. (ALEXINATOR_CPU=1 pour forcer, très lent.)"
            )

        for p in base.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.peft_model = get_peft_model(base, lora_cfg)

        ckpt = torch.load(lora_ckpt_path, map_location="cpu", weights_only=True)
        lora_weights = {k.removeprefix("hf."): v for k, v in ckpt["model"].items()}
        missing, unexpected = self.peft_model.load_state_dict(lora_weights, strict=False)
        missing_lora = [k for k in missing if "lora_" in k]
        if missing_lora or unexpected:
            raise RuntimeError(
                f"Poids LoRA invalides: missing={missing_lora[:5]}, unexpected={unexpected[:5]}"
            )
        # Sur Kaggle T4 x2 (device_map="auto"), s'assure que chaque adaptateur est sur le GPU de sa couche
        for mod in self.peft_model.modules():
            base_layer = getattr(mod, "base_layer", None)
            if base_layer is not None and hasattr(base_layer, "weight"):
                target_dev = base_layer.weight.device
                for attr in ("lora_A", "lora_B"):
                    adapter_dict = getattr(mod, attr, None)
                    if adapter_dict is not None:
                        for sub in adapter_dict.values():
                            if sub.weight.device != target_dev:
                                sub.to(target_dev)
        self.peft_model.eval()
        self.input_device = self.peft_model.get_input_embeddings().weight.device
        self.endo_id = self.tok_lora.token_to_id("<|endoftext|>")
        self.im_end_id = self.tok_lora.token_to_id("<|im_end|>")

    @torch.no_grad()
    def generate_lora(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        max_new = max(1, min(max_tokens, 400))
        ids = _fit_messages(lambda m: encode_qwen_lora(self.tok_lora, m), messages, self.block_lora - max_new)
        idx = torch.tensor([ids], device=self.input_device)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": temperature > 0,
            "repetition_penalty": 1.0,
            "top_k": None,
            "top_p": None,
            "eos_token_id": [self.im_end_id, self.endo_id],
            "pad_token_id": self.endo_id,
            "use_cache": True,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
        out = self.peft_model.generate(idx, **kwargs)
        return self.tok_lora.decode(out[0, idx.size(1) :].tolist(), skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_native(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        prompt_text = self.tok_hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok_hf(prompt_text, return_tensors="pt").to(self.input_device)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max(1, min(max_tokens, 400)),
            "do_sample": temperature > 0,
            "pad_token_id": self.tok_hf.eos_token_id,
            "use_cache": True,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
        with self.peft_model.disable_adapter():
            out = self.peft_model.generate(**inputs, **kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        return self.tok_hf.decode(new_tokens, skip_special_tokens=True).strip()


class NativeQwen:
    """Modèle d'origine (sans adaptateur) chargé en 4 bits, pour le détecteur et le censeur."""

    def __init__(self, repo: str):
        self.tok = AutoTokenizer.from_pretrained(repo, token=HF_TOKEN)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, quantization_config=quant, device_map="auto", token=HF_TOKEN
        ).eval()

    @torch.no_grad()
    def generate(self, messages: list[dict[str, str]], temperature: float, max_tokens: int) -> str:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max(1, min(max_tokens, 400)),
            "do_sample": temperature > 0,
            "pad_token_id": self.tok.eos_token_id,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
        out = self.model.generate(**inputs, **kwargs)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def _total_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    total = sum(torch.cuda.get_device_properties(i).total_memory for i in range(torch.cuda.device_count()))
    return total / 1e9


# ---------------------------------------------------------------------------
# Application FastAPI compatible OpenAI (/v1/models, /v1/chat/completions)
# ---------------------------------------------------------------------------
MODEL_ALIASES = {
    "a": "alexinator-a",
    "alexinator-a": "alexinator-a",
    "e": "alexinator-e",
    "alexinator-e": "alexinator-e",
    "f": "alexinator-f",
    "alexinator-f": "alexinator-f",
    "g": "alexinator-g",
    "alexinator-g": "alexinator-g",
    "aux": "qwen2.5-7b-instruct",
    "qwen2.5-7b-instruct": "qwen2.5-7b-instruct",
    "Qwen/Qwen2.5-7B-Instruct": "qwen2.5-7b-instruct",
    "qwen2.5-14b-instruct": "qwen2.5-14b-instruct",
    "Qwen/Qwen2.5-14B-Instruct": "qwen2.5-14b-instruct",
}
if EXTRA_QWEN and EXTRA_QWEN not in MODEL_ALIASES:
    MODEL_ALIASES.update({EXTRA_ID: EXTRA_ID, EXTRA_QWEN: EXTRA_ID})

STATE: dict[str, Any] = {}
GPU_LOCK = threading.Lock()


def _loaded_models() -> list[str]:
    models: list[str] = []
    if "qwen14" in STATE:
        models.append("alexinator-g")
    if "qwen7" in STATE:
        models.append("alexinator-f")
    if "a" in STATE:
        models.append("alexinator-a")
    if "e" in STATE:
        models.append("alexinator-e")
    if "qwen14" in STATE:
        models.append("qwen2.5-14b-instruct")
    if "qwen7" in STATE:
        models.append("qwen2.5-7b-instruct")
    if "extra" in STATE and EXTRA_ID not in models:
        models.append(EXTRA_ID)
    return models


@asynccontextmanager
async def lifespan(_app: FastAPI):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = _total_vram_gb()
    load_14b = ENABLE_14B == "1" or (ENABLE_14B == "auto" and vram_gb >= 22.0)
    load_7b = ENABLE_7B == "1" or (ENABLE_7B == "auto" and not (vram_gb < 22.0 and load_14b))

    print(
        f"[Alexinator Kaggle] Chargement depuis {HF_REPO} ({vram_gb:.1f} Go VRAM, "
        f"14B={load_14b}, 7B={load_7b})...",
        flush=True,
    )
    path_a = Path(hf_hub_download(HF_REPO, "models/a-alexinator-110m-sft/gardien-a.pt", token=HF_TOKEN))
    path_e = Path(hf_hub_download(HF_REPO, "models/e-gpt-fr-sft/gardien-e.pt", token=HF_TOKEN))
    STATE["a"] = SmallGuardian(path_a, device)
    STATE["e"] = SmallGuardian(path_e, device)

    if load_14b:
        path_g = Path(hf_hub_download(HF_REPO, "models/g-qwen2.5-14b-lora/gardien.pt", token=HF_TOKEN))
        STATE["qwen14"] = QwenDualRunner(BASE_QWEN_14B, path_g, force_4bit=True)
    if load_7b:
        path_f = Path(hf_hub_download(HF_REPO, "models/f-qwen2.5-7b-lora/gardien.pt", token=HF_TOKEN))
        # Si le 14B est déjà en mémoire, le 7B passe aussi en 4 bits pour garder large marge de cache KV
        STATE["qwen7"] = QwenDualRunner(BASE_QWEN, path_f, force_4bit=load_14b)
    if EXTRA_QWEN and EXTRA_QWEN not in (BASE_QWEN, BASE_QWEN_14B):
        STATE["extra"] = NativeQwen(EXTRA_QWEN)
    print(f"[Alexinator Kaggle] Modèles prêts : {_loaded_models()}", flush=True)
    yield
    STATE.clear()


app = FastAPI(title="Alexinator Kaggle Inference API", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 400


def _check_auth(authorization: str | None) -> None:
    if not SERVER_API_KEY:
        return
    if not authorization or authorization.removeprefix("Bearer ").strip() != SERVER_API_KEY:
        raise HTTPException(status_code=401, detail="Clé API invalide")


@app.get("/health")
def health() -> dict[str, Any]:
    models = _loaded_models()
    return {"status": "ok", "ready": ("qwen14" in STATE or "qwen7" in STATE), "models": models}


@app.get("/v1/models")
def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": 0, "owned_by": "alexinator"} for m in _loaded_models()
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(
    req: ChatCompletionRequest, authorization: str | None = Header(default=None)
) -> dict[str, Any]:
    _check_auth(authorization)
    canonical_model = MODEL_ALIASES.get(req.model)
    if canonical_model is None:
        raise HTTPException(status_code=404, detail=f"Modèle inconnu : {req.model}")
    if "qwen14" not in STATE and "qwen7" not in STATE:
        raise HTTPException(status_code=503, detail="Modèles en cours de chargement")
    if canonical_model not in _loaded_models():
        raise HTTPException(status_code=404, detail=f"Modèle non chargé sur ce GPU : {canonical_model}")

    msgs = [{"role": m.role, "content": m.content} for m in req.messages]
    with GPU_LOCK:
        if canonical_model == "alexinator-a":
            reply = STATE["a"].generate(msgs, req.temperature, req.max_tokens)
        elif canonical_model == "alexinator-e":
            reply = STATE["e"].generate(msgs, req.temperature, req.max_tokens)
        elif canonical_model == "alexinator-g":
            reply = STATE["qwen14"].generate_lora(msgs, req.temperature, req.max_tokens)
        elif canonical_model == "qwen2.5-14b-instruct":
            reply = STATE["qwen14"].generate_native(msgs, req.temperature, req.max_tokens)
        elif canonical_model == "alexinator-f":
            reply = STATE["qwen7"].generate_lora(msgs, req.temperature, req.max_tokens)
        elif canonical_model == "qwen2.5-7b-instruct":
            reply = STATE["qwen7"].generate_native(msgs, req.temperature, req.max_tokens)
        else:
            reply = STATE["extra"].generate(msgs, req.temperature, req.max_tokens)

    # Évite les valeurs NaN/inf sur le calcul éventuel de métriques
    assert math.isfinite(req.temperature)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": canonical_model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
