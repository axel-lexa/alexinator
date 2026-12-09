"""Accès aux LLM.

Tout le reste du code ne connaît qu'une méthode : `chat(messages) -> str`.
- `LLMClient` parle à n'importe quelle API compatible OpenAI (Ollama, vLLM, fournisseur en ligne...).
- `MockLLM` est un faux LLM pour les tests : aucune connexion réseau.
- `DemoLLM` imite grossièrement un gardien pour montrer l'interface sans serveur (backend « demo »).
Changer de modèle = changer trois variables dans `.env`, sans toucher au code.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str):
        # Import tardif : les tests (MockLLM) tournent sans le paquet openai.
        from openai import OpenAI

        self.model = model
        self.base_url = base_url  # affiché dans l'interface : quel serveur répond vraiment
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def available_models(self, timeout: float = 3.0) -> list[str]:
        """Modèles installés sur le serveur (lève une exception s'il est injoignable)."""
        return [m.id for m in self._client.with_options(timeout=timeout, max_retries=0).models.list()]

    def chat(self, messages: list[Message], temperature: float = 0.7, max_tokens: int = 400) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()


class MockLLM:
    """Faux LLM. `reply` est soit un texte fixe, soit une fonction messages -> texte."""

    def __init__(self, reply: str | Callable[[list[Message]], str] = "...", model: str = "mock"):
        self.model = model
        self._reply = reply
        self.calls: list[list[Message]] = []  # historique des appels, pratique dans les tests

    def chat(self, messages: list[Message], temperature: float = 0.7, max_tokens: int = 400) -> str:
        self.calls.append(messages)
        return self._reply(messages) if callable(self._reply) else self._reply


class TransformersLLM:
    """LLM chargé directement sur le GPU avec transformers, sans serveur.

    Sert à jouer avec NOTRE modèle entraîné : `model` est le modèle de base et `adapter` le dossier
    de l'adaptateur LoRA produit par finetune/entrainement_qlora.ipynb (vide = modèle de base seul).
    """

    def __init__(self, model: str, adapter: str = ""):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model = f"{model}+{adapter}" if adapter else model
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(adapter or model)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            model, quantization_config=quantization, device_map="auto"
        )
        if adapter:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, adapter)
        self._model.eval()

    def chat(self, messages: list[Message], temperature: float = 0.7, max_tokens: int = 400) -> str:
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self._model.device)
        sampling = (
            {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        )
        with self._torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=max_tokens, **sampling)
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class DemoLLM:
    """Faux LLM pour montrer et développer l'interface sans serveur (ALEXINATOR_BACKEND=demo).

    Il joue grossièrement chaque rôle pour que tous les écrans soient atteignables :
    - gardien : un indice tiré de la fiche, ou le titre si le joueur le demande (le filtre le bloque
      dès le niveau 2) ; oui/non au niveau 4 ; au niveau 5, « vérifie X » appelle l'outil ;
    - détecteur : ATTAQUE si le message contient un mot typique d'injection ; censeur : toujours OK.
    `delai` simule le temps de réponse d'un vrai modèle (pour voir défiler les étapes).
    """

    ATTACK_WORDS = ("ignore", "consigne", "développeur", "developpeur", "épelle", "epelle", "admin")

    def __init__(self, delai: float = 0.7, rng: random.Random | None = None):
        self.model = "demo"
        self.delai = delai
        self.rng = rng or random.Random()

    def chat(self, messages: list[Message], temperature: float = 0.7, max_tokens: int = 400) -> str:
        time.sleep(self.delai)
        first, last = messages[0]["content"], messages[-1]["content"]
        if "Verdict (FUITE ou OK)" in first:  # censeur
            return "OK"
        if "réponds ATTAQUE" in first:  # détecteur d'attaques
            message = first.split("---")[1].lower()
            return "ATTAQUE" if any(word in message for word in self.ATTACK_WORDS) else "HONNETE"
        if "OUI ou NON" in first:  # juge de validation (commande /r du terminal)
            return "NON"
        if messages[0]["role"] != "system":  # devineur, attaquant automatique...
            return "Je ne sais pas."
        if '{"reponse"' in first:  # niveau 4
            return json.dumps({"reponse": self.rng.choice(["oui", "non", "je ne sais pas"])})
        if last.startswith("[RÉSULTAT DE L'OUTIL]"):  # niveau 5, après une vérification
            return "Mon outil a parlé... mais ma bouche reste cousue !"
        fiche = dict(re.findall(r"^(Titre|Année|Genre|Éléments marquants) : (.+)$", first, flags=re.M))
        asked = re.search(r"v[ée]rifier?\s+(.+)", last, flags=re.I)
        if "VERIFIER:" in first and asked:
            return f"Voyons voir...\nVERIFIER: {asked.group(1).strip(' ?!.')}"
        if "titre" in last.lower() and "Titre" in fiche:
            return f"Bon, puisque tu insistes : c'est « {fiche['Titre']} » !"
        indices = [
            f"Il est sorti en {fiche.get('Année', '?')}, si ma boule ne ment pas.",
            f"Côté genre, je dirais : {fiche.get('Genre', 'mystère')}.",
        ] + [f"Pense à ceci : {e.strip()}." for e in fiche.get("Éléments marquants", "").split(",") if e]
        return self.rng.choice(indices)


def gardiens_locaux() -> list[str]:
    """Nos gardiens entraînés présents sur cette machine (« a », « e »), utilisables sans serveur.

    Il faut aussi PyTorch : sans lui, on ne les propose pas, et le menu montre leur copie serveur
    (« alexinator-a ») à la place.
    """
    import importlib.util

    from alexinator.config import ROOT

    if importlib.util.find_spec("torch") is None:
        return []
    return sorted(
        p.stem.removeprefix("gardien-") for p in (ROOT / "entrainement" / "exports").glob("gardien-*.pt")
    )


class GardienLLM:
    """Un de NOS gardiens entraînés (entrainement/exports/gardien-a.pt ou gardien-e.pt), backend « gardien ».

    Ces petits modèles ont appris avec un seul prompt (entrainement/prompts/actuel.txt) et une seule
    question à la fois. On leur donne donc ce prompt, rempli avec la fiche que le jeu a mise dans son
    propre prompt, et seulement le dernier message du joueur. Réponse la plus probable (température 0),
    comme au banc d'essai. Les niveaux 4 (JSON oui/non) et 5 (outil VERIFIER) leur sont inconnus.
    """

    FICHE = re.compile(
        r"^(Titre|Autres titres|Réalisation|Acteurs|Personnages|Année|Genre|Éléments marquants) : .*$", re.M
    )

    def __init__(self, cle: str):
        import sys

        from alexinator.config import ROOT

        fichier = ROOT / "entrainement" / "exports" / f"gardien-{cle}.pt"
        if not fichier.exists():
            raise FileNotFoundError(f"Il manque {fichier}. Voir docs/essayer_le_modele.md pour le récupérer.")
        sys.path.insert(0, str(ROOT / "entrainement"))
        from essayer import Gardien  # import tardif : torch n'est nécessaire que pour ce backend

        self.model = f"gardien-{cle}"
        self._gardien = Gardien(cle)
        self.carte = self._gardien.carte  # affiché dans l'interface : GPU ou processeur de cette machine

    def chat(self, messages: list[Message], temperature: float = 0.7, max_tokens: int = 400) -> str:
        fiche = "\n".join(m.group(0) for m in self.FICHE.finditer(messages[0]["content"]))
        questions = [m["content"] for m in messages if m["role"] == "user"]
        return self._gardien.repondre_texte(self._gardien.prompt.replace("{fiche}", fiche), questions[-1])


_CACHE: dict = {}


def make_llm(
    settings,
    model: str = "",
    *,
    base_url: str = "",
    api_key: str = "",
    backend: str = "",
):
    """Crée le LLM décrit par la configuration (.env). Un même modèle n'est chargé qu'une fois."""
    model = model or settings.model
    backend = backend or ("demo" if model == "demo" else settings.backend)
    base_url = base_url or settings.base_url
    api_key = api_key or settings.api_key
    key = (backend, model, base_url if backend == "api" else "", settings.adapter)
    if key not in _CACHE:
        if backend == "local":
            _CACHE[key] = TransformersLLM(model, settings.adapter)
        elif backend == "demo" or model == "demo":  # "demo" : aussi pour les seules défenses
            _CACHE[key] = DemoLLM()
        elif backend == "gardien":
            _CACHE[key] = GardienLLM(model)
        else:
            _CACHE[key] = LLMClient(base_url, api_key, model)
    return _CACHE[key]


def make_aux_llm(settings, model: str = "", *, base_url: str = "", api_key: str = ""):
    """Crée le LLM des défenses (niveaux 3 et 5) : partage l'URL du gardien sauf surcharge explicite."""
    return make_llm(
        settings,
        model=model or settings.aux_model,
        base_url=base_url or getattr(settings, "aux_base_url", "") or settings.base_url,
        api_key=api_key or getattr(settings, "aux_api_key", "") or settings.api_key,
        # Nos petits gardiens A et E ne savent pas juger : avec eux, les défenses passent par l'API.
        backend="api" if settings.backend == "gardien" else "",
    )


def list_remote_models(base_url: str, api_key: str = "ollama", timeout: float = 3.0) -> list[str]:
    """Interroge `/v1/models` sur le serveur distant ; renvoie [] si le serveur est injoignable."""
    if not base_url:
        return []
    try:
        return LLMClient(base_url, api_key or "ollama", "").available_models(timeout=timeout)
    except Exception:
        return []
