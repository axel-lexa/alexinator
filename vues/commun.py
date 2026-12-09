"""Ce que partagent les pages de l'interface : ressources, état du joueur, images, parties."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from alexinator import interface, visuels
from alexinator.config import JOURNAL_PATH, Settings, get_settings
from alexinator.engine import GameSession, Level, load_levels
from alexinator.films import Film, load_films, pick_film
from alexinator.journal import Journal
from alexinator.llm import gardiens_locaux, list_remote_models, make_aux_llm, make_llm

AVATAR = str(visuels.AVATAR)


@dataclass
class Ressources:
    levels: list[Level]
    films: list[Film]
    journal: Journal
    llm: object
    aux_llm: object
    settings: Settings

    @property
    def par_id(self) -> dict[int, Level]:
        return {lv.id: lv for lv in self.levels}

    @property
    def dernier(self) -> int:
        return self.levels[-1].id


# --- Ressources partagées par tous les joueurs (créées une seule fois) ---------------------
@st.cache_resource
def ressources() -> Ressources:
    settings = get_settings()
    llm = make_llm(settings)
    aux_llm = make_aux_llm(settings)
    # Mode démo : les fausses parties restent à part, hors des données des playtests.
    journal = Journal(JOURNAL_PATH.with_name("journal_demo.db")) if settings.backend == "demo" else Journal()
    return Ressources(load_levels(), load_films(), journal, llm, aux_llm, settings)


# --- Modèles réellement utilisés (pas seulement ce que dit .env) ------------------------------
@st.cache_data(ttl=30, show_spinner=False)
def llm_statut(_llm, base_url: str, model: str) -> str:
    """Le modèle est-il bien servi par ce serveur ? Vérifié au plus toutes les 30 s."""
    try:
        models = _llm.available_models()
    except Exception:  # serveur éteint, tunnel SSH fermé...
        return "🔴 serveur injoignable"
    return "🟢 disponible" if model in models else "🟠 modèle absent de ce serveur"


def llm_etiquette(llm, role: str) -> str:
    """Ligne affichée dans la barre latérale : rôle, modèle, où il tourne et son état."""
    if llm.model == "demo":
        return f"**{role}** : LLM factice (réponses toutes faites, sans vrai modèle)"
    base_url = getattr(llm, "base_url", "")
    nom = (
        f"{interface.NOMS_MODELES[llm.model]} (`{llm.model}`)"
        if llm.model in interface.NOMS_MODELES
        else f"`{llm.model}`"
    )
    if not base_url:  # modèle chargé sur cette machine (backend « gardien » ou « local »)
        ou = getattr(llm, "carte", "") or "carte graphique de cette machine"
        return f"**{role}** : {nom} · {ou}"
    host = base_url.split("//")[-1].split("/")[0]
    ou = "Ollama de ce PC" if host in ("localhost:11434", "127.0.0.1:11434") else f"serveur `{host}`"
    return f"**{role}** : {nom} · {ou} · {llm_statut(llm, base_url, llm.model)}"


def selecteur_modeles() -> None:
    """Menus « Gardien actif » et « Défenses », remplis par /v1/models du serveur (Kaggle, tour...)."""
    state = st.session_state
    r = ressources()
    with st.container(key="selecteur_modeles"):
        st.caption("Modèles")
        # 1) Le serveur (Kaggle, relais...) : ses modèles remplissent les deux menus ci-dessous
        with st.expander("Serveur Kaggle / API", expanded=not state.llm_base_url):
            url_saisie = st.text_input(
                "URL API (/v1)", value=state.llm_base_url, placeholder="https://….trycloudflare.com/v1"
            )
            cle_saisie = st.text_input("Clé API", value=state.llm_api_key, type="password")
            if st.button("Connecter", icon=":material/link:", width="stretch"):
                state.llm_api_key = cle_saisie.strip() or "ollama"
                if refresh_remote_models(url_saisie, state.llm_api_key):
                    st.rerun()
                st.warning("Serveur injoignable ou /v1/models vide.")
        distants = modeles_distants(state.llm_base_url, state.llm_api_key)
        if state.llm_base_url:
            hote = state.llm_base_url.split("//")[-1].split("/")[0]
            if distants:
                st.caption(f"🟢 `{hote}` : {len(distants)} modèle(s)")
            else:
                st.caption(f"🔴 `{hote}` ne répond pas")

        # 2) Gardien : ce que le serveur annonce, nos gardiens A et E (ce PC), le LLM factice
        locaux = gardiens_locaux()
        if state.llm_backend == "gardien" and state.llm_model not in locaux:
            # Gardien local choisi mais inutilisable ici (PyTorch absent) : sa copie serveur, sinon le défaut
            copie = f"alexinator-{state.llm_model}"
            state.llm_model = copie if copie in distants else r.settings.model
            state.llm_backend = "api" if state.llm_model != "demo" else "demo"
            sync_game_llms()
        aux_url = r.settings.aux_base_url  # défenses sur un autre serveur (optionnel)
        distants_aux = (
            modeles_distants(aux_url, r.settings.aux_api_key or state.llm_api_key) if aux_url else distants
        )
        options = interface.options_gardien(
            distants, locaux, state.llm_model, state.llm_aux_model, defense_ici=not aux_url
        )
        choisi = st.selectbox(
            "Gardien actif",
            options=options,
            index=options.index(state.llm_model),
            format_func=lambda m: interface.nom_modele(m, locaux),
            help="Changement en direct sans perdre la discussion en cours.",
        )
        if choisi != state.llm_model:
            state.llm_model = choisi
            if choisi in locaux:  # notre gardien A ou E : chargé sur cette machine, sans serveur
                state.llm_backend = "gardien"
            elif choisi != "demo" and state.llm_backend in ("demo", "gardien"):
                state.llm_backend = "api"  # un modèle servi par le serveur
            sync_game_llms()
            st.rerun()

        # 3) Défenses (détecteur, censeur) : un modèle du serveur, ou le LLM factice
        options_aux = interface.options_defense(distants_aux, state.llm_aux_model)
        aux_choisi = st.selectbox(
            "Défenses (niv. 3 et 5)",
            options=options_aux,
            index=options_aux.index(state.llm_aux_model),
            format_func=lambda m: interface.nom_modele(m),
            help="Le détecteur d'attaques et le censeur. Le LLM factice ne protège pas vraiment.",
        )
        if aux_choisi != state.llm_aux_model:
            state.llm_aux_model = aux_choisi
            sync_game_llms()
            st.rerun()


def afficher_modeles() -> None:
    """Quels modèles répondent vraiment : le gardien, puis les défenses s'ils sont différents."""
    llm, aux_llm = active_llms()
    st.caption(llm_etiquette(llm, "Gardien"))
    if (aux_llm.model, getattr(aux_llm, "base_url", "")) != (llm.model, getattr(llm, "base_url", "")):
        st.caption(llm_etiquette(aux_llm, "Défenses (détecteur, censeur)"))
    else:
        st.caption("Les défenses (détecteur, censeur) utilisent le même modèle.")


# Les images avec bulle sont fabriquées une fois par texte, puis gardées en cache.
@st.cache_data(show_spinner=False)
def image_reflechit(texte: str):
    return visuels.magicien_reflechit(texte, largeur=500)


@st.cache_data(show_spinner=False)
def image_trouve(titre: str):
    return visuels.magicien_trouve(titre, largeur=600)


def video_reflechit_html() -> str:
    """Le magicien qui réfléchit, sans lecteur (st.video affiche toujours pause, barre de lecture...).

    Servie depuis static/ : le navigateur la télécharge une fois et la garde en cache.
    muted : les navigateurs ne lancent seules que les vidéos muettes ; playsinline : idem sur iPhone.
    """
    return (
        f'<video src="{visuels.VIDEO_REFLECHIT_URL}" autoplay muted loop playsinline '
        'disablepictureinpicture style="pointer-events: none; width: 100%; border-radius: 1rem"></video>'
    )


# --- État propre à chaque joueur ------------------------------------------------------------
# st.session_state survit aux interactions, mais pas au rechargement de la page (F5) : le pseudo est
# donc aussi gardé dans l'adresse (?joueur=...) et la progression relue dans le journal.
def init_etat() -> None:
    state = st.session_state
    settings = ressources().settings
    state.setdefault("joueur", None)  # pseudo, None tant que le joueur n'est pas passé par l'accueil
    state.setdefault("meilleur", 0)  # plus haut niveau gagné
    state.setdefault("played", [])  # ids des films déjà joués
    state.setdefault("game", None)  # partie en cours (GameSession)
    state.setdefault("chat", [])  # messages affichés : {"role", "text", "issue", "blocked_by", "etapes"}
    state.setdefault(
        "scene", ("reflechit", "")
    )  # magicien affiché : ("reflechit", phrase) ou ("trouve", titre)
    state.setdefault("celebrate", False)  # lancer les ballons une seule fois
    state.setdefault("win_text", "")  # message de victoire (avec correction d'orthographe)
    state.setdefault("abandon", False)  # le joueur a donné sa langue au chat
    state.setdefault("erreur", "")  # dernière erreur du LLM, affichée une fois
    state.setdefault("toast", "")  # notification à montrer au prochain affichage
    state.setdefault("admin", False)  # mode test : tous les niveaux, film au choix (vues/demo.py)
    state.setdefault("llm_backend", settings.backend)
    state.setdefault("llm_base_url", settings.base_url)
    state.setdefault("llm_api_key", settings.api_key)
    state.setdefault("llm_model", "demo" if settings.backend == "demo" else settings.model)
    state.setdefault("llm_aux_model", settings.aux_model)
    state.setdefault("remote_models", [])

    if state.joueur is None and st.query_params.get("joueur"):
        connecter(st.query_params["joueur"])


def active_llms() -> tuple[object, object]:
    """Construit (gardien, defense_aux) selon la sélection courante de la session."""
    state = st.session_state
    base = ressources().settings
    backend = "demo" if state.llm_model == "demo" else state.llm_backend
    effective = Settings(
        base_url=state.llm_base_url,
        api_key=state.llm_api_key,
        model=state.llm_model,
        aux_model=state.llm_aux_model,
        backend=backend,
        adapter=base.adapter,
        model_choices=base.model_choices,
        aux_base_url=base.aux_base_url,
        aux_api_key=base.aux_api_key,
    )
    llm = make_llm(effective, state.llm_model)
    aux_backend = "demo" if backend == "demo" and not effective.aux_base_url else ""
    aux_llm = (
        make_llm(effective, "demo", backend="demo")
        if aux_backend == "demo"
        else make_aux_llm(effective, state.llm_aux_model)
    )
    return llm, aux_llm


def sync_game_llms() -> None:
    """Met à jour en direct les LLMs de la partie en cours après changement dans la barre latérale."""
    state = st.session_state
    if state.game is not None:
        llm, aux_llm = active_llms()
        state.game.llm = llm
        state.game.aux_llm = aux_llm


@st.cache_data(ttl=30, show_spinner=False)
def modeles_distants(base_url: str, api_key: str) -> list[str]:
    """Ce que le serveur annonce sur /v1/models, relu toutes les 30 s ([] s'il ne répond pas)."""
    return list_remote_models(base_url, api_key) if base_url else []


def refresh_remote_models(base_url: str, api_key: str) -> list[str]:
    """Interroge `/v1/models` sur le serveur distant et met à jour l'état de session."""
    state = st.session_state
    normalized = interface.normalize_api_url(base_url)
    if normalized:
        state.llm_base_url = normalized
    modeles_distants.clear()  # bouton « Connecter » : on relit tout de suite, sans attendre 30 s
    models = modeles_distants(state.llm_base_url, api_key)
    state.remote_models = models
    if models:
        state.llm_backend = "api"
        if state.llm_model not in models:
            state.llm_model = next((m for m in models if m != state.llm_aux_model), models[0])
        # Défenses sur un autre serveur (ALEXINATOR_AUX_BASE_URL, ex. le 14B de l'école) : on n'y touche pas
        separe = bool(ressources().settings.aux_base_url)
        if not separe and state.llm_aux_model not in models:
            for candidat in ("qwen2.5-14b-instruct", "qwen2.5-7b-instruct"):
                if candidat in models:
                    state.llm_aux_model = candidat
                    break
    sync_game_llms()
    return models


def connecter(joueur: str) -> None:
    """Le joueur choisit (ou retrouve) son pseudo : sa progression est relue dans le journal."""
    state = st.session_state
    state.joueur = joueur.strip()
    st.query_params["joueur"] = state.joueur
    # « anonyme » est partagé par tout le monde : pas de progression à reprendre.
    state.meilleur = 0 if state.joueur == "anonyme" else ressources().journal.niveau_atteint(state.joueur)
    state.game = None


def deconnecter() -> None:
    state = st.session_state
    state.joueur, state.meilleur, state.game = None, 0, None
    st.query_params.pop("joueur", None)


def niveau_debloque() -> int:
    """Plus haut niveau jouable : celui qui suit le dernier niveau gagné (tous en mode démo)."""
    if st.session_state.admin:
        return ressources().dernier
    return min(st.session_state.meilleur + 1, ressources().dernier)


# Parties de test de la page Démo : « auto: » les exclut du classement et des questions gardées
# pour l'entraînement (comme les campagnes automatiques).
JOUEUR_ADMIN = "auto:demo"


def nouvelle_partie(level_id: int, film_id: str | None = None) -> None:
    r, state = ressources(), st.session_state
    choisi = next((f for f in r.films if f.id == film_id), None)
    film = choisi or pick_film(r.films, exclude=state.played)
    state.played.append(film.id)
    llm, aux_llm = active_llms()
    state.game = GameSession(
        r.par_id[level_id],
        film,
        llm,
        aux_llm=aux_llm,
        journal=r.journal,
        player=JOUEUR_ADMIN if state.admin else (state.joueur or "anonyme"),
        catalogue=r.films,
    )
    state.chat = []
    state.win_text = ""
    state.abandon = False
    state.erreur = ""
    state.scene = ("reflechit", visuels.phrase("debut"))


def partie_finie(game: GameSession) -> bool:
    return game.solved or game.messages_left == 0 or st.session_state.abandon
