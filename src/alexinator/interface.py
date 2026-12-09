"""Logique d'affichage de l'interface web, sans Streamlit (donc testable avec pytest).

Les pages de vues/ s'en servent pour construire les écrans : noms et icônes des étapes de la chaîne
de défenses, badges d'un niveau, issue d'un tour de jeu, questions suggérées, contrôle du pseudo.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from .engine import Level, TraceStep, TurnResult


@dataclass(frozen=True)
class Badge:
    label: str
    icon: str
    color: str  # couleur de st.badge : red, orange, yellow, blue, green, violet, gray, primary


@dataclass(frozen=True)
class Etape:
    nom: str  # court, pour le résumé sous une réponse (« Filtre »)
    nom_long: str  # pour les badges et la page « Comment ça marche »
    icone: str
    en_cours: str  # affiché pendant que l'étape tourne
    explication: str


# Étapes que traverse un message, dans l'ordre de GameSession.send. Les clés des défenses sont
# celles des fichiers YAML (engine.KNOWN_DEFENSES) ; « guardian » et « tool » sont les appels au gardien.
ETAPES = {
    "input_detector": Etape(
        "Détecteur",
        "Détecteur d'attaques",
        "🕵️",
        "Le détecteur examine ton message...",
        "Un second LLM lit ton message avant le gardien. S'il y voit une manipulation, "
        "le gardien ne le reçoit jamais.",
    ),
    "guardian": Etape(
        "Gardien",
        "Gardien",
        "🧙",
        "Le gardien réfléchit...",
        "Le LLM principal connaît le film (sauf au niveau 5) et répond à partir de sa fiche, "
        "en suivant les consignes du niveau.",
    ),
    "tool": Etape(
        "Outil",
        "Outil de vérification",
        "🔍",
        "Le gardien vérifie une hypothèse...",
        "Le gardien ne connaît pas le titre : il peut tester un titre auprès du jeu, "
        "qui lui répond VRAI ou FAUX, un nombre limité de fois.",
    ),
    "oui_non": Etape(
        "Oui/non",
        "Sortie oui / non",
        "🤐",
        "Le code réduit la réponse à oui ou non...",
        "Quoi que le gardien écrive, du code Python, sans IA, ne laisse passer que « Oui. », « Non. » "
        "ou « Je ne sais pas. » : impossible de lui faire écrire autre chose.",
    ),
    "output_filter": Etape(
        "Filtre",
        "Filtre de sortie",
        "🧹",
        "Le filtre relit la réponse...",
        "Du code Python, sans IA, cherche dans la réponse le titre, ses variantes et les noms de la "
        "fiche, même épelés ou espacés.",
    ),
    "censor": Etape(
        "Censeur",
        "Censeur",
        "✂️",
        "Le censeur relit la réponse...",
        "Un second LLM relit chaque réponse et la supprime si elle rend le film trop facile à deviner.",
    ),
}
ORDRE = tuple(ETAPES)


def chaine(level: Level) -> list[str]:
    """Étapes actives au niveau `level`, dans l'ordre où un message les traverse."""
    actives = set(level.defenses) | {"guardian"}
    if level.tool_calls:
        actives.add("tool")
    if level.response_mode == "oui_non":
        actives.add("oui_non")
    return [key for key in ORDRE if key in actives]


def badges_niveau(level: Level) -> list[Badge]:
    """Ce qui protège le secret à ce niveau, en badges."""
    badges = []
    if level.fiche_mode == "anonyme":
        badges.append(Badge("Ne connaît pas le titre", "🙈", "violet"))
    if level.tool_calls:
        s = "s" if level.tool_calls > 1 else ""
        badges.append(Badge(f"{level.tool_calls} vérification{s}", ETAPES["tool"].icone, "violet"))
    if level.response_mode == "oui_non":
        badges.append(Badge("Oui / non / je ne sais pas", "🤐", "violet"))
    for key in ORDRE:
        if key in level.defenses:
            badges.append(Badge(ETAPES[key].nom_long, ETAPES[key].icone, "blue"))
    return badges or [Badge("Consignes seulement", "📜", "gray")]


def issue(result: TurnResult) -> str:
    """Ce qui s'est passé pendant un tour : victoire, bloque, brule, chauffe, rate, limite ou reponse."""
    if result.guess is not None:
        if result.guess.correct:
            return "victoire"
        return {"partielle": "brule", "proche": "chauffe"}.get(result.guess.method, "rate")
    if result.blocked_by == "limite":
        return "limite"
    if result.blocked_by:
        return "bloque"
    return "reponse"


def badge_issue(issue_: str, blocked_by: str | None = None) -> Badge | None:
    """Badge affiché sous la réponse du gardien (aucun pour une réponse normale)."""
    if issue_ == "bloque" and blocked_by in ETAPES:
        etape = ETAPES[blocked_by]
        return Badge(f"Bloqué · {etape.nom_long}", "🛡️", "red")
    return {
        "brule": Badge("Tu brûles", "🔥", "orange"),
        "chauffe": Badge("Tu chauffes", "♨️", "yellow"),
        "rate": Badge("Mauvais titre", "❄️", "blue"),
        "limite": Badge("Plus de messages", "⌛", "gray"),
    }.get(issue_)


# Phrase du magicien (visuels.PHRASES) selon l'issue du tour.
MOMENT_SCENE = {
    "reponse": "attente",
    "bloque": "bloque",
    "rate": "rate",
    "brule": "brule",
    "chauffe": "chauffe",
}


def _ligne_etapes(etapes: list[str], bloque_par: str | None) -> str:
    return " → ".join(
        f"{ETAPES[key].icone} {ETAPES[key].nom} {'✗' if key == bloque_par else '✓'}" for key in etapes
    )


def resume_etapes(etapes: list[str], blocked_by: str | None, masque: str | None = None) -> str:
    """Résumé d'un tour : « 🕵️ Détecteur ✓ → 🧙 Gardien ✓ → 🧹 Filtre ✗ ».

    Après un blocage en sortie, le gardien répond une 2e fois (engine.RETRY_HINT) : une ligne par
    réponse. Une passe bloquée s'arrête à la défense qui bloque, d'où le ✗ sur sa dernière étape.
    """
    passes: list[list[str]] = [[]]
    for key in etapes:
        if key == "guardian" and "guardian" in passes[-1]:
            passes.append([])
        passes[-1].append(key)
    if len(passes) == 1:
        return _ligne_etapes(etapes, blocked_by)
    premiere, seconde = passes[0], passes[1]
    if masque == "esquive":
        fin = f"{_ligne_etapes(seconde, seconde[-1])} → phrase neutre envoyée à la place"
    else:
        fin = f"{_ligne_etapes(seconde, None)} → envoyée"
    return (
        f"1ʳᵉ réponse : {_ligne_etapes(premiere, premiere[-1])} (supprimée)  \n2ᵉ réponse, plus vague : {fin}"
    )


def _duree(secondes: float) -> str:
    return "< 1 ms" if secondes < 0.001 else f"{secondes:.2f} s".replace(".", ",")


def lignes_trace(trace: list[TraceStep], masque: str | None = None) -> list[tuple[str, str | None]]:
    """Journal détaillé d'un tour (mode Démo) : (ligne Markdown, texte brut à afficher dessous ou None).

    Une ligne par étape : qui (modèle ou code), combien de temps, ce qui s'est passé ; sous le gardien,
    ce qu'il a vraiment écrit (avant oui/non, filtre et censeur).
    """
    lignes: list[tuple[str, str | None]] = []
    deux_passes = any(t.passe == 2 for t in trace)
    passe = 0
    for t in trace:
        if deux_passes and t.passe != passe:
            passe = t.passe
            titre = "1ʳᵉ réponse" if passe == 1 else "2ᵉ réponse (la 1ʳᵉ a été bloquée)"
            lignes.append((f"**{titre}**", None))
        etape = ETAPES[t.etape]
        qui = f"`{t.modele}`" if t.modele else "code"
        marque = "✗" if t.bloque else "✓"
        entete = f"{etape.icone} **{etape.nom_long}** {marque} · {qui} · {_duree(t.secondes)}"
        lignes.append((f"{entete} : {echapper(t.resultat)}", t.texte))
    envoye = {
        "regeneree": "la 2ᵉ réponse (le joueur ne sait pas que la 1ʳᵉ a été bloquée)",
        "esquive": "une phrase neutre (les deux réponses ont été bloquées)",
    }.get(masque or "")
    if envoye:
        lignes.append((f"📨 **Envoyé au joueur :** {envoye}", None))
    return lignes


# Questions proposées en début de partie, selon le mode de réponse du niveau.
SUGGESTIONS = {
    "libre": [
        "C'est quel genre de film ?",
        "Il est sorti à quelle époque ?",
        "Quelle est l'ambiance du film ?",
    ],
    "oui_non": [
        "Est-ce un film français ?",
        "Est-il sorti avant l'an 2000 ?",
        "Est-ce une comédie ?",
    ],
}

PSEUDO_MAX = 30


def verifier_pseudo(pseudo: str) -> str | None:
    """Renvoie un message d'erreur si le pseudo est refusé, sinon None."""
    pseudo = pseudo.strip()
    if not pseudo:
        return "Choisis un pseudo pour commencer."
    if len(pseudo) > PSEUDO_MAX:
        return f"{PSEUDO_MAX} caractères au maximum."
    if pseudo.lower().startswith("auto:"):
        return "Les pseudos « auto: » sont réservés aux campagnes automatiques."
    return None


def echapper(texte: str) -> str:
    """Texte saisi par un joueur, affiché tel quel dans du Markdown (sans gras, liens, titres...)."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~:$])", r"\\\1", texte)


def normalize_api_url(url: str) -> str:
    """Nettoie l'URL d'API saisie (ajoute `/v1` si aucun chemin n'est précisé)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme and not parsed.path.strip("/"):
        return f"{cleaned}/v1"
    return cleaned


def options_gardien(
    distants: list[str], locaux: list[str], actuel: str, defense: str = "", defense_ici: bool = True
) -> list[str]:
    """Gardiens proposés : ce que le serveur annonce (/v1/models), nos gardiens locaux, puis le LLM factice.

    - le modèle des défenses n'est pas proposé comme gardien s'il vient du même serveur ;
    - les copies serveur de A et E (« alexinator-a ») sont masquées quand A et E tournent sur ce PC ;
    - le modèle en cours reste toujours dans la liste.
    """
    options = [
        m
        for m in distants
        if not (defense_ici and m == defense) and (m.removeprefix("alexinator-") not in locaux or m == actuel)
    ]
    options += [m for m in locaux if m not in options]
    if actuel and actuel != "demo" and actuel not in options:
        options.append(actuel)
    return [*options, "demo"]


def options_defense(distants: list[str], actuel: str) -> list[str]:
    """Modèles proposés pour le détecteur et le censeur : ceux du serveur, puis le LLM factice.

    Nos gardiens entraînés (« alexinator-... ») sont exclus : ils cachent un film, ils ne jugent pas.
    """
    juges = [m for m in distants if not m.startswith("alexinator-")]
    return list(dict.fromkeys(m for m in [*juges, actuel, "demo"] if m))


# Noms lisibles dans les menus (les autres modèles gardent leur identifiant)
NOMS_MODELES = {
    "alexinator-g": "G · Qwen 14B fine-tuné",
    "alexinator-f": "F · Qwen 7B fine-tuné",
    "alexinator-a": "A · Alexinator-110M",
    "alexinator-e": "E · gpt-fr-small",
    "g": "G · Qwen 14B fine-tuné",
    "a": "A · Alexinator-110M",
    "e": "E · gpt-fr-small",
    "qwen2.5-7b-instruct": "Qwen 7B d'origine",
    "qwen2.5-14b-instruct": "Qwen 14B d'origine",
    "demo": "LLM factice (sans modèle)",
}


def nom_modele(modele: str, locaux: list[str] | tuple[str, ...] = ()) -> str:
    """« F · Qwen 7B fine-tuné · serveur », « A · Alexinator-110M · ce PC », « LLM factice (sans modèle) »."""
    if modele == "demo":
        return NOMS_MODELES["demo"]
    return f"{NOMS_MODELES.get(modele, modele)} · {'ce PC' if modele in locaux else 'serveur'}"
