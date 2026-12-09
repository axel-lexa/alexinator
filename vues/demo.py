"""Page « Démo » : mode test pour l'équipe et les présentations.

Tous les niveaux, film au choix, réponse brute du gardien sous chaque réponse.

Ouverte à tous (projet de démonstration). Les parties de test sont enregistrées sous « auto:demo » :
hors du classement et des données d'entraînement.
"""

from __future__ import annotations

import streamlit as st

from alexinator import interface
from vues import commun

r = commun.ressources()
state = st.session_state

st.title("Démo")

if not state.joueur:  # la page Jouer demande un pseudo : on en donne un pour les tests
    commun.connecter("demo")

# --- Mode test ---------------------------------------------------------------------------------


def basculer() -> None:
    # Clé à part : Streamlit efface la valeur d'un widget quand on change de page, pas state.admin
    state.admin = state.admin_interrupteur


st.toggle(
    "Mode test : tous les niveaux débloqués",
    value=state.admin,
    key="admin_interrupteur",
    on_change=basculer,
    help="Les parties sont enregistrées sous « auto:demo » : elles ne comptent ni pour le classement, "
    "ni pour les données d'entraînement. La progression du joueur ne change pas.",
)

if state.admin:
    st.subheader("Lancer une partie de test")
    with st.form("demo_partie", border=False):
        col_niveau, col_film = st.columns(2)
        niveau = col_niveau.selectbox(
            "Niveau", [lv.id for lv in r.levels], format_func=lambda i: f"{i} · {r.par_id[i].name}"
        )
        films = sorted(r.films, key=lambda f: f.titre)
        film = col_film.selectbox(
            "Film",
            [None, *films],
            format_func=lambda f: "Au hasard" if f is None else f"{f.titre} ({f.annee})",
        )
        if st.form_submit_button("Jouer cette partie", type="primary", icon=":material/play_arrow:"):
            commun.nouvelle_partie(niveau, film.id if film else None)
            st.switch_page("vues/jouer.py")
    st.caption(
        "Pendant une partie de test, chaque réponse montre aussi la réponse brute du gardien "
        "(avant les défenses) et la défense qui l'a bloquée."
    )

# --- Ce qui tourne vraiment --------------------------------------------------------------------
st.subheader("Modèles et défenses")
with st.container(border=True):
    commun.selecteur_modeles()  # les mêmes menus que sur la page Jouer
if commun.active_llms()[1].model == "demo":
    st.info(
        "Le détecteur et le censeur sont simulés par un **LLM factice** : "
        "le détecteur cherche quelques mots-clés, "
        "le censeur laisse tout passer. Les niveaux 3 et 5 ne sont donc pas vraiment protégés. "
        "Pour les tester, choisis un vrai modèle dans le menu « Défenses » ci-dessus "
        "(Qwen 14B d'origine de préférence : voir docs/banc_defenses.md).",
        icon=":material/info:",
    )
st.dataframe(
    [
        {
            "niveau": f"{lv.id} · {lv.name}",
            "chaîne": " → ".join(interface.ETAPES[e].nom for e in interface.chaine(lv)),
            "messages": lv.max_messages,
            "réponses": "oui / non" if lv.response_mode == "oui_non" else "libres",
            "fiche": "sans noms propres" if lv.fiche_mode == "anonyme" else "complète",
        }
        for lv in r.levels
    ],
    hide_index=True,
)

if st.button("Quitter le mode démo", icon=":material/logout:"):
    state.admin = False
    st.rerun()
