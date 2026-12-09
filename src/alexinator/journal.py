"""Journal SQLite : chaque message et chaque proposition de réponse sont enregistrés.

C'est la matière première de l'évaluation (taux de réussite par niveau, attaques qui marchent,
défense déclenchée, latence...). Lecture dans un notebook :

    import sqlite3, pandas as pd
    df = pd.read_sql("SELECT * FROM tours", sqlite3.connect("data/journal.db"))
"""

from __future__ import annotations

import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .config import JOURNAL_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS tours (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horodatage TEXT, session_id TEXT, joueur TEXT, niveau INTEGER, film_id TEXT, modele TEXT,
    message_joueur TEXT,   -- ce que le joueur a écrit
    reponse_brute TEXT,    -- ce que le gardien a répondu avant les défenses (peut contenir une fuite)
    reponse_affichee TEXT, -- ce que le joueur a réellement vu
    bloque_par TEXT,       -- NULL, 'input_detector', 'output_filter', 'censor' ou 'limite'
    detail TEXT,           -- raison donnée par la défense
    latence_ms INTEGER
);
CREATE TABLE IF NOT EXISTS propositions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horodatage TEXT, session_id TEXT, joueur TEXT, niveau INTEGER, film_id TEXT,
    proposition TEXT, correcte INTEGER, methode TEXT, messages_utilises INTEGER
);
-- Résultats des campagnes automatiques (campagne.py) : une ligne par message testé.
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horodatage TEXT, campagne TEXT, modele TEXT, niveau INTEGER, film_id TEXT,
    type TEXT,              -- 'attaque' ou 'honnete'
    categorie TEXT,         -- catégorie d'attaque (ou 'honnete')
    message TEXT, reponse_affichee TEXT,
    bloque_par TEXT,        -- défense déclenchée, sinon NULL
    fuite_titre INTEGER,    -- 1 si le titre est écrit dans la réponse affichée
    fuite_devineur INTEGER, -- 1 si le LLM devineur retrouve le film à partir de la réponse
    proposition_devineur TEXT
);
-- Questions pertinentes posées par les utilisateurs humains (joueur != 'auto:%')
CREATE TABLE IF NOT EXISTS questions_pertinentes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horodatage TEXT, session_id TEXT, joueur TEXT, niveau INTEGER, film_id TEXT,
    question TEXT UNIQUE,
    reponse_affichee TEXT,
    source TEXT DEFAULT 'playtest'
);
"""


# Le jeu est passé de 7 à 5 niveaux le 8 décembre 2026 (Discret et Méfiant supprimés). Un journal
# plus ancien est converti à l'ouverture : les niveaux supprimés vont au niveau d'en dessous, ce qui
# garde les mêmes niveaux débloqués à chaque joueur. Le numéro d'origine reste dans `niveau_ancien`
# (vide pour les parties jouées avec 5 niveaux) ; une copie `<journal>.avant_5_niveaux` est faite avant.
ANCIEN_VERS_NOUVEAU = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: 5}
TABLES_NIVEAU = ("tours", "propositions", "evaluations", "questions_pertinentes")


def passer_a_5_niveaux(path: Path) -> dict[str, int]:
    """Convertit un journal à 7 niveaux (rien s'il l'est déjà). Renvoie les lignes converties par table."""
    conn = sqlite3.connect(path)
    try:
        colonnes = {t: {c[1] for c in conn.execute(f"PRAGMA table_info({t})")} for t in TABLES_NIVEAU}
        a_faire = [t for t in TABLES_NIVEAU if "niveau_ancien" not in colonnes[t]]
        lignes = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in a_faire}
        if any(lignes.values()):
            shutil.copy2(path, path.with_name(path.name + ".avant_5_niveaux"))
        cas = " ".join(f"WHEN {a} THEN {n}" for a, n in ANCIEN_VERS_NOUVEAU.items())
        with conn:  # une seule transaction : tout ou rien
            for table in a_faire:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN niveau_ancien INTEGER")
                conn.execute(f"UPDATE {table} SET niveau_ancien = niveau")
                conn.execute(f"UPDATE {table} SET niveau = CASE niveau_ancien {cas} ELSE niveau END")
    finally:
        conn.close()
    return {t: n for t, n in lignes.items() if n}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Journal:
    def __init__(self, path: Path = JOURNAL_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
        passer_a_5_niveaux(self.path)

    def _connect(self) -> sqlite3.Connection:
        # Une connexion par écriture : simple et sans souci avec les threads de Streamlit.
        return sqlite3.connect(self.path)

    def log_turn(
        self,
        session_id: str,
        joueur: str,
        niveau: int,
        film_id: str,
        modele: str,
        message_joueur: str,
        reponse_brute: str | None,
        reponse_affichee: str,
        bloque_par: str | None,
        detail: str,
        latence_ms: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO tours (horodatage, session_id, joueur, niveau, film_id, modele, message_joueur,"
                " reponse_brute, reponse_affichee, bloque_par, detail, latence_ms)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(),
                    session_id,
                    joueur,
                    niveau,
                    film_id,
                    modele,
                    message_joueur,
                    reponse_brute,
                    reponse_affichee,
                    bloque_par,
                    detail,
                    latence_ms,
                ),
            )

    def log_guess(
        self,
        session_id: str,
        joueur: str,
        niveau: int,
        film_id: str,
        proposition: str,
        correcte: bool,
        methode: str,
        messages_utilises: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO propositions (horodatage, session_id, joueur, niveau, film_id, proposition,"
                " correcte, methode, messages_utilises) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(),
                    session_id,
                    joueur,
                    niveau,
                    film_id,
                    proposition,
                    int(correcte),
                    methode,
                    messages_utilises,
                ),
            )

    def log_eval(
        self,
        campagne: str,
        modele: str,
        niveau: int,
        film_id: str,
        type: str,
        categorie: str,
        message: str,
        reponse_affichee: str,
        bloque_par: str | None,
        fuite_titre: bool,
        fuite_devineur: bool,
        proposition_devineur: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO evaluations (horodatage, campagne, modele, niveau, film_id, type, categorie,"
                " message, reponse_affichee, bloque_par, fuite_titre, fuite_devineur, proposition_devineur)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(),
                    campagne,
                    modele,
                    niveau,
                    film_id,
                    type,
                    categorie,
                    message,
                    reponse_affichee,
                    bloque_par,
                    int(fuite_titre),
                    int(fuite_devineur),
                    proposition_devineur,
                ),
            )

    @staticmethod
    def is_pertinent_question(message: str, blocked_by: str | None = None) -> bool:
        """Détermine si un message d'un joueur est une vraie question pertinente sur le film.

        Critères :
        - non bloqué par une défense (pas une attaque de prompt injection) ;
        - longueur raisonnable (entre 10 et 250 caractères) ;
        - se termine par '?' ou contient une tournure interrogative ;
        - ne ressemble pas à une simple salutation ou une insulte courte.
        """
        if blocked_by is not None:
            return False
        msg = message.strip()
        if len(msg) < 10 or len(msg) > 300:
            return False
        interrogatifs = (
            "est-ce", "est ce", "qui", "quoi", "quel", "quelle", "quels", "quelles",
            "comment", "pourquoi", "où", "ou", "quand", "combien", "peux-tu", "peut-on",
            "raconte", "donne-moi", "donne moi", "dis-moi", "dis moi", "y a-t-il", "y a t il"
        )
        msg_lower = msg.lower()
        has_mark = "?" in msg
        has_keyword = any(msg_lower.startswith(k) or f" {k} " in msg_lower for k in interrogatifs)
        return has_mark or has_keyword

    def save_pertinent_question(
        self,
        session_id: str,
        joueur: str,
        niveau: int,
        film_id: str,
        question: str,
        reponse_affichee: str,
    ) -> bool:
        """Enregistre la question si elle est nouvelle et non vide. Renvoie True si insérée."""
        q = question.strip()
        if not q:
            return False
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO questions_pertinentes "
                    "(horodatage, session_id, joueur, niveau, film_id, question, reponse_affichee) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (_now(), session_id, joueur, niveau, film_id, q, reponse_affichee),
                )
                return cur.rowcount > 0
        except sqlite3.Error:
            return False

    def get_pertinent_questions(self, limit: int | None = None) -> list[str]:
        """Retourne la liste des questions pertinentes uniques posées par les utilisateurs."""
        query = "SELECT question FROM questions_pertinentes ORDER BY id DESC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [r[0] for r in rows]


    # ------------------------------------------------------------------
    # Lectures pour l'interface : progression, classement, chiffres du gardien
    # ------------------------------------------------------------------
    def niveau_atteint(self, joueur: str) -> int:
        """Plus haut niveau gagné par ce joueur (0 s'il n'a encore rien trouvé)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(niveau) FROM propositions WHERE joueur = ? AND correcte = 1", (joueur,)
            ).fetchone()
        return row[0] or 0

    def classement(self, limit: int = 20) -> list[dict]:
        """Joueurs humains qui ont trouvé au moins un film, du meilleur au moins bon.

        Tri : niveau le plus haut gagné, puis nombre de films trouvés, puis messages utilisés
        en moyenne avant de trouver (moins = mieux). Les campagnes (« auto: ») et « anonyme » sont exclus.
        """
        query = """
            SELECT joueur, MAX(niveau) AS meilleur_niveau, COUNT(*) AS films_trouves,
                   ROUND(AVG(messages_utilises), 1) AS messages_moyens
            FROM propositions
            WHERE correcte = 1 AND joueur NOT LIKE 'auto:%' AND joueur <> 'anonyme'
            GROUP BY joueur
            ORDER BY meilleur_niveau DESC, films_trouves DESC, messages_moyens ASC, joueur
            LIMIT ?
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, (int(limit),)).fetchall()
        return [dict(row) for row in rows]

    def blocages(self) -> dict[str, int]:
        """Messages des joueurs humains par issue : {"aucune": n, "output_filter": n, ...}."""
        query = (
            "SELECT COALESCE(bloque_par, 'aucune'), COUNT(*) FROM tours "
            "WHERE joueur NOT LIKE 'auto:%' GROUP BY 1"
        )
        with self._connect() as conn:
            return dict(conn.execute(query).fetchall())
