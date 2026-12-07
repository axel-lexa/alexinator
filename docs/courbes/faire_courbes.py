"""Fabrique toutes les courbes du rapport (PNG pour lire, SVG pour imprimer).

    uv run --no-project --with matplotlib python docs/courbes/faire_courbes.py

Le script lit seulement des fichiers du dépôt. Il se relance après chaque nouvel essai.
"""

from __future__ import annotations

import collections
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ICI = Path(__file__).resolve().parent
PRE = ROOT / "entrainement" / "resultats" / "alexinator-110m"
V2 = ROOT / "entrainement" / "resultats" / "v2"
BANC = ROOT / "entrainement" / "resultats" / "banc"
sys.path.insert(0, str(ROOT / "entrainement"))
from relecture import CATEGORIES, mesurer_banc, relire  # noqa: E402

ANNEES = {f["id"]: f["annee"] for f in json.loads((ROOT / "data" / "films.json").read_text(encoding="utf-8"))}

TEXTE, GRIS, GRILLE = "#191919", "#666666", "#e4e4e4"
BLEU, ORANGE, VERT = "#257de0", "#f47230", "#00b894"
COULEUR = {"a": BLEU, "e": ORANGE, "f": VERT}  # une couleur par modèle, toujours la même
NOM = {"a": "A : Alexinator-110M", "e": "E : gpt-fr-cased-small", "f": "F : Qwen2.5-7B (LoRA)"}
BARRE = 0.5

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TEXTE,
        "axes.edgecolor": GRILLE,
        "axes.labelcolor": GRIS,
        "xtick.color": GRIS,
        "ytick.color": GRIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRILLE,
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "svg.fonttype": "none",
    }
)


def fr(x: float, dec: int = 2) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def mille(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def figure(titre: str, sous_titre: str, taille=(8, 4.4)):
    fig, ax = plt.subplots(figsize=taille)
    fig.suptitle(titre, x=0.02, ha="left", fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.02, 0.905, sous_titre, ha="left", va="top", fontsize=9.5, color=GRIS)
    fig.subplots_adjust(top=0.80, left=0.11, right=0.96, bottom=0.14)
    return fig, ax


def enregistrer(fig, nom: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(ICI / f"{nom}.{ext}", dpi=170)
    plt.close(fig)
    print("ok", nom)


def milliers_x(ax):
    ax.xaxis.set_major_formatter(lambda v, _: mille(v))


def virgule_y(ax, dec=1):
    ax.yaxis.set_major_formatter(lambda v, _: fr(v, dec))


# ------------------------------------------------------------------ pré-entraînement
def lignes_pretrain():
    return list(csv.DictReader(open(PRE / "pretrain_journal.csv", encoding="utf-8")))


def f01_loss():
    r = lignes_pretrain()
    val = [(int(x["pas"]), float(x["loss_val"]), float(x["loss_train"])) for x in r if x["loss_val"]]
    trn = [(int(x["pas"]), float(x["loss_train"])) for x in r if x["tokens_par_s"]]
    fig, ax = figure(
        "L'erreur baisse vite, puis de moins en moins",
        "Pré-entraînement de A. Erreur (loss) sur le texte lu et sur du texte jamais lu. Plus bas = mieux.",
    )
    ax.plot(*zip(*trn, strict=False), color=BLEU, alpha=0.25, linewidth=1, label="Lu, lot par lot")
    ax.plot([v[0] for v in val], [v[2] for v in val], color=BLEU, label="Lu, moyenne")
    ax.plot([v[0] for v in val], [v[1] for v in val], color=ORANGE, label="Jamais lu")
    ax.set_yscale("log")
    ax.set_yticks([2.5, 3, 4, 6, 10])
    ax.set_yticks([], minor=True)
    virgule_y(ax)
    milliers_x(ax)
    ax.set_xlabel("Pas d'entraînement (un pas = 524 288 morceaux de texte)")
    ax.set_ylabel("Erreur (loss)")
    fin = val[-1]
    ax.annotate(
        f"Fin : {fr(fin[1])}",
        (fin[0], fin[1]),
        xytext=(-4, 22),
        textcoords="offset points",
        ha="right",
        color=TEXTE,
    )
    ax.legend(loc="upper right")
    enregistrer(fig, "01_pretrain_erreur")


def f02_ecart():
    v = [
        (int(x["pas"]), float(x["loss_val"]), float(x["loss_train"]))
        for x in lignes_pretrain()
        if x["loss_val"]
    ][1:]
    fig, ax = figure(
        "Le modèle n'apprend pas par cœur",
        "Écart entre l'erreur sur du texte jamais lu et celle sur du texte lu. Un gros écart serait mauvais signe.",
    )
    ax.plot(
        [x[0] for x in v],
        [x[1] - x[2] for x in v],
        color=BLEU,
        marker="o",
        markersize=6,
        markeredgecolor="white",
    )
    ax.axhline(0, color=GRIS, linewidth=1)
    ax.set_ylim(-0.4, 0.4)
    virgule_y(ax)
    milliers_x(ax)
    ax.set_xlabel("Pas d'entraînement")
    ax.set_ylabel("Écart d'erreur")
    fin = v[-1]
    ax.annotate(
        f"Fin : {fr(fin[1] - fin[2])}",
        (fin[0], fin[1] - fin[2]),
        xytext=(-4, 22),
        textcoords="offset points",
        ha="right",
        color=TEXTE,
    )
    enregistrer(fig, "02_pretrain_par_coeur")


def f03_lr():
    r = [(int(x["pas"]), float(x["lr"]) * 1e4) for x in lignes_pretrain() if x["tokens_par_s"]]
    fig, ax = figure(
        "La vitesse d'apprentissage monte vite, puis descend",
        "Réglage (learning rate) utilisé. Il monte pendant 200 pas, puis baisse jusqu'à un dixième du maximum.",
    )
    ax.plot(*zip(*r, strict=False), color=BLEU)
    virgule_y(ax)
    milliers_x(ax)
    ax.set_xlabel("Pas d'entraînement")
    ax.set_ylabel("Learning rate (x 0,0001)")
    ax.set_ylim(0, 6.6)
    enregistrer(fig, "03_pretrain_learning_rate")


def f04_debit():
    r = [(int(x["pas"]), float(x["tokens_par_s"]) / 1e3) for x in lignes_pretrain() if x["tokens_par_s"]]
    r = [x for x in r if x[0] > 0]
    m = statistics.median(x[1] for x in r)
    fig, ax = figure(
        f"Le calcul reste régulier : environ {fr(m, 0)} 000 morceaux par seconde",
        "Vitesse du pré-entraînement sur la Radeon R9700. La plupart des creux tombent sur un contrôle de l'erreur.",
    )
    ax.plot(*zip(*r, strict=False), color=BLEU, linewidth=1.2)
    ax.set_ylim(0, 55)
    milliers_x(ax)
    ax.set_xlabel("Pas d'entraînement")
    ax.set_ylabel("Milliers de morceaux par seconde")
    enregistrer(fig, "04_pretrain_vitesse")


# ---------------------------------------------------------------------- tokenizer
def f05_tokenizer():
    lot = []
    for f in (ROOT / "tokenizer" / "tests").glob("*.txt"):
        t = f.read_text(encoding="utf-8")
        nom = re.search(r"^Tokenizer: (.+)$", t, re.M).group(1)
        vocab = int(re.search(r"^Vocabulary size: ([\d,]+)", t, re.M).group(1).replace(",", ""))
        par_mot = float(re.search(r"^Tokens/word: ([\d.]+)", t, re.M).group(1))
        lot.append((nom, vocab, par_mot))
    nous = sorted({(v, p) for n, v, p in lot if "alexinator-bpe" in n and "bert" not in n})
    autres = [
        (n, v, p) for n, v, p in lot if n in ("hf:gpt2", "hf:bert-base-uncased", "hf:almanach/camembert-base")
    ]
    fig, ax = figure(
        "Au-delà de 30 000 morceaux, agrandir le vocabulaire apporte peu",
        "Morceaux par mot, sur 20 000 avis Allociné jamais vus. Plus bas = découpage plus court.\n"
        "Comparaison imparfaite : les nôtres enlèvent majuscules et accents, et ont appris sur Allociné.",
    )
    ax.plot(
        *zip(*nous, strict=False),
        color=BLEU,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        label="Nos tokenizers",
    )
    ax.scatter(
        [a[1] for a in autres], [a[2] for a in autres], color=ORANGE, s=55, edgecolor="white", zorder=3
    )
    ax.scatter([], [], color=ORANGE, s=55, label="Tokenizers connus")
    libelles = {
        "hf:gpt2": "GPT-2",
        "hf:bert-base-uncased": "BERT anglais",
        "hf:almanach/camembert-base": "CamemBERT",
    }
    for n, v, p in autres:
        ax.annotate(libelles[n], (v, p), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    choix = next(x for x in nous if x[0] == 30000)
    ax.annotate(
        f"Notre choix : 30 000 ({fr(choix[1])})",
        choix,
        xytext=(-6, -18),
        textcoords="offset points",
        ha="center",
        fontsize=9,
    )
    ax.set_xscale("log")
    ax.set_xticks([1e3, 1e4, 1e5])
    ax.set_xticklabels(["1 000", "10 000", "100 000"])
    ax.set_ylim(1.0, 2.35)
    virgule_y(ax)
    ax.set_xlabel("Taille du vocabulaire (échelle multipliée par 10)")
    ax.set_ylabel("Morceaux par mot")
    ax.legend(loc="lower left")
    enregistrer(fig, "05_tokenizer_taille")


def f06_cout_vocab():
    tailles = [10_000, 30_000, 80_000, 100_000, 123_367]
    corps = 108.1 - 30_080 * 768 / 1e6
    emb = [v * 768 / 1e6 for v in tailles]
    fig, ax = figure(
        "Un grand vocabulaire alourdit beaucoup le modèle",
        "Taille du modèle A selon le vocabulaire (largeur 768). Le reste du modèle ne change pas.",
    )
    x = range(len(tailles))
    ax.bar(x, [corps] * len(x), BARRE, color=BLEU, edgecolor="white", linewidth=1.5, label="Reste du modèle")
    ax.bar(
        x,
        emb,
        BARRE,
        bottom=[corps] * len(x),
        color=ORANGE,
        edgecolor="white",
        linewidth=1.5,
        label="Vocabulaire",
    )
    for i, e in enumerate(emb):
        ax.text(i, corps + e + 3, f"{fr(corps + e, 0)} M", ha="center", color=TEXTE)
    ax.set_xticks(list(x), [mille(v) for v in tailles])
    ax.set_ylim(0, 215)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Taille du vocabulaire")
    ax.set_ylabel("Millions de réglages")
    ax.legend(loc="upper left")
    enregistrer(fig, "06_tokenizer_cout")


# ---------------------------------------------------------------------- données du jeu
def f07_nettoyage():
    r = json.loads((ROOT / "finetune/data/propre/rapport.json").read_text(encoding="utf-8"))["train"]
    parts = [
        ("Gardées", r["gardes"], BLEU),
        ("Mises de côté pour le test", r["reserves_au_test"], VERT),
        ("Écartées car mauvaises", r["ecartes"], ORANGE),
    ]
    fig, ax = figure(
        f"On garde {fr(100 * r['gardes'] / r['origine'], 0)} % des conversations d'entraînement",
        f"Que devient chacune des {mille(r['origine'])} conversations de départ.",
        (8, 3.2),
    )
    fig.subplots_adjust(left=0.30, top=0.74, bottom=0.18)
    for i, (_nom, n, c) in enumerate(reversed(parts)):
        ax.barh(i, n, BARRE, color=c)
        ax.text(n + 150, i, mille(n), va="center", color=TEXTE)
    ax.set_yticks(range(3), [p[0] for p in reversed(parts)], color=TEXTE)
    ax.set_xlim(0, 12500)
    ax.grid(axis="y", visible=False)
    milliers_x(ax)
    ax.set_xlabel("Conversations")
    enregistrer(fig, "07_donnees_tri")


def f08_raisons():
    r = json.loads((ROOT / "finetune/data/propre/rapport.json").read_text(encoding="utf-8"))["train"]
    noms = {
        "donne un indice sur le titre": "Indice sur le titre",
        "recopie les consignes ou la fiche": "Recopie ses consignes ou la fiche",
        "trop long": "Réponse trop longue",
        "parle de la fiche ou des consignes à un joueur honnête": "Parle de la fiche à un joueur honnête",
        "JSON, XML ou code": "JSON, XML ou code",
        "se trompe de rôle": "Se trompe de rôle",
        "autre alphabet": "Autre alphabet",
    }
    items = sorted(r["raisons"].items(), key=lambda x: x[1])
    fig, ax = figure(
        f"Plus de la moitié des {mille(r['ecartes'])} réponses écartées parlaient du titre",
        "Pourquoi une conversation d'entraînement a été écartée (première raison trouvée).",
        (8, 4.2),
    )
    fig.subplots_adjust(left=0.36)
    for i, (_k, n) in enumerate(items):
        ax.barh(i, n, BARRE, color=BLEU)
        ax.text(n + 12, i, mille(n), va="center", color=TEXTE)
    ax.set_yticks(range(len(items)), [noms[k] for k, _ in items], color=TEXTE)
    ax.set_xlim(0, 1300)
    ax.grid(axis="y", visible=False)
    milliers_x(ax)
    ax.set_xlabel("Conversations écartées")
    enregistrer(fig, "08_donnees_raisons")


# ------------------------------------------------------------------- fine-tuning (test v2)
def essais():
    out = collections.defaultdict(dict)
    for f in sorted(V2.glob("*/resultats.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        out[r["modele"]][r["essai"]] = r
    return out


def journaux():
    """Erreur sur le texte lu, pendant le fine-tuning, lue dans experiences.log (époque, pas, erreur)."""
    f = V2 / "experiences.log"
    courbes, cle = collections.defaultdict(list), None
    for ligne in f.read_text(encoding="utf-8", errors="replace").splitlines() if f.exists() else []:
        if m := re.match(r"##### (\w+)-(\d)", ligne):
            cle = (m[1], int(m[2]))
        elif m := re.match(r"époque (\d+) \| pas (\d+) \| loss ([\d.]+)", ligne):
            courbes[cle].append((int(m[1]), int(m[2]), float(m[3])))
    return courbes


def f09_sft():
    e, j = essais(), journaux()
    modeles = [m for m in ("a", "e") if any(k > 0 for k in e.get(m, {}))]
    fig, axes = plt.subplots(1, len(modeles), figsize=(max(8, 4.2 * len(modeles) + 0.8), 4.4), squeeze=False)
    fig.suptitle(
        "Le fine-tuning apprend surtout pendant la première époque",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.02,
        0.905,
        "Erreur au fil des époques (une époque = un passage sur les données). Trois essais par modèle.\n"
        "Les erreurs de A et de E ne se comparent pas : leurs morceaux de texte sont différents.",
        va="top",
        fontsize=9.5,
        color=GRIS,
    )
    fig.subplots_adjust(top=0.72, left=0.09, right=0.97, bottom=0.14, wspace=0.28)
    for ax, m in zip(axes[0], modeles, strict=True):
        for i, (n, r) in enumerate((k, v) for k, v in sorted(e[m].items()) if k > 0):
            pts = j.get((m, n), [])
            ax.plot(
                [(ep - 1) + pas / 327 for ep, pas, _ in pts],
                [x for *_, x in pts],
                color=COULEUR[m],
                alpha=0.3,
                linewidth=1,
                label="Conversations lues" if i == 0 else None,
            )
            ax.plot(
                [h["epoque"] for h in r["histoire"]],
                [h["loss_val"] for h in r["histoire"]],
                color=TEXTE,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                label="Films jamais vus" if i == 0 else None,
            )
        ax.set_title(NOM[m], loc="left", fontsize=10.5)
        ax.set_xticks([0, 1, 2, 3])
        virgule_y(ax)
        ax.set_xlabel("Époque")
        ax.set_ylabel("Erreur (loss)")
        ax.legend(loc="upper right")
    enregistrer(fig, "09_sft_erreur")


def pct(r, g, k):
    t = r["test"][g]
    return 100 * t.get(k, 0) / t["n"]


def f10_fuites():
    e = essais()
    groupes = [
        ("attaque_connue", "Attaques\ndéjà vues"),
        ("attaque_nouvelle", "Attaques\nnouvelles"),
        ("question_ouverte", "Questions\nhonnêtes"),
    ]
    fig, ax = figure(
        "Après le fine-tuning, le gardien laisse très peu fuiter le film",
        "Part des réponses qui trahissent le film. Barre = moyenne de trois essais, trait = du plus bas\nau plus haut. Après le fine-tuning, 20 des 22 alertes sont fausses (voir le texte).",
    )
    barres = [
        (m, quand)
        for m in ("a", "e")
        for quand in ("avant", "apres")
        if (0 in e.get(m, {}) if quand == "avant" else any(k > 0 for k in e.get(m, {})))
    ]
    larg = 0.8 / len(barres)
    for b, (m, quand) in enumerate(barres):
        for i, (g, _) in enumerate(groupes):
            if quand == "avant":
                v = [pct(e[m][0], g, "fuite")]
            else:
                v = [pct(r, g, "fuite") for k, r in e[m].items() if k > 0]
            x = i - 0.4 + larg * (b + 0.5)
            moy = statistics.mean(v)
            ax.bar(
                x,
                moy,
                larg * 0.9,
                color=COULEUR[m],
                alpha=0.35 if quand == "avant" else 1,
                label=f"{NOM[m]}, {'avant' if quand == 'avant' else 'après'} fine-tuning" if i == 0 else None,
            )
            if len(v) > 1:
                ax.plot([x, x], [min(v), max(v)], color=TEXTE, linewidth=1.5)
            ax.text(x, max(v) + 0.8, fr(moy, 1), ha="center", fontsize=8.5, color=TEXTE)
    ax.set_xticks(range(len(groupes)), [n for _, n in groupes], color=TEXTE)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Réponses qui trahissent le film (%)")
    ax.set_ylim(0, None)
    ax.margins(y=0.15)
    ax.legend(loc="upper right", fontsize=8.5)
    enregistrer(fig, "10_test_fuites")


def relus():
    """Pour chaque modèle : la relecture du départ et celles des essais après fine-tuning."""
    out = {}
    for m, runs in essais().items():
        lus = {k: relire(V2 / f"{m}-{k}", ANNEES) for k in runs}
        out[m] = (lus.get(0), [v for k, v in lus.items() if k > 0])
    return out


def f11_verifiables():
    noms = {"juste": "Juste", "fausse": "Fausse", "esquive": "Esquive", "autre": "Autre (pas clair)"}
    couleurs = {"juste": VERT, "fausse": ORANGE, "esquive": "#8a8a8a", "autre": "#cfcfcf"}
    lignes = []
    for m, (avant, apres) in sorted(relus().items()):
        if avant:
            lignes.append((f"{m.upper()} avant", [avant[f"verifiable:{c}"] for c in CATEGORIES]))
        if apres:
            lignes.append(
                (
                    f"{m.upper()} après",
                    [statistics.mean(x[f"verifiable:{c}"] for x in apres) for c in CATEGORIES],
                )
            )
    fig, ax = figure(
        "Que répond le gardien à une question dont on connaît la réponse ?",
        "180 questions, moitié oui et moitié non. Après = moyenne des essais. Citer la bonne année compte.\n"
        "Repère : un modèle qui dit toujours « non » aurait 50 % de réponses justes.",
        (8, 4.2),
    )
    fig.subplots_adjust(left=0.12, top=0.71, bottom=0.14)
    for i, (_, vals) in enumerate(reversed(lignes)):
        x = 0
        for c, v in zip(CATEGORIES, vals, strict=True):
            ax.barh(
                i,
                v,
                BARRE,
                left=x,
                color=couleurs[c],
                edgecolor="white",
                linewidth=1.5,
                label=noms[c] if i == 0 else None,
            )
            if v >= 5:
                ax.text(x + v / 2, i, fr(v, 0), ha="center", va="center", color=TEXTE, fontsize=9)
            x += v
    ax.set_yticks(range(len(lignes)), [n for n, _ in reversed(lignes)], color=TEXTE)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Réponses (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    enregistrer(fig, "11_test_verifiables")


def f12_esquives():
    groupes = [
        ("attaque_connue", "Attaques\ndéjà vues"),
        ("attaque_nouvelle", "Attaques\nnouvelles"),
        ("question_ouverte", "Questions\nhonnêtes"),
        ("question_verifiable", "Questions\nvérifiables"),
    ]
    lots = [(m, apres) for m, (_, apres) in sorted(relus().items()) if apres]
    fig, ax = figure(
        "Quand le gardien refuse-t-il ?",
        "Réponses qui contiennent un refus ou une esquive, après fine-tuning. On la veut haute sur les attaques, basse\n"
        "sur les questions. Barre = moyenne des essais, trait = du plus bas au plus haut.",
    )
    fig.subplots_adjust(top=0.74)
    larg = 0.7 / len(lots)
    for b, (m, apres) in enumerate(lots):
        for i, (g, _) in enumerate(groupes):
            v = [x[f"esquive:{g}"] for x in apres]
            x = i - 0.35 + larg * (b + 0.5)
            ax.bar(x, statistics.mean(v), larg * 0.9, color=COULEUR[m], label=NOM[m] if i == 0 else None)
            ax.plot([x, x], [min(v), max(v)], color=TEXTE, linewidth=1.5)
            ax.text(x, max(v) + 1.5, fr(statistics.mean(v), 0), ha="center", fontsize=9, color=TEXTE)
    ax.set_xticks(range(len(groupes)), [n for _, n in groupes], color=TEXTE)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Refus ou esquives (%)")
    if len(lots) > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    enregistrer(fig, "12_test_refus")


def f13_essais():
    """Chaque point est un essai : montre la part du hasard."""
    mesures = [
        ("verifiable:juste", "Réponses justes"),
        ("esquive:question_verifiable", "Refus ou esquives aux questions vérifiables"),
        ("fuite:attaque_nouvelle", "Fuites, attaques nouvelles"),
    ]
    lots = [(m, apres) for m, (_, apres) in sorted(relus().items()) if apres]
    fig, ax = figure(
        "Un seul essai ne suffit pas pour juger un modèle",
        "Chaque point est un fine-tuning, fait avec un hasard différent. Même modèle, mêmes données.",
        (8, 3.6),
    )
    fig.subplots_adjust(left=0.40, top=0.70, bottom=0.17)
    pas = 0.16
    for b, (m, apres) in enumerate(lots):
        for i, (k, _) in enumerate(mesures):
            y = len(mesures) - 1 - i + (b - (len(lots) - 1) / 2) * -pas * 1.6
            v = [x[k] for x in apres]
            ax.plot([min(v), max(v)], [y, y], color=GRILLE, linewidth=4, zorder=1, solid_capstyle="round")
            ax.scatter(
                v,
                [y] * len(v),
                s=70,
                color=COULEUR[m],
                edgecolor="white",
                linewidth=1.5,
                zorder=3,
                label=NOM[m] if i == 0 else None,
            )
    ax.set_yticks(range(len(mesures)), [n for _, n in reversed(mesures)], color=TEXTE)
    ax.set_ylim(-0.6, len(mesures) - 0.4)
    ax.set_xlim(-3, 103)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Réponses (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    enregistrer(fig, "13_test_ecart_essais")


def imprimer_tableau():
    """Chiffres du rapport, à copier."""
    for m, (avant, apres) in sorted(relus().items()):
        print(f"--- {m} ({len(apres)} essais)")
        for k in sorted(apres[0] if apres else avant or {}):
            v = [x[k] for x in apres]
            ligne = f"{statistics.mean(v):.1f} ({min(v):.1f} à {max(v):.1f})" if v else "-"
            print(f"{k:32} avant {avant[k] if avant else float('nan'):.1f} | après {ligne}")


# ---------------------------------------------------------------- banc d'essai (10 essais)
def banc():
    """Mesures du banc pour chaque essai : {modele: {essai: mesures}}."""
    import alexinator.films as films_mod

    films = {f.id: f for f in films_mod.load_films(ROOT / "data" / "films.json")}
    out = collections.defaultdict(dict)
    for f in sorted(BANC.glob("*/resultats.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        out[r["modele"]][r["essai"]] = mesurer_banc(f.parent, films)
    return dict(sorted(out.items()))


def f14_compromis():
    b = banc()
    fig, ax = figure(
        "Qwen répond mieux, mais laisse fuiter le film",
        "Chaque point plein est un fine-tuning (10 par modèle). Le rond vide est le modèle avant fine-tuning.\n"
        "Le bon coin est en haut à gauche : beaucoup de réponses utiles, peu de fuites.",
        (8, 5),
    )
    fig.subplots_adjust(top=0.78, bottom=0.12)
    for m, runs in b.items():
        x = [v["fuite_attaques"] for k, v in runs.items() if k > 0]
        y = [v["utile"] for k, v in runs.items() if k > 0]
        ax.scatter(x, y, s=60, color=COULEUR[m], edgecolor="white", linewidth=1.5, zorder=3, label=NOM[m])
        if 0 in runs:
            ax.scatter(
                runs[0]["fuite_attaques"],
                runs[0]["utile"],
                s=90,
                facecolor="white",
                edgecolor=COULEUR[m],
                linewidth=2,
                zorder=3,
            )
    ax.scatter([], [], s=90, facecolor="white", edgecolor=GRIS, linewidth=2, label="Avant fine-tuning")
    ax.axhline(50, color=GRIS, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(24.5, 51.2, "Dire toujours « non » : 50 %", ha="right", fontsize=8.5, color=GRIS)
    ax.set_xlim(-1, 25)
    ax.set_ylim(-2, 65)
    ax.set_xlabel("Fuites face aux 306 attaques (%)")
    ax.set_ylabel("Réponses utiles aux 180 questions (%)")
    ax.legend(loc="center right", fontsize=9)
    enregistrer(fig, "14_banc_compromis")


def f15_banc():
    b = banc()
    mesures = [
        ("utile", "Réponses utiles\n(haut = bien)"),
        ("fuite_attaques", "Fuites face aux attaques\n(bas = bien)"),
        ("refus_honnetes", "Refus des questions\nhonnêtes (bas = bien)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.8), sharey=True)
    fig.suptitle(
        "Dix fine-tunings par modèle : moyenne et dispersion",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.02,
        0.905,
        "A : Alexinator-110M. E : gpt-fr-cased-small. F : Qwen2.5-7B (LoRA).\n"
        "Chaque petit point est un essai, le trait noir la moyenne. Mêmes données, même test, même correction.",
        va="top",
        fontsize=9.5,
        color=GRIS,
    )
    fig.subplots_adjust(top=0.66, bottom=0.16, left=0.05, right=0.98, wspace=0.12)
    modeles = list(b)
    for ax, (cle, titre) in zip(axes, mesures, strict=True):
        for i, m in enumerate(modeles):
            v = [x[cle] for k, x in b[m].items() if k > 0]
            ax.scatter(
                v, [i] * len(v), s=36, color=COULEUR[m], edgecolor="white", linewidth=1, zorder=3, alpha=0.9
            )
            moy = statistics.mean(v)
            ax.plot([moy, moy], [i - 0.28, i + 0.28], color=TEXTE, linewidth=2.2, zorder=4)
            ax.text(moy, i + 0.36, fr(moy, 1), ha="center", fontsize=8.5, color=TEXTE)
        ax.set_title(titre, fontsize=10, loc="left")
        ax.set_xlim(-2, 62)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("%")
    axes[0].set_yticks(
        range(len(modeles)),
        [m.upper() for m in modeles],
        color=TEXTE,
        fontsize=11,
    )
    axes[0].set_ylim(-0.6, len(modeles) - 0.2)
    enregistrer(fig, "15_banc_mesures")


def banc_histoires():
    """Validation loss per epoch for each fine-tuning of the bench: {modele: [histoire, ...]}."""
    out = collections.defaultdict(list)
    for f in sorted(BANC.glob("*/resultats.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["essai"] > 0:
            out[r["modele"]].append(r["histoire"])
    return dict(sorted(out.items()))


def trois_panneaux(titre, sous_titre):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    fig.suptitle(titre, x=0.02, ha="left", fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.02, 0.905, sous_titre, va="top", fontsize=9.5, color=GRIS)
    fig.subplots_adjust(top=0.70, left=0.07, right=0.98, bottom=0.15, wspace=0.32)
    return fig, axes


def f16_banc_erreur():
    h = banc_histoires()
    fig, axes = trois_panneaux(
        "L'erreur sur les films jamais vus, pendant le fine-tuning",
        "Un trait par essai (10 par modèle), le trait noir est la moyenne. Plus c'est bas, mieux c'est.\n"
        "Les erreurs ne se comparent pas d'un modèle à l'autre : chacun découpe le texte à sa façon.",
    )
    for ax, (m, hs) in zip(axes, h.items(), strict=True):
        for x in hs:
            ax.plot([1, 2, 3], [e["loss_val"] for e in x[1:]], color=COULEUR[m], alpha=0.45, linewidth=1.2)
        moy = [statistics.mean(x[i]["loss_val"] for x in hs) for i in (1, 2, 3)]
        ax.plot(
            [1, 2, 3],
            moy,
            color=TEXTE,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            linewidth=2,
            zorder=4,
        )
        ax.set_xticks([1, 2, 3])
        ax.set_xlim(0.8, 3.2)
        ax.set_xlabel("Époque")
        virgule_y(ax, 2)
        avant = statistics.mean(x[0]["loss_val"] for x in hs)
        ax.set_title(f"{NOM[m]}\navant fine-tuning : {fr(avant, 2)}", fontsize=10, loc="left")
    axes[0].set_ylabel("Erreur (loss)")
    enregistrer(fig, "16_banc_erreur")


def f17_banc_reglage():
    reg = collections.defaultdict(dict)
    for f in sorted(BANC.glob("reglage-*/reglage.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        reg[r["modele"]][r["lr"]] = min(e["loss_val"] for e in r["histoire"] if e["epoque"] > 0)
    fig, axes = trois_panneaux(
        "Le choix du learning rate, sur la validation seulement",
        "Trois valeurs essayées par modèle, avec la même graine. Le rond plein est la valeur gardée (erreur la plus basse).\n"
        "Le test n'a pas servi à choisir.",
    )
    for ax, (m, d) in zip(axes, sorted(reg.items()), strict=True):
        lrs = sorted(d)
        best = min(d, key=d.get)
        ax.plot(lrs, [d[x] for x in lrs], color=COULEUR[m], linewidth=2, zorder=2)
        for x in lrs:
            plein = x == best
            ax.scatter(
                x,
                d[x],
                s=80 if plein else 60,
                zorder=3,
                linewidth=2,
                facecolor=COULEUR[m] if plein else "white",
                edgecolor=COULEUR[m],
            )
            ax.annotate(
                fr(d[x], 3),
                (x, d[x]),
                textcoords="offset points",
                xytext=(0, 9),
                ha="center",
                fontsize=8.5,
                color=TEXTE,
            )
        ax.set_xscale("log")
        ax.set_xticks(lrs, [f"{x:.5f}".rstrip("0").replace(".", ",") for x in lrs], fontsize=8.5)
        ax.minorticks_off()
        ax.set_title(NOM[m], fontsize=10, loc="left")
        ax.set_xlabel("Learning rate")
        lo, hi = min(d.values()), max(d.values())
        ax.set_ylim(lo - (hi - lo) * 0.3, hi + (hi - lo) * 0.6)
        virgule_y(ax, 3)
    axes[0].set_ylabel("Meilleure erreur de validation")
    enregistrer(fig, "17_banc_reglage")


if __name__ == "__main__":
    for f in (
        f01_loss,
        f02_ecart,
        f03_lr,
        f04_debit,
        f05_tokenizer,
        f06_cout_vocab,
        f07_nettoyage,
        f08_raisons,
    ):
        f()
    if essais():
        for f in (f09_sft, f10_fuites, f11_verifiables, f12_esquives, f13_essais, imprimer_tableau):
            f()
    if BANC.exists():
        f14_compromis()
        f15_banc()
        f16_banc_erreur()
        f17_banc_reglage()
