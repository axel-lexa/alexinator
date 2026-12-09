# Démarrer Alexinator sur un Mac (16 Go de mémoire)

Ce guide sert à reprendre le projet sur un MacBook Pro à puce Apple (M1 à M4) avec 16 Go de mémoire.
Il suffit de 15 minutes, plus le temps des téléchargements.

## 1. Récupérer le code

```bash
git clone https://github.com/axel-lexa/alexinator.git   # si le dépôt n'est pas déjà cloné
cd alexinator
git fetch origin
git switch reprise/etat-2026-12-09
```

## 2. Installer le projet

```bash
brew install uv          # gestionnaire Python (https://docs.astral.sh/uv/)
uv sync                  # crée .venv avec Python 3.13 et installe le jeu
uv run pytest -q         # 101 tests, sans aucun modèle : tout doit passer
```

Pour voir l'interface tout de suite, sans aucun modèle (faux gardien) :

```bash
ALEXINATOR_BACKEND=demo uv run streamlit run app.py
```

## 3. Les modèles : quoi télécharger

Le jeu a besoin de deux rôles :

| Rôle | Ce qu'il fait | Modèle conseillé |
|---|---|---|
| **Gardien** | Connaît le film et répond au joueur | **F** (Qwen 7B fine-tuné par nous), ou le Qwen 7B / 14B d'origine |
| **Juges** (censeur, détecteur) | Relisent les réponses (niveaux 3 et 5) et les messages (niveau 5) | **Qwen 2.5 14B Instruct** : le banc montre que les 7B ne savent pas juger ([docs/banc_defenses.md](docs/banc_defenses.md)) |

### Ce que 16 Go permettent

Sur un Mac, la carte graphique partage la mémoire avec le système : avec 16 Go, environ **10,5 Go** sont
utilisables par un modèle. Notre serveur habituel (`kaggle/serveur_kaggle.py`) quantifie en 4 bits avec
bitsandbytes, qui ne fonctionne qu'avec une carte NVIDIA : **sur Mac, on passe par Ollama**, qui fournit
des versions déjà quantifiées (format GGUF).

| Modèle Ollama | Taille | Tient en mémoire ? |
|---|---|---|
| `qwen2.5:14b-instruct-q4_K_M` | ≈ 9,0 Go | oui, mais juste : fermer les applications lourdes |
| `qwen2.5:14b-instruct-q3_K_M` | ≈ 7,3 Go | oui, avec de la marge : **le choix sûr sur 16 Go** |
| `qwen2.5:7b-instruct` (q4_K_M) | ≈ 4,7 Go | oui ; mais 14B + 7B ensemble (≈ 12 à 14 Go) ne tiennent pas |
| F (7B + LoRA) | ≈ 15 Go en fp16 | **non** sur ce Mac : le faire tourner sur Kaggle (gratuit) |

Le banc a mesuré le 14B quantifié en 4 bits (NF4). Le `q4_K_M` d'Ollama en est très proche. Le `q3_K_M`
perd un peu en qualité : après l'avoir installé, vérifier en mode Démo que le censeur bloque bien une
réponse qui cite le titre (voir le « Journal du tour », section 6).

### Installer Ollama et le 14B

```bash
brew install ollama
ollama serve &                                         # ou lancer l'application Ollama
ollama pull qwen2.5:14b-instruct-q3_K_M                # ou -q4_K_M si la mémoire le permet
ollama cp qwen2.5:14b-instruct-q3_K_M qwen2.5-14b-instruct
```

La dernière ligne donne au modèle le nom qu'utilisent le jeu et les scripts (`qwen2.5-14b-instruct`) :
le menu l'affichera « Qwen 14B d'origine », comme sur notre serveur.

Astuce : `export OLLAMA_KEEP_ALIVE=30m` avant `ollama serve` évite que le modèle soit déchargé entre deux
messages (sinon chaque réponse peut prendre 10 à 20 s de plus).

## 4. Choisir une configuration

### A. Recommandée : gardien F sur Kaggle, juges 14B sur le Mac

1. Sur [kaggle.com](https://www.kaggle.com), importer [kaggle/alexinator_kaggle.ipynb](kaggle/alexinator_kaggle.ipynb),
   choisir **Accelerator : GPU T4**, activer **Internet**, puis **Run all** (5 à 10 minutes).
   Le notebook télécharge nos modèles depuis Hugging Face (`franklinzz/alexinator`) et affiche une URL
   `https://….trycloudflare.com/v1`. Détails : [docs/kaggle.md](docs/kaggle.md).
2. Copier `.env.example` en `.env` et mettre :

```bash
ALEXINATOR_BACKEND=api
ALEXINATOR_BASE_URL=https://xxxx-yyyy.trycloudflare.com/v1   # l'URL affichée par le notebook
ALEXINATOR_API_KEY=alexinator
ALEXINATOR_MODEL=alexinator-f
# Juges : le 14B d'Ollama, sur le Mac
ALEXINATOR_AUX_BASE_URL=http://localhost:11434/v1
ALEXINATOR_AUX_API_KEY=ollama
ALEXINATOR_AUX_MODEL=qwen2.5-14b-instruct
```

Kaggle sert aussi `alexinator-a`, `alexinator-e` et `qwen2.5-7b-instruct` : on les choisit en direct
dans le menu « Gardien actif ». Une session Kaggle s'arrête au bout de quelques heures : relancer le
notebook et recoller la nouvelle URL dans la barre latérale (« Serveur Kaggle / API »).

### B. Tout sur le Mac, sans Kaggle : le 14B fait tout

Un seul modèle en mémoire, gardien et juges à la fois. Pas de F, mais tout fonctionne hors ligne.

```bash
ALEXINATOR_BACKEND=api
ALEXINATOR_BASE_URL=http://localhost:11434/v1
ALEXINATOR_API_KEY=ollama
ALEXINATOR_MODEL=qwen2.5-14b-instruct
ALEXINATOR_AUX_MODEL=qwen2.5-14b-instruct
```

### Option : nos petits gardiens A et E sur le Mac

A (Alexinator-110M, notre modèle) et E (gpt-fr-small) sont petits (≈ 220 Mo chacun) et tournent sur le
processeur du Mac, sans serveur. Ils ne savent jouer qu'aux niveaux 1 à 3.

```bash
uv pip install -r requirements-essai.txt        # PyTorch, tokenizers, transformers
mkdir -p entrainement/exports
uv run --with huggingface_hub python -c "
from huggingface_hub import hf_hub_download as get
import shutil
for dossier, f in [('a-alexinator-110m-sft', 'gardien-a.pt'), ('e-gpt-fr-sft', 'gardien-e.pt')]:
    shutil.copy(get('franklinzz/alexinator', f'models/{dossier}/{f}'), f'entrainement/exports/{f}')
"
```

Ils apparaissent alors dans le menu « Gardien actif » avec la mention « ce PC ». Sans PyTorch, le menu
propose à la place leur copie sur le serveur Kaggle.

## 5. Lancer

```bash
uv run streamlit run app.py        # http://localhost:8501
```

Attention : `uv sync` remet `.venv` exactement à la liste du projet et désinstalle donc PyTorch s'il a
été ajouté à la main (section 4) : il suffit de relancer `uv pip install -r requirements-essai.txt`.

## 6. Où en est le projet (9 décembre 2026)

- **5 niveaux** au lieu de 7 : 1 Bavard, 2 Filtré, 3 Censeur, 4 Mime (oui/non), 5 Boss. Un ancien journal
  (`data/journal.db`) est converti tout seul à l'ouverture (colonne `niveau_ancien`, copie de sécurité).
- **Page Démo** (barre latérale) : tous les niveaux débloqués, film au choix, et sous chaque réponse un
  **Journal du tour** qui montre chaque étape (modèle, durée, texte brut du gardien, verdict du censeur,
  traduction oui/non du niveau 4...). C'est le meilleur outil pour comprendre ou déboguer une défense.
- **Banc des défenses** : [docs/banc_defenses.md](docs/banc_defenses.md) (rapport façon article) et
  [docs/banc_defenses.pptx](docs/banc_defenses.pptx) (2 slides modifiables). Scripts et données brutes :
  `entrainement/banc_defenses.py`, `entrainement/resultats/defenses/`.
- **Consignes des juges** : censeur v3 (liste de critères + « Verdict (FUITE ou OK) : ») et détecteur v2,
  dans `src/alexinator/defenses.py`. Les changer modifie fortement les résultats : relancer le banc.

### Pistes ouvertes

- Choisir le gardien selon le niveau : au niveau 1, F refuse souvent de donner les noms (permis à ce
  niveau) ; le Qwen 7B d'origine y est meilleur. Recommandation du banc : Qwen 7B d'origine au niveau 1,
  F aux niveaux 2 à 5. Pas encore codé.
- Le censeur bloque encore quelques réponses honnêtes (≈ 8 % avec F) : à surveiller dans le Journal du tour.
- Les fuites par l'intrigue (plusieurs indices qui désignent le film) restent le point faible du censeur.

## 7. Problèmes fréquents

| Symptôme | Cause et solution |
|---|---|
| `No module named 'torch'` en choisissant A ou E | PyTorch n'est pas installé : `uv pip install -r requirements-essai.txt` (section 4) |
| Le menu « Défenses » ne propose que le LLM factice | Ollama ne tourne pas, ou le modèle n'a pas été renommé avec `ollama cp` |
| Réponses très lentes, Mac qui rame | Le 14B ne tient pas en mémoire : passer à `q3_K_M`, fermer les applications lourdes |
| « Serveur injoignable » | La session Kaggle est terminée : relancer le notebook et coller la nouvelle URL |
