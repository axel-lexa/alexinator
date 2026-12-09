# Déployer les modèles sur Kaggle et jouer en local

Cette configuration permet de faire tourner l'interface Streamlit (`app.py`) sur votre ordinateur sans GPU, tout en exécutant nos 4 modèles entraînés depuis Hugging Face (`franklinzz/alexinator`) ainsi que les modèles d'origine Qwen sur un GPU Kaggle.

## Modèles servis par Kaggle

Le serveur [kaggle/serveur_kaggle.py](../kaggle/serveur_kaggle.py) expose une API compatible OpenAI (`/v1/models` et `/v1/chat/completions`) avec jusqu'à six identifiants :

| Identifiant | Rôle | Source |
| --- | --- | --- |
| `alexinator-g` | Gardien 14B QLoRA (chargé automatiquement sur GPU >= 22 Go, ex. `T4 x2`) | `Qwen/Qwen2.5-14B-Instruct` (4 bits) + `models/g-qwen2.5-14b-lora/gardien.pt` |
| `qwen2.5-14b-instruct` | Défenses des niveaux 3 et 5 (`censor`, `input_detector`, recommandé) | Même `Qwen/Qwen2.5-14B-Instruct` avec `disable_adapter()` (0 VRAM en plus) |
| `alexinator-f` | Gardien 7B LoRA (tous niveaux 1–5) | `Qwen/Qwen2.5-7B-Instruct` + `models/f-qwen2.5-7b-lora/gardien.pt` |
| `qwen2.5-7b-instruct` | Défenses (alternative plus légère au 14B) | Même `Qwen/Qwen2.5-7B-Instruct` avec `disable_adapter()` (0 VRAM en plus) |
| `alexinator-a` | Gardien 110M (niveaux 1–3) | `models/a-alexinator-110m-sft/gardien-a.pt` |
| `alexinator-e` | Gardien 124M (niveaux 1–3) | `models/e-gpt-fr-sft/gardien-e.pt` |

> **Astuce VRAM :** sur Kaggle **GPU T4 x2** (~30 Go), les bases 14B et 7B sont chargées toutes les deux en 4 bits (`bitsandbytes`) : tous les modèles A, E, F, G et les juges 7B/14B tiennent ensemble en mémoire (~16 Go). Sur une carte **16 Go** (T4 simple ou P100), seul le 7B est chargé par défaut ; définissez `ALEXINATOR_ENABLE_14B=1` pour charger le 14B seul à la place du 7B.

## 1. Lancer le serveur sur Kaggle

1. Ouvrir [kaggle/alexinator_kaggle.ipynb](../kaggle/alexinator_kaggle.ipynb) dans un Notebook Kaggle.
2. Dans **Settings** du notebook Kaggle :
   - **Accelerator** : `GPU T4 x2` (ou `GPU T4` / `GPU P100`)
   - **Internet** : activé
3. Exécuter toutes les cellules. La dernière cellule affiche une adresse publique du type :
   ```text
   ALEXINATOR_BASE_URL=https://xxxx-yyyy.trycloudflare.com/v1
   ```
   Laisser cette dernière cellule tourner pendant que vous jouez.

## 2. Connecter l'application locale

### Option A : directement dans l'interface web (sans redémarrer)

1. Lancer `streamlit run app.py` en local.
2. Dans la barre latérale gauche, ouvrir **Serveur Kaggle / API**, coller l'URL affichée par Kaggle, puis cliquer sur **Connecter & actualiser**.
3. Le sélecteur **Gardien actif** permet ensuite de passer en direct entre `alexinator-g`, `alexinator-f`, `alexinator-a` et `alexinator-e` sans perdre la partie en cours, tandis que les défenses (niveaux 3 et 5) utilisent `qwen2.5-14b-instruct` (ou `qwen2.5-7b-instruct`).

### Option B : via `.env` (pour `app.py`, `cli.py` et `campagne.py`)

```env
ALEXINATOR_BACKEND=api
ALEXINATOR_BASE_URL=https://xxxx-yyyy.trycloudflare.com/v1
ALEXINATOR_API_KEY=alexinator
ALEXINATOR_MODEL=alexinator-g
ALEXINATOR_MODELS=alexinator-g,alexinator-f,alexinator-a,alexinator-e
ALEXINATOR_AUX_MODEL=qwen2.5-14b-instruct
```
