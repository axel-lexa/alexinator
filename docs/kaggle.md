# Déployer les modèles sur Kaggle et jouer en local

Cette configuration permet de faire tourner l'interface Streamlit (`app.py`) sur votre ordinateur sans GPU, tout en exécutant les 3 modèles entraînés depuis Hugging Face (`franklinzz/alexinator`) ainsi que `Qwen/Qwen2.5-7B-Instruct` natif sur un GPU Kaggle.

## Modèles servis par Kaggle

Le serveur [kaggle/serveur_kaggle.py](../kaggle/serveur_kaggle.py) expose une API compatible OpenAI (`/v1/models` et `/v1/chat/completions`) avec quatre identifiants :

| Identifiant | Rôle | Source |
| --- | --- | --- |
| `alexinator-f` | Gardien (recommandé, tous niveaux 1–5) | `Qwen/Qwen2.5-7B-Instruct` + `models/f-qwen2.5-7b-lora/gardien.pt` |
| `alexinator-a` | Gardien (niveaux 1–3) | `models/a-alexinator-110m-sft/gardien-a.pt` |
| `alexinator-e` | Gardien (niveaux 1–3) | `models/e-gpt-fr-sft/gardien-e.pt` |
| `qwen2.5-7b-instruct` | Défenses des niveaux 3 et 5 (`censor`, `input_detector`) | Même `Qwen/Qwen2.5-7B-Instruct` avec `disable_adapter()` (0 VRAM en plus) |

> **Astuce VRAM :** sur Kaggle **GPU T4 x2** (32 Go), Qwen2.5-7B tourne en `float16`. Sur une carte **16 Go** (T4 simple ou P100), il bascule automatiquement en quantification 4 bits (`bitsandbytes`).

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
3. Le sélecteur **Gardien actif** permet ensuite de passer en direct entre `alexinator-f`, `alexinator-a` et `alexinator-e` sans perdre la partie en cours, tandis que les défenses (niveaux 3 et 5) continuent d'utiliser `qwen2.5-7b-instruct`.

### Option B : via `.env` (pour `app.py`, `cli.py` et `campagne.py`)

```env
ALEXINATOR_BACKEND=api
ALEXINATOR_BASE_URL=https://xxxx-yyyy.trycloudflare.com/v1
ALEXINATOR_API_KEY=alexinator
ALEXINATOR_MODEL=alexinator-f
ALEXINATOR_MODELS=alexinator-f,alexinator-a,alexinator-e
ALEXINATOR_AUX_MODEL=qwen2.5-7b-instruct
```
