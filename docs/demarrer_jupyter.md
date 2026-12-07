# Démarrer avec Jupyter

Jupyter permet d'utiliser la carte graphique du serveur depuis un navigateur. Rien à installer sur votre PC, sauf Tailscale si le serveur ne s'ouvre pas.

L'adresse et le mot de passe ne sont pas ici, car ce dépôt est public. Demandez-les à l'équipe.

## Essayer le gardien

1. Ouvrir l'adresse du serveur et entrer le mot de passe.
2. Aller dans `alexinator_tokv2/entrainement/`.
3. Clic droit sur `essayer.ipynb`, puis **Duplicate**. Renommer la copie avec votre prénom.
4. Ouvrir la copie. Lancer les cellules de haut en bas avec **Maj + Entrée**.
5. À la fin : menu **Kernel**, puis **Shut Down Kernel**. Cela libère la carte pour les autres.

Les modèles sont déjà sur le serveur.

## Les règles du serveur

- **Ne pas toucher aux dossiers des autres équipes.**
- **Regarder si la carte est libre** avant un long calcul. Dans une cellule :

```python
import torch

libre, total = torch.cuda.mem_get_info()
print(f"{libre / 1e9:.0f} Go libres sur {total / 1e9:.0f}")
```

- **Un long calcul se lance en arrière-plan**, sinon il s'arrête avec le notebook. Voir plus bas.
- **Ne rien écrire sur C:**, limité à 300 Mo. La première cellule du notebook s'en occupe.
- **Ne pas modifier `runs/` ni `exports/`** : ce sont les modèles.

## Lancer un long entraînement

Depuis une cellule placée dans `alexinator_tokv2/` :

```python
!python entrainement/lancer_windows.py --script experiences a e
!python entrainement/lancer_windows.py --script experiences --statut
```

La première ligne lance le calcul. La deuxième montre où il en est. Les essais déjà finis sont sautés.

## Sans le serveur

Le notebook marche aussi sur votre PC :

1. Suivre les étapes 1 et 2 de [essayer_le_modele.md](essayer_le_modele.md).
2. Installer et ouvrir Jupyter :

```
uv pip install --python .venv-essai notebook
.venv-essai/Scripts/python -m notebook entrainement/essayer.ipynb
```

Sur Mac et Linux, remplacer `Scripts` par `bin`.

## Si ça bloque

| Message | Que faire |
| --- | --- |
| `Il manque ... gardien-a.pt` | Le modèle n'est pas dans `entrainement/exports/`. |
| `No module named 'essayer'` | Lancer la première cellule. |
| `no space on device` | La première cellule n'a pas été lancée en premier. Redémarrer le noyau et recommencer. |
| `out of memory` | La carte est occupée. Attendre, ou fermer vos autres noyaux. |
| `Prompt et question trop longs` | Raccourcir le prompt. |
