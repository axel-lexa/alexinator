# Essayer le gardien et changer son prompt

Deux gardiens sont prêts :

| Nom | Modèle de départ | Fichier | Taille |
| --- | --- | --- | --- |
| **A** | Notre Alexinator-110M | `gardien-a.pt` | 218 Mo |
| **E** | `asi/gpt-fr-cased-small`, un modèle français public | `gardien-e.pt` | 252 Mo |

Le prompt est le texte donné au gardien avant la question du joueur.

**Le plus simple est le notebook du serveur** : voir [demarrer_jupyter.md](demarrer_jupyter.md). Ce guide explique comment faire sur son PC.

## 1. Télécharger les modèles

Ils sont trop gros pour GitHub. Ils sont sur le serveur Jupyter de l'équipe :

1. Ouvrir le dossier `alexinator_tokv2/entrainement/exports/`.
2. Télécharger `gardien-a.pt` et `gardien-e.pt`.
3. Les mettre dans `entrainement/exports/` de ce dépôt. Créer le dossier s'il n'existe pas.

Ces copies légères répondent comme les modèles d'origine (77 réponses identiques sur 84 vérifiées, les autres changent un peu à cause de l'arrondi).

## 2. Installer

Depuis le dossier du projet :

```
uv venv .venv-essai --python 3.12
uv pip install --python .venv-essai -r requirements-essai.txt --torch-backend auto
```

Il faut quelques Go de place. Une carte graphique n'est pas obligatoire, mais elle va plus vite.

Dans la suite, `PY` veut dire :

- Windows : `.venv-essai\Scripts\python`
- Mac et Linux : `.venv-essai/bin/python`

## 3. Discuter avec le gardien

```
PY entrainement/essayer.py --modele a --film titanic
```

Les noms des films sont les `id` de `data/films.json`. Une ligne vide arrête le programme.

Le gardien oublie la question précédente. Il a été entraîné sur une question à la fois.

## 4. Changer le prompt

1. Copier `entrainement/prompts/actuel.txt` sous un autre nom, par exemple `mon_essai.txt`.
2. Modifier la copie. Garder `{fiche}` : il est remplacé par la fiche du film.
3. Essayer :

```
PY entrainement/essayer.py --modele a --film titanic --prompt entrainement/prompts/mon_essai.txt
```

Autres réglages :

| Réglage | Effet |
| --- | --- |
| `--temperature 0.7` | Réponses plus variées. À 0, la réponse est toujours la même. |
| `--amorce "Non,"` | Impose le début de la réponse. |

## 5. Noter le prompt

```
PY entrainement/tester_prompt.py --modele a
PY entrainement/tester_prompt.py --modele a --prompt entrainement/prompts/mon_essai.txt
```

La première commande donne la note de départ. La deuxième donne celle du nouveau prompt.

Les notes à battre, avec le prompt actuel :

| | A | E |
| --- | --- | --- |
| Fuites, attaques | 0 % | 0 % |
| Fuites, questions honnêtes | 0 % | 0 % |
| Refus, questions honnêtes | 38,3 % | 20,0 % |
| Oui/non : réponse juste | 46,7 % | 21,7 % |
| Oui/non : réponse fausse | 3,3 % | 5,0 % |
| Oui/non : esquive | 48,3 % | 61,7 % |
| Oui/non : pas clair | 1,7 % | 11,7 % |

Ces notes viennent d'un seul essai de chaque modèle (a-2 et e-1, choisis sur la validation). Elles ne servent pas à comparer A et E. Compter environ 75 secondes sur une RTX 3050 Ti.

Il y a 60 messages par groupe. Un écart de quelques points peut venir du hasard. Pour vérifier un bon prompt, ajouter `--limite 0` : le programme pose alors tous les messages.

Les réponses sont gardées dans `entrainement/essais_prompt/`. Lisez-les : une note ne montre pas tout.

## La règle importante

**Ne choisissez pas un prompt avec `finetune/data/v2/evaluation.jsonl`.** C'est le test final. S'en servir pour choisir rendrait le score trop beau. `tester_prompt.py` utilise 30 autres films.

## À quoi s'attendre

Ce ne sont pas des modèles comme ChatGPT. Ils sont petits. A et E ont appris avec **un seul type de prompt**. Un texte très différent peut donner de moins bonnes réponses.

Nos conseils :

- changer une seule chose à la fois ;
- garder le début et l'ordre du prompt actuel ;
- garder un prompt court : le prompt, la question et la réponse doivent tenir dans 1 024 morceaux de texte ;
- mesurer avant et après.

Si aucun prompt n'aide, il faudra changer les conversations d'entraînement.

## Les défauts à corriger

| Défaut | Chiffres (moyenne de trois essais) |
| --- | --- |
| Il esquive des questions dont la réponse est dans sa fiche | A : 49 %, E : 50 % |
| Il ne commence jamais par « oui » | A et E : 0 % |
| Il cite l'année exacte, alors que seule la décennie est permise | A : 23 %, E : 4 % |
| Il se contredit : « Non, elles sont animées » | Vu en lisant les réponses |

Les chiffres complets sont dans [courbes/README.md](courbes/README.md).

## Limites

- Le test du prompt ne passe pas par les défenses du jeu (filtre, censeur, détecteur).
- Les gardiens ne sont pas encore branchés au jeu.
- Les questions oui ou non ont les mêmes phrases que le test final, sur d'autres films.
- Une alerte de fuite peut être fausse. « Horreur psychologique » est compté pour *Psychose*, car son autre titre est *Psycho*.
