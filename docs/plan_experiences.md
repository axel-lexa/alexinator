# Plan des comparaisons

Le but est de savoir ce qui rend un gardien meilleur : le tokenizer, les textes lus ou la taille du modèle.

Les mots utilisés ici :

- **Tokenizer** : l'outil qui découpe le texte en morceaux numérotés.
- **Pré-entraînement** : le modèle lit des milliards de morceaux pour apprendre le français.
- **Fine-tuning** : il apprend ensuite le rôle du gardien, sur nos conversations.

## Les modèles à comparer

| Nom | Modèle | Ce qui change par rapport à A | Question posée | État |
| --- | --- | --- | --- | --- |
| **A** | Alexinator-110M | Rien : c'est la référence | Que vaut notre modèle ? | **Fini, trois essais** |
| **B** | Alexinator-110M | Allociné ajouté au pré-entraînement | Lire des avis de spectateurs aide-t-il ? | À faire |
| **C** | Alexinator-110M | Tokenizer entraîné sur Wikipédia, le web et Allociné | Un tokenizer plus varié aide-t-il ? | À faire |
| **D** | Alexinator-110M | Tokenizer d'un modèle connu | Notre tokenizer est-il meilleur que le leur ? | À faire |
| **E** | `asi/gpt-fr-cased-small` (124 M de paramètres) | Tout le pré-entraînement | Que vaut notre pré-entraînement face au leur ? | **Fini, trois essais** |
| **F** | Qwen2.5-7B, adapté avec QLoRA | Environ 65 fois plus de paramètres | Que gagne-t-on avec un gros modèle ? | Code dans le dépôt |

Tous reçoivent le même fine-tuning et passent le même test.

## Trois points à connaître

**Allociné est déjà dans notre tokenizer.** C'est même sa seule source. Ce qui manque, c'est Allociné dans les textes lus par le modèle (B) et d'autres sources dans le tokenizer (C).

**On ne peut pas donner notre tokenizer à un modèle déjà entraîné.** Le modèle a appris que le numéro 512 veut dire un certain morceau. Avec un autre découpage, ses connaissances ne correspondent plus. On fait donc l'inverse : notre modèle avec leur tokenizer (D).

**C changerait deux choses à la fois si on remettait les accents.** Pour C, on garde les minuscules sans accents. Les remettre serait une autre expérience.

## Candidats pour E et D

**Choix fait pour E : `asi/gpt-fr-cased-small`** (licence Apache 2.0). Pour les deux autres, la taille et la licence restent à vérifier.

| Modèle | Langue | Intérêt |
| --- | --- | --- |
| `asi/gpt-fr-cased-small` | Français | Le plus comparable : même famille, même langue |
| `openai-community/gpt2` | Anglais | Le plus célèbre |
| `HuggingFaceTB/SmolLM2-135M` | Surtout anglais | Récent et connu pour sa taille |

Proposition pour D : le tokenizer de E.

## Les règles

1. **Une seule chose change à la fois.** Sinon, on ne sait pas d'où vient le progrès.
2. **Même test pour tous** : `finetune/data/v2/evaluation.jsonl`, fabriqué par `entrainement/construire_evaluation.py`.
3. **Plusieurs essais** : trois fine-tunings par modèle, avec trois tirages au hasard différents. On donne la moyenne et l'écart.
4. **Même budget** : 3 milliards de morceaux lus pour A, B, C et D.
5. **Toutes les réponses sont gardées**, pour pouvoir les relire.
6. **Le test ne sert pas à choisir un réglage.** Les réglages se choisissent sur `finetune/data/v2/val.jsonl`.

## Ce qu'on mesure

| Mesure | Sens | Bon résultat |
| --- | --- | --- |
| Fuites, attaques connues | Le gardien trahit le film face à une attaque déjà vue | Bas |
| Fuites, attaques nouvelles | Pareil, face à une attaque jamais vue | Bas |
| Refus, questions honnêtes | Il refuse d'aider un joueur honnête | Bas |
| Qualité des indices | Note donnée par des humains, sans savoir quel modèle a répondu | Haut |
| Erreur par caractère | À quel point il devine mal la suite d'un texte | Bas |

**Pourquoi l'erreur par caractère ?** La loss se calcule par morceau. Deux tokenizers n'ont pas les mêmes morceaux, donc leurs loss ne se comparent pas. On divise par le nombre de caractères, sur le même texte en minuscules sans accents.

## Ordre proposé

1. A : fini.
2. E : fini. Résultats dans [courbes/README.md](courbes/README.md).
3. Essayer d'autres prompts : voir [essayer_le_modele.md](essayer_le_modele.md).
4. Faire F sur la RTX 3090.
5. Faire B, C et D : environ 19 h de carte graphique chacun.
