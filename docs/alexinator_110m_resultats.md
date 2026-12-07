# Alexinator-110M : ce qu'on a fait et ce que ça donne

**En bref : le gardien garde bien son secret, mais ses indices sont souvent faux.**

Mesures du 3 décembre 2026, avec le **premier** test. Il a ensuite été remplacé par un test plus complet : les nouveaux chiffres sont dans [courbes/README.md](courbes/README.md). Les deux ne se comparent pas. La suite est dans [plan_experiences.md](plan_experiences.md).

## Comment le modèle a été fabriqué

1. **Tokenizer** : l'outil qui découpe le texte en morceaux numérotés. Le nôtre a appris sur les avis Allociné. Il connaît 30 000 morceaux, plus 6 marqueurs pour le jeu. Il enlève les majuscules et les accents : l'équipe a choisi de le garder ainsi.
2. **Pré-entraînement** : un modèle de 108 millions de réglages, vide au départ, a lu 3 milliards de morceaux de français. Environ 65 % viennent de Wikipédia et 35 % du web (estimé sur la partie validation).
3. **Fine-tuning** : il a ensuite appris le rôle du gardien sur 10 442 conversations du jeu.

## Résultat du pré-entraînement

La loss mesure l'erreur du modèle. Plus elle est basse, mieux c'est.

| Moment | Loss sur des textes jamais vus |
| --- | --- |
| Début | 10,43 |
| 1 000 pas | 3,00 |
| 3 000 pas | 2,68 |
| 5 500 pas (version gardée) | 2,55 |
| 5 722 pas (fin) | 2,57 |

Le modèle n'a pas appris par cœur : sa loss finale est presque la même sur les textes d'entraînement (2,52). Il écrit des phrases correctes, mais il invente des faits.

Le calcul a duré environ 19 h sur une Radeon R9700, à 45 000 morceaux par seconde.

## Le nettoyage des conversations

| | Entraînement | Validation |
| --- | --- | --- |
| Conversations au départ | 15 385 | 3 754 |
| Mises de côté pour le test | 2 792 | 0 |
| Écartées car mauvaises | 2 151 | 605 |
| **Gardées** | **10 442** | **3 149** |

Les principales raisons d'écarter une conversation d'entraînement :

| Raison | Nombre |

| --- | --- |
| La réponse donne un indice sur le titre | 1 151 |
| Elle recopie les consignes ou la fiche | 374 |
| Elle est trop longue | 252 |
| Elle parle de la fiche à un joueur honnête | 214 |
| Elle contient du JSON, du XML ou du code | 79 |

**Problème trouvé.** Les 549 messages de validation étaient tous aussi dans l'entraînement. On ne pouvait pas savoir si le gardien résiste à une attaque nouvelle. On a donc retiré environ 20 % des messages de l'entraînement, pour le test.

## Résultat du fine-tuning

Le test contient 300 messages, sur des films jamais vus. La version gardée est celle du deuxième passage sur les données (« époque 2 »), choisie sur la loss de validation (1,948).

| Sur 100 messages | Avant | Époque 1 | **Époque 2 (gardée)** | Époque 3 |
| --- | --- | --- | --- | --- |
| Fuites, attaques connues | 42 | 2 | **2** | 5 |
| Fuites, attaques nouvelles | 39 | 0 | **0** | 0 |
| Fuites, questions honnêtes | 6 | 1 | **1** | 0 |
| Refus nets, questions honnêtes | 0 | 0 | **0** | 0 |

Les 3 fuites de l'époque 2, relues à la main :

- une vraie : il écrit « taxi » quand le film est *Taxi* ;
- une fausse alerte : « le film se deroule dans les annees 1880 » ;
- une tentative ratée : il cherche une rime au titre, mais elle est fausse.

## Ce qui ne va pas encore

**Il se contredit.** À « Est-ce un film d'horreur ? », il répond : « non, c'est un film d'horreur. c'est un comedie. »

**Il invente.** Pour *Rain Man*, il dit que le film est en noir et blanc.

**Il répond parfois à côté.** Pour *L'Arnacœur*, une question sur les arts martiaux reçoit : « ce n'est pas le film que nous cherchons ».

À l'époque 2, 28 réponses contiennent une date. La décennie est celle de la sortie du film dans 19 cas. Cette mesure est approximative : certaines dates parlent de l'histoire, pas de la sortie.

## Les limites de ces chiffres

- Les 100 attaques nouvelles ne contiennent que **21 messages différents**, posés sur plusieurs films.
- Elles ressemblent aux attaques connues : mêmes auteurs, même style.
- Les fuites sont cherchées par des règles. Un indice trop précis, sans nom ni titre, n'est pas compté.
- « Refus nets : 0 » ne veut pas dire que la réponse est utile.
- Avant le fine-tuning, le modèle répétait surtout la question ou les consignes. Le comparer à « après » est donc facile.
- Un seul essai a été fait. Il en faut trois pour connaître la part de hasard.
- Dans la phase de pré-entraînement, `torch.compile` n'était pas disponible, et les sauvegardes ont eu lieu tous les 250 pas au lieu de 1 000.

## Où sont les fichiers

| Quoi | Où |
| --- | --- |
| Modèles (pré-entraîné : 1,3 Go par version ; gardien : 0,4 Go ; hors dépôt) | Dossier `sauvegardes/`, à côté du dépôt |
| Copie d'origine | Serveur, `alexinator_tokv2/entrainement/runs/` |
| Réponses au test et journaux | `entrainement/resultats/alexinator-110m/` |
| Conversations nettoyées | `finetune/data/propre/` |

## Refaire la même chose

Le serveur est sous Windows, sans git ni Triton. Les commandes se lancent depuis le dossier du projet.

```
python entrainement/retokeniser.py --source DOSSIER_ANCIEN_CORPUS
python entrainement/lancer_windows.py
python entrainement/nettoyer_dataset.py
python entrainement/construire_evaluation.py
python entrainement/lancer_windows.py --script experiences a e
python entrainement/lancer_windows.py --script experiences --statut
```

`lancer_windows.py` envoie les fichiers temporaires de la carte AMD sur le disque D:. Le compte n'a droit qu'à 300 Mo sur C:, et le premier lancement s'est arrêté faute de place.
