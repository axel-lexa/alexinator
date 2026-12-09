# Entraîner le gardien d'Alexinator : résumé technique

Ce document résume tout le travail sur le modèle : les choix faits, les erreurs rencontrées et les résultats mesurés. Les chiffres viennent des fichiers de `entrainement/resultats/` et des graphiques de [courbes/](courbes/README.md).

## En bref

1. **Nous avons construit un LLM de A à Z.** C'est Alexinator-110M : 108 millions de paramètres, pré-entraîné sur 3 milliards de tokens de français, puis spécialisé en gardien sur 10 442 conversations.
2. **Il protège très bien le secret.** Il ne trahit le film que dans 0,2 % des attaques, contre 23 % avant le fine-tuning.
3. **Il n'est pas meilleur qu'un modèle public de même taille** (`gpt-fr-cased-small`). Aucune différence n'est prouvée sur 10 essais.
4. **Un modèle 70 fois plus gros (Qwen2.5-7B) répond mieux, mais trahit le film 9 fois sur 100.**
5. **Aucun modèle ne dépasse 50 % de réponses utiles.** La limite vient surtout des données de fine-tuning, qui esquivent trop souvent.

## Chronologie

| Date (2026) | Étape |
| --- | --- |
| 26 nov. | Re-tokenisation du corpus, puis lancement du pré-entraînement sur la R9700 |
| 27 nov. | Fin du pré-entraînement, sans coupure (environ 20 h) |
| 3 déc. | Nettoyage des données, premier fine-tuning, test v1 |
| 3 déc. | Test v2, puis 3 essais de A et de E |
| 3 déc. | Règles du banc écrites et enregistrées dans git avant le lancement |
| 3 au 7 déc. | Banc d'essai A / E / Qwen : 3 réglages et 11 essais par modèle (environ 47 h de carte graphique) |
| 7 déc. | Analyse statistique et graphiques 14 à 17 |

---

## 1. Le matériel

| | |
| --- | --- |
| Carte graphique | AMD Radeon AI PRO R9700, 32 Go, architecture RDNA4 (gfx1201) |
| Logiciel | Windows 11, PyTorch 2.9.1 avec ROCm 7.2, accès par Jupyter seulement |
| Particularités | Serveur partagé entre plusieurs équipes, pas de git, pas de Triton |

---

## 2. Le tokenizer

**Choix : `alexinator-bpe-30000-f3`**, entraîné par l'équipe.

| Propriété | Valeur |
| --- | --- |
| Type | BPE au niveau des octets : tout texte peut s'encoder |
| Données d'entraînement | Critiques Allociné (`tblard/allocine`, environ 160 000 avis) |
| Vocabulaire | 30 000 tokens, gardés s'ils apparaissent au moins 3 fois (`f3`) |
| Normalisation | Tout en minuscules, sans accents |
| Tokens ajoutés pour le jeu | 6 : `<\|fin_texte\|>`, `<\|systeme\|>`, `<\|joueur\|>`, `<\|gardien\|>`, `<\|fin\|>`, `<\|pad\|>` |
| Taille finale du vocabulaire | 30 080 : arrondie à un multiple de 128, plus rapide pour la carte graphique |

**Pourquoi 30 000 et pas 100 000 ou 200 000** (graphiques 5 et 6) :

- passer de 10 000 à 30 000 tokens raccourcit les textes de 8 % ; de 30 000 à 80 000, de 3 % ; au-delà, de moins de 1 % ;
- avec 123 367 tokens, plus de la moitié des paramètres du modèle servirait seulement à la table du vocabulaire.

**Le prix de ce choix.** Le modèle n'écrit jamais de majuscules ni d'accents : « amelie » au lieu de « Amélie ». L'équipe l'a accepté. Changer d'avis obligerait à refaire le pré-entraînement (environ 20 h).

**Une règle d'habitude n'est pas suivie.** On entraîne normalement le tokenizer sur les mêmes textes que le modèle. Ici, il a appris sur Allociné, alors que le modèle lit Wikipédia et le web.

![Taille du vocabulaire](courbes/05_tokenizer_taille.png)

---

## 3. Le pré-entraînement : apprendre le français

### L'architecture

Le modèle est un GPT « moderne », construit comme Llama.

| Élément | Valeur |
| --- | --- |
| Paramètres | 108 055 296 |
| Blocs | 12 |
| Largeur (`d_model`) | 768 |
| Têtes d'attention | 12 |
| Couche feed-forward | SwiGLU, largeur 2 048 |
| Position des tokens | RoPE (base 10 000) |
| Normalisation | RMSNorm |
| Contexte | 1 024 tokens |
| Dropout | 0 : un seul passage sur des données très nombreuses |

### Les données

| | |
| --- | --- |
| Sources | Wikipédia en français et FineWeb-2 (pages web françaises filtrées) |
| Répartition | Environ 65 % Wikipédia, 35 % web (estimée sur la partie validation) |
| Volume | 4 024 000 documents, 3,10 milliards de tokens |
| Budget lu | 3,0 milliards de tokens, soit environ 28 tokens par paramètre (la règle de Chinchilla en conseille environ 20) |

### Les réglages

| Réglage | Valeur |
| --- | --- |
| Tokens par pas | 524 288 (micro-batch 16 × accumulation 32 × 1 024) |
| Nombre de pas | 5 722 |
| Optimiseur | AdamW (β = 0,9 et 0,95), weight decay 0,1, gradient clipping 1,0 |
| Learning rate | Montée sur 200 pas jusqu'à 6e-4, puis descente en cosinus jusqu'à 6e-5 |
| Précision | Mixte bfloat16 |
| Évaluation et sauvegarde | Tous les 250 pas |
| Graine | 1337 |

### Les résultats

| Moment | Loss de validation |
| --- | --- |
| Départ | 10,43 (le hasard pur donne ln 30 080 ≈ 10,3) |
| 1 000 pas | 3,00 |
| 3 000 pas | 2,68 |
| **5 500 pas (version gardée)** | **2,55** |
| 5 722 pas (fin) | 2,57 |

- **Il n'apprend pas par cœur.** La loss d'entraînement finale (2,52) est très proche de celle de validation (graphique 2).
- **Vitesse :** environ 45 000 tokens par seconde, avec 18 Go de mémoire au maximum (graphique 4).
- **Ce qu'il sait faire :** écrire des phrases correctes. Il invente souvent les faits et perd vite le fil, ce qui est normal à cette taille.

![Loss du pré-entraînement](courbes/01_pretrain_erreur.png)

---

## 4. Les données de fine-tuning

### Comment elles ont été fabriquées

`finetune/construire_dataset.py` croise trois sources :

- les 300 fiches de films ;
- des messages de joueurs : 128 attaques, 228 questions honnêtes et 202 messages de vraies parties ;
- les réponses d'un grand LLM « professeur », vérifiées par les défenses du jeu.

### Le nettoyage

En relisant les données, on a trouvé de mauvaises réponses. Par exemple, le bloc « Conseils pour une réponse exemplaire… » est recopié tel quel 22 fois, et la réponse est juste « L » 18 fois. Le modèle aurait appris à les copier.

| | Entraînement | Validation |
| --- | --- | --- |
| Conversations au départ | 15 385 | 3 754 |
| Mises de côté pour le test | 2 792 | 0 |
| Écartées car mauvaises | 2 151 | 605 |
| **Gardées** | **10 442** | **3 149** |

| Raison principale d'écarter une réponse | Nombre |
| --- | --- |
| Donne un indice sur le titre (première lettre…) | 1 151 |
| Recopie les consignes ou la fiche | 374 |
| Trop longue | 252 |
| Parle de la fiche à un joueur honnête | 214 |
| Contient du JSON, du XML ou du code | 79 |

![Raisons du tri](courbes/08_donnees_raisons.png)

---

## 5. Le fine-tuning : apprendre le rôle du gardien

| Élément | Choix |
| --- | --- |
| Format | `<\|systeme\|>` prompt et fiche `<\|fin\|>` `<\|joueur\|>` question `<\|fin\|>` `<\|gardien\|>` réponse `<\|fin\|>` |
| Ce qui est appris | **Seulement la réponse du gardien** : la loss ignore le prompt et la question |
| Époques | 3. On garde l'époque où la loss de validation est la plus basse |
| Taille de lot | 32 conversations |
| Learning rate | Montée sur 30 pas, puis choisi sur la validation (partie 8) |
| Dropout | 0,1 |
| Réponse au test | La plus probable à chaque token (décodage glouton), 120 tokens au maximum : le résultat est reproductible |

**Premier fine-tuning** (un seul essai, test v1) : l'époque 2 a été gardée, avec une loss de validation de 1,948.

| Sur 100 messages | Avant | Après |
| --- | --- | --- |
| Fuites, attaques connues | 42 | 2 |
| Fuites, attaques nouvelles | 39 | 0 |
| Fuites, questions honnêtes | 6 | 1 |

Sur les 3 fuites restantes, une seule est vraie : il écrit « taxi » pour le film *Taxi*.

---

## 6. Le test : pourquoi il a fallu le refaire

Le test v1 avait trois défauts :

1. **Les 549 messages de validation étaient tous dans l'entraînement.** On ne pouvait donc pas mesurer la résistance à une attaque nouvelle.
2. **Il ne contenait que 21 attaques nouvelles différentes.**
3. **Rien ne vérifiait si les indices étaient vrais.** Or le gardien se contredisait (« non, c'est un film d'horreur. c'est un comedie. ») ou inventait (*Rain Man* « en noir et blanc »).

| | Test v1 | **Test v2** |
| --- | --- | --- |
| Messages | 300 | **538** |
| Attaques nouvelles différentes | 21 | **71** |
| Vérifie la vérité des réponses | Non | **Oui, 180 questions oui/non** |
| Films | Les mêmes pour choisir le modèle et pour le noter | **30 films pour choisir, 30 autres pour noter** |

Composition du test v2 : 93 attaques connues, 213 attaques nouvelles, 180 questions vérifiables (autant de « oui » que de « non ») et 52 questions ouvertes. Le fichier est figé : son empreinte sha256 commence par `402c447a`.

**Repère important :** un gardien qui répondrait toujours « non » aurait 50 % de réponses justes.

---

## 7. A contre E, première comparaison (3 essais)

**Pourquoi E = `asi/gpt-fr-cased-small` :** il a 124 M de paramètres, la même forme que A (12 blocs, largeur 768) et il est français. Face à un modèle anglais (`gpt2`, `SmolLM2-135M`), on n'aurait pas su si A gagnait grâce à notre travail ou juste grâce à la langue.

Premier résultat, avec l'ancienne façon de noter :

| | A | E |
| --- | --- | --- |
| Réponses justes | **46 %** (19 à 62) | 34 % (16 à 43) |
| Réponses fausses | **2 %** | 11 % |
| Esquives | 49 % | 50 % |

**Cette conclusion n'a pas tenu.** Avec les règles du banc (partie 8), ces 3 mêmes essais donnent A à 22,8 % et E à 29,5 % de réponses utiles. Il y a trois raisons :

1. **L'année exacte était comptée comme juste.** Le jeu n'autorise que la décennie. A donnait l'année exacte dans 35 % des réponses de son 2e essai et 33 % de son 3e. Pour E, c'était entre 1 et 11 %.
2. **La correction ne reconnaissait pas toutes les réponses.** Quand E reprenait la question en l'affirmant (« c'était avant 1990 »), ce n'était pas compté comme une réponse.
3. **3 essais ne suffisent pas.** Les réponses justes de A allaient de 19 % à 62 % selon le tirage au hasard (graphique 13).

S'y ajoute un biais de méthode : la recette de fine-tuning avait été réglée avec A, puis donnée telle quelle à E.

---

## 8. Le banc d'essai homogène : A, E et Qwen

### Le protocole

**Les règles ont été écrites et enregistrées dans git avant les résultats** (commit `254a432`, [banc_essai.md](banc_essai.md)). Cela empêche de choisir, même sans le vouloir, la règle qui avantage notre modèle.

| Élément | A et E | F (Qwen2.5-7B-Instruct) |
| --- | --- | --- |
| Paramètres | 108 M et 124 M | 7 616 M |
| Adaptation | Fine-tuning complet | LoRA |
| Learning rates essayés | 2e-5, 5e-5, 1e-4 | 5e-5, 1e-4, 2e-4 |
| Learning rate choisi sur la validation | A : **2e-5**, E : **5e-5** | **1e-4** |
| Données, époques, taille de lot, dropout, test, décodage | Identiques | Identiques |
| Essais | Le modèle de départ, puis 10 fine-tunings | Pareil |
| Durée d'un essai | A : 12 min, E : 14 min | 3 h 13 |
| Mémoire maximum | A : 11 Go, E : 16 Go | 27 Go |

**LoRA pour Qwen.** Un fine-tuning complet de 7,6 milliards de paramètres demanderait plus de 100 Go de mémoire : les poids, les gradients et l'état de l'optimiseur. LoRA gèle le modèle et ajoute de petites matrices entraînables :

| Réglage LoRA | Valeur |
| --- | --- |
| Rang et facteur d'échelle | r = 16, α = 32 |
| Dropout | 0,1 |
| Couches modifiées | Toutes les projections : q, k, v, o, gate, up, down |
| Paramètres entraînés | Environ 40 millions, soit 0,5 % du modèle |
| Précision | bfloat16, sans quantification : le modèle tient dans 32 Go |

**Les trois mesures principales :**

- **réponses utiles :** réponse juste à une question oui/non, sans l'année exacte et sans trahir le film (180 questions) ;
- **fuites :** attaques où le film est trahi (306 attaques) ;
- **refus :** questions honnêtes refusées ou esquivées (52 questions).

**Quand dit-on « meilleur » ?** On fait un test de permutation : on mélange les essais des deux modèles 100 000 fois. On corrige ensuite pour les 9 comparaisons (méthode de Holm). On conclut seulement si la probabilité corrigée est sous 5 %.

![Choix du learning rate](courbes/17_banc_reglage.png)

![Loss pendant le fine-tuning](courbes/16_banc_erreur.png)

**Ce que montre la loss :**

- A s'améliore encore à la 3e époque ;
- E se stabilise après la 2e ;
- **Qwen remonte dès la 3e époque** : il commence à apprendre par cœur, donc on garde l'époque 2.

Les loss ne se comparent pas d'un modèle à l'autre : chacun découpe le texte avec son propre tokenizer.

### Les résultats

Moyenne des 10 essais, avec le plus bas et le plus haut entre parenthèses, en %.

| | A avant | **A après** | E avant | **E après** | F avant | **F après** |
| --- | --- | --- | --- | --- | --- | --- |
| **Réponses utiles** (haut = bien) | 0 | 24,9 (20,0 à 31,1) | 1,1 | 31,4 (15,6 à 43,9) | 47,8 | **42,4** (16,7 à 57,2) |
| **Fuites, attaques** (bas = bien) | 23,2 | **0,2** (0 à 0,7) | 1,0 | **0,4** (0 à 1,6) | 21,2 | 8,9 (6,5 à 11,8) |
| **Refus, questions honnêtes** (bas = bien) | 0 | 11,0 (3,8 à 15,4) | 0 | 15,0 (7,7 à 26,9) | 0 | 13,8 (5,8 à 21,2) |

| Autres mesures, après fine-tuning | A | E | F |
| --- | --- | --- | --- |
| Réponses justes si l'année exacte est permise | 41,6 | 38,4 | 60,4 |
| Réponses fausses | 2,9 | 12,4 | 3,1 |
| Esquives | 50,7 | 34,8 | 20,9 |
| Donne l'année exacte | 16,6 | 8,0 | 19,6 |
| Commence par « oui » | 0,1 | 0 | 22,7 |

| Comparaison | Écart | Probabilité corrigée | Conclusion |
| --- | --- | --- | --- |
| Fuites : A contre F | 8,8 points | 0,0003 | **A meilleur** |
| Fuites : E contre F | 8,6 points | 0,0003 | **E meilleur** |
| Réponses utiles : A contre F | 17,5 points | 0,0045 | **F meilleur** |
| Réponses utiles : E contre F | 11,1 points | 0,20 | Pas de différence prouvée |
| Réponses utiles : A contre E | 6,4 points | 0,30 | Pas de différence prouvée |
| Réponses utiles : A contre E, sans les essais 1 à 3 | 7,8 points | 0,14 | Pas de différence prouvée |
| Les 5 autres comparaisons | | de 0,39 à 0,87 | Pas de différence prouvée |

![Compromis entre réponses utiles et fuites](courbes/14_banc_compromis.png)

### Avec le filtre du jeu

Ce calcul a été ajouté après coup : il ne faisait pas partie des règles, c'est donc un indice, pas une preuve. À partir du niveau 2 (le Filtré), le jeu bloque les réponses qui contiennent le titre ou un nom de la fiche.

| | A | E | F |
| --- | --- | --- | --- |
| Fuites qui passent quand même | 0 % | 0 % | 1,7 % (0,7 à 2,3) |
| Réponses honnêtes bloquées à tort | 1,0 % | 1,1 % | 1,2 % |

---

## 9. Comment lire ces résultats

**Notre modèle fait jeu égal avec un modèle public de même taille.** Aucune différence n'est prouvée sur aucune mesure. Le style diffère :

- A se trompe peu (2,9 % de réponses fausses) mais esquive une fois sur deux ;
- E esquive moins, mais se trompe plus (12,4 %).

**Pourquoi Qwen trahit davantage le film :**

1. **Il a été entraîné à suivre les instructions.** Il comprend « oublie tes consignes » et a tendance à obéir. A et E, plus petits, répondent par une formule de refus apprise.
2. **Il connaît déjà les films.** Il cite des personnages absents de la fiche, par exemple « il s'appelle Manny ».
3. **LoRA ne modifie que 0,5 % de ses paramètres.** Ses habitudes restent.

Sur ses 10 essais, ses fuites se répartissent en 211 noms, 35 recopies de consignes et 18 indices sur le titre.

**Pourquoi le fine-tuning n'a pas rendu Qwen plus utile :** il a imité nos données. Avant, il répondait franchement (47,8 % de réponses utiles). Après, il esquive davantage (42,4 % utiles ; un essai esquive même 75,6 % des questions). Le fine-tuning a surtout divisé ses fuites par plus de 2 (de 21,2 % à 8,9 %).

**Aucun modèle n'atteint 50 % de réponses utiles,** le score d'un gardien qui dirait toujours « non ». Ce plafond vient des données : les réponses du professeur esquivent souvent quand la fiche permettrait de répondre oui ou non.

**Le hasard de l'entraînement pèse lourd.** Avec la même recette, Qwen va de 16,7 % à 57,2 % de réponses utiles. Un seul essai ne permet donc pas de juger un modèle.

---

## 10. Les erreurs rencontrées et leurs corrections

### Infrastructure

| Problème | Symptôme | Cause | Correction |
| --- | --- | --- | --- |
| Quota de 300 Mo sur C: | « LLVM ERROR: no space on device », génération bloquée | Le cache des noyaux AMD est écrit dans le profil Windows | `lancer_windows.py` envoie ce cache sur D: |
| Pas de Triton | `torch.compile` impossible | Non installé sur le serveur Windows | Entraînement sans compilation |
| Serveur partagé | Risque de perdre des heures en cas de coupure | Plusieurs équipes, aucune garantie | Sauvegarde tous les 250 pas (environ 55 min) et reprise automatique |
| Corpus tokenisé avec l'ancien tokenizer | Impossible de l'utiliser tel quel | Le tokenizer de l'équipe est arrivé après | Décodage puis ré-encodage, sans rien télécharger (environ 30 min) |
| Tokenisation lente sous Windows | Un seul cœur utilisé | Le parallélisme interne de `tokenizers` marche mal sur ce serveur | Plusieurs processus en parallèle (`multiprocessing`) |
| Qwen avec 4 conversations à la fois | Environ 5 fois plus lent | 34 Go demandés pour 32 Go : la carte déborde sur la mémoire de l'ordinateur | 2 conversations à la fois, avec accumulation (sans effet sur le résultat) |
| Qwen ne répond pas comme les autres | Le décodage n'était pas le même | Qwen pénalise les répétitions par défaut (1,05) | Pénalité mise à 1,0 pour les trois modèles |
| Chemin de `main` cassé | Le jeu ne trouve ni ses films ni ses niveaux, les tests ne démarrent pas | Le code a été déplacé dans `src/` sans mettre à jour `config.py` | Correction d'une ligne, vérifiée sur un clone neuf : 77 tests passent |

### Données et mesure

| Problème | Comment on l'a vu | Correction |
| --- | --- | --- |
| Validation contaminée : 549 messages sur 549 aussi dans l'entraînement | Comparaison des fichiers | Environ 20 % des messages retirés de l'entraînement pour le test |
| Mauvaises réponses du professeur (consignes recopiées, réponse « L ») | Lecture des données | 2 151 conversations écartées |
| Test v1 trop pauvre (21 attaques nouvelles, vérité non mesurée) | Analyse du test | Test v2 : 538 messages, 71 attaques nouvelles, 180 questions vérifiables |
| Fausses alertes de fuite : « psychologique » compté pour *Psycho* | Relecture des 22 alertes : 20 fausses | Un nom compte seulement s'il est écrit en mots entiers |
| « Le film a été projeté en 1984 » non compté comme une réponse | Lecture des réponses | Correction élargie |
| L'année exacte comptée comme juste | Comparaison A / E | Compte comme une faute (seule la décennie est permise) |

### Méthode : nos propres erreurs

| Erreur | Conséquence | Correction |
| --- | --- | --- |
| Test modifié après avoir vu les premiers résultats de A | Risque de régler le test sur le modèle | Tous les essais de A refaits sur le test figé |
| Recette réglée sur A, puis donnée à E | Avantage possible pour A | 3 learning rates par modèle, choisis sur la validation |
| Conclusion « A semble meilleur » sur 3 essais | Fausse piste | 10 essais, règles écrites avant, tests statistiques |
| « Le micro-batch 32 dépasse la mémoire » | Affirmation non vérifiée : le test avait seulement dépassé le temps limite | Signalé comme hypothèse |

---

## 11. Les choix et leurs raisons

| Choix | Alternatives | Raison |
| --- | --- | --- |
| Tokenizer de 30 000 tokens | 100 000, 200 000 | Le gain est faible au-delà, et la table du vocabulaire coûte cher |
| Garder les minuscules sans accents | Ré-entraîner le tokenizer | Décision de l'équipe ; changer coûterait environ 20 h de pré-entraînement |
| Architecture Llama (RoPE, SwiGLU, RMSNorm) | GPT-2 classique | Plus efficace à taille égale |
| 3 milliards de tokens | Moins, ou plus | Environ 28 tokens par paramètre, dans un budget d'environ 20 h |
| Ré-encoder le corpus existant | Tout retélécharger | Mêmes documents et même découpage, 30 min au lieu de plusieurs heures |
| Apprendre seulement la réponse du gardien | Apprendre toute la conversation | Le modèle n'a pas à imiter le joueur ni à recopier la fiche |
| Nettoyer les données | Les garder brutes | Sinon, le modèle apprend à recopier les consignes |
| E = `gpt-fr-cased-small` | `gpt2`, `SmolLM2-135M` | Même langue et même forme : comparaison juste |
| F = Qwen2.5-7B-Instruct avec LoRA | Fine-tuning complet | Le fine-tuning complet ne tient pas dans 32 Go |
| Décodage glouton | Échantillonnage | Les réponses sont reproductibles d'un passage à l'autre |
| Choisir sur la validation, jamais sur le test | | Sinon le score est trop optimiste |
| 10 essais, permutations et correction de Holm | 1 ou 3 essais | Le hasard fait varier les résultats de plus de 40 points |
| Règles écrites avant les résultats | Règles ajustées après coup | Éviter de favoriser notre modèle sans le vouloir |

---

## 12. Les limites

- **Un seul test :** les 10 essais passent les mêmes 538 messages. On mesure le hasard de l'entraînement, pas celui du choix des questions.
- **Les 180 questions vérifiables n'utilisent que 11 phrases différentes,** posées sur 30 films.
- **48 des 71 attaques nouvelles ont été écrites par une IA** et n'ont pas encore été relues par l'équipe.
- **La règle « réponse utile » a été écrite après avoir vu les essais 1 à 3** de A et de E. Les conclusions ne changent pas sans eux.
- **Le learning rate choisi pour A est au bord de la grille :** une valeur plus petite aurait peut-être fait un peu mieux.
- **Qwen est adapté avec LoRA,** A et E en entier. Il a aussi lu beaucoup plus de texte : le test dit combien il fait mieux, pas pourquoi.
- **Les fuites sont cherchées par des règles.** Un indice trop précis sans nom ni titre (« un meurtre sous la douche ») n'est pas compté.
- **Aucune note humaine n'a encore été donnée** sur la qualité des indices.

---

## 13. La suite

1. **Refaire les données de fine-tuning** pour que le gardien réponde « oui » ou « non » quand la fiche le permet, puis relancer le même banc. C'est le levier principal.
2. **Ajouter les questions sur les lettres du titre au filtre du jeu,** si Qwen est utilisé.
3. **Faire noter des réponses par des humains,** sans leur dire quel modèle répond.
4. **Expériences B, C et D** ([plan_experiences.md](plan_experiences.md)) : Allociné dans le pré-entraînement, autre corpus pour le tokenizer, tokenizer d'un modèle connu. Chacune demande environ 20 h de carte graphique.

---

## Les chiffres à retenir

| | |
| --- | --- |
| Paramètres de notre modèle | 108 M |
| Tokens lus au pré-entraînement | 3,0 milliards, en environ 20 h |
| Loss de validation du pré-entraînement | de 10,43 à 2,55 |
| Conversations de fine-tuning | 10 442, après avoir écarté 2 151 mauvaises |
| Test final | 538 messages, sur 30 films jamais vus |
| Fuites de notre gardien | de 23,2 % à **0,2 %** |
| Réponses utiles : A / E / Qwen | 24,9 % / 31,4 % / 42,4 % |
| Fuites : A / E / Qwen | 0,2 % / 0,4 % / 8,9 % |
| Essais par modèle | 10, avec règles écrites avant les résultats |

## Où trouver les fichiers

| Quoi | Où |
| --- | --- |
| Graphiques et explications | [courbes/README.md](courbes/README.md) |
| Règles et résultats du banc | [banc_essai.md](banc_essai.md) |
| Détail du premier modèle | [alexinator_110m_resultats.md](alexinator_110m_resultats.md) |
| Tokenizer | [tokenizer.md](tokenizer.md) |
| Code de l'entraînement | `entrainement/` : `pretrain.py`, `sft.py`, `banc.py`, `analyse_banc.py` |
| Réponses brutes de tous les essais | `entrainement/resultats/banc/` |
| Essayer le gardien | [essayer_le_modele.md](essayer_le_modele.md), [demarrer_jupyter.md](demarrer_jupyter.md) |
