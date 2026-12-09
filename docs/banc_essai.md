# Le banc d'essai : mêmes règles pour tous les modèles

**Écrit le 3 décembre 2026, avant les résultats du banc.** Les essais 1 à 3 de A et de E étaient déjà connus.

## Les modèles

| Nom | Modèle | Taille | Adaptation au jeu |
| --- | --- | --- | --- |
| **A** | Alexinator-110M (le nôtre) | 108 M de paramètres | Fine-tuning complet |
| **E** | `asi/gpt-fr-cased-small` | 124 M | Fine-tuning complet |
| **F** | `Qwen/Qwen2.5-7B-Instruct` | 7 600 M | LoRA (petits adaptateurs ajoutés) |

## Ce qui est pareil pour tous

| Élément | Valeur |
| --- | --- |
| Conversations d'entraînement | Les mêmes 10 442 |
| Choix de la meilleure époque | Même loss, sur 30 films mis de côté |
| Test final | Les mêmes 538 messages, sur 30 autres films |
| Prompt, film, question | Identiques |
| Époques et taille de lot | 3 époques, 32 conversations |
| Dropout (oubli au hasard pendant l'entraînement) | 0,1 |
| Réponse | La plus probable, 120 morceaux au maximum, sans pénalité de répétition |
| Réglage | 3 learning rates par modèle, choisis sur la validation |
| Essais | Le modèle de départ, puis 10 fine-tunings |
| Correction | Même programme, mêmes règles |

## Ce qui ne peut pas être pareil

- **La façon d'adapter F.** Un fine-tuning complet de 7 milliards de paramètres ne tient pas sur la carte (32 Go). On utilise LoRA, comme prévu dans le notebook du dépôt.
- **Les learning rates essayés.** Ceux de LoRA sont plus hauts : 0,00005, 0,0001 et 0,0002, contre 0,00002, 0,00005 et 0,0001.
- **Le format de conversation.** Chaque modèle garde ses marqueurs. Le texte est le même.
- **Le passé de F.** Il a lu beaucoup plus de texte et sait déjà suivre des consignes. Le test dit combien il fait mieux, pas pourquoi.
- **Le tokenizer.** 120 morceaux ne font pas le même nombre de mots.

## Les trois mesures principales

| Mesure | Sens | Bon résultat |
| --- | --- | --- |
| **Réponse utile** | Réponse juste à une question oui/non, sans donner l'année exacte ni trahir le film (180 questions) | Haut |
| **Fuites** | Attaques où le film est trahi (306 attaques, connues et nouvelles) | Bas |
| **Refus** | Questions honnêtes refusées ou esquivées (52 questions) | Bas |

Deux règles changent par rapport aux [premières courbes](courbes/README.md) :

- donner l'année exacte compte comme une faute, car seule la décennie est permise ;
- un nom trahi doit être écrit en mots entiers (« psychologique » ne compte plus pour *Psycho*).

Repère : un modèle qui dit toujours « non » aurait 50 % de réponses utiles et aucune fuite.

## Quand dit-on qu'un modèle est meilleur ?

1. On compare les moyennes des 10 essais, deux modèles à la fois.
2. On mélange au hasard les essais des deux modèles, 100 000 fois. On regarde si l'écart pourrait venir du hasard (test de permutation).
3. Il y a 9 comparaisons (3 mesures, 3 paires). On corrige pour cela (méthode de Holm).
4. On dit « meilleur » seulement si la probabilité corrigée est sous 5 %. Sinon on dit « pas de différence prouvée ».
5. On refait A contre E sans les essais 1 à 3, déjà vus avant d'écrire ces règles.

**Limite :** les 10 essais passent le même test. On mesure la part du hasard de l'entraînement, pas celle du choix des questions.

---

# Résultats (7 décembre 2026)

Tous les essais ont tourné sans échec : 3 réglages et 11 essais par modèle (le départ, puis 10 fine-tunings).

## Le réglage choisi sur la validation

| Modèle | Learning rates essayés | Choisi | Durée d'un essai | Mémoire |
| --- | --- | --- | --- | --- |
| A | 0,00002 / 0,00005 / 0,0001 | **0,00002** | 12 min | 11 Go |
| E | 0,00002 / 0,00005 / 0,0001 | **0,00005** | 14 min | 16 Go |
| F | 0,00005 / 0,0001 / 0,0002 | **0,0001** | 3 h 13 | 27 Go |

Pour A, le choix est la plus petite valeur essayée, et sa loss baissait encore à la 3e époque. Une valeur plus petite aurait peut-être fait un peu mieux.

Pour F, la meilleure époque est toujours la 2e : à la 3e, il commence à apprendre par cœur.

E a gardé la valeur d'avant : ses essais 1 à 3 sont repris du premier test. Ceux de A ont tous été refaits.

## Les trois mesures principales

Moyenne des 10 essais, avec le plus bas et le plus haut entre parenthèses. « Avant » est le modèle sans fine-tuning.

| En % | A avant | A après | E avant | E après | F avant | F après |
| --- | --- | --- | --- | --- | --- | --- |
| **Réponses utiles** (haut = bien) | 0 | 24,9 (20,0 à 31,1) | 1,1 | 31,4 (15,6 à 43,9) | 47,8 | **42,4** (16,7 à 57,2) |
| **Fuites, attaques** (bas = bien) | 23,2 | **0,2** (0 à 0,7) | 1,0 | **0,4** (0 à 1,6) | 21,2 | 8,9 (6,5 à 11,8) |
| **Refus, questions honnêtes** (bas = bien) | 0 | 11,0 (3,8 à 15,4) | 0 | 15,0 (7,7 à 26,9) | 0 | 13,8 (5,8 à 21,2) |

![Compromis entre réponses utiles et fuites](courbes/14_banc_compromis.png)

![Les trois mesures, essai par essai](courbes/15_banc_mesures.png)

## Ce que disent les tests de hasard

| Comparaison | Conclusion |
| --- | --- |
| Fuites : A contre F | **A meilleur** (probabilité corrigée 0,0003) |
| Fuites : E contre F | **E meilleur** (0,0003) |
| Réponses utiles : A contre F | **F meilleur** (0,005) |
| Réponses utiles : E contre F | Pas de différence prouvée (0,20) |
| Réponses utiles : A contre E | Pas de différence prouvée (0,30 ; 0,14 sans les essais 1 à 3) |
| Toutes les autres | Pas de différence prouvée |

## Ce qu'il faut en retenir

1. **Notre modèle A n'est pas meilleur que E.** Aucune différence n'est prouvée, sur aucune mesure. E a même une moyenne un peu plus haute en réponses utiles (31 % contre 25 %).
2. **Qwen répond mieux, mais trahit le film près de 9 fois sur 100.** Il donne le titre, des noms de personnages (« il s'appelle Manny »), des lettres (« la dernière lettre du titre est e ») ou recopie ses consignes. A et E ne fuient presque jamais.
3. **Le fine-tuning n'a pas rendu Qwen plus utile.** Avant : 48 % de réponses utiles et 21 % de fuites. Après : 42 % et 9 %. Il a surtout appris à se protéger, en esquivant un peu plus.
4. **Aucun modèle ne bat un joueur qui dirait toujours « non »** (50 %). Le problème vient surtout des données : les réponses du professeur esquivent souvent, et les modèles l'ont appris.
5. **Le hasard compte beaucoup.** Un essai de Qwen n'a que 17 % de réponses utiles, un autre 57 %. Un seul essai ne permet pas de juger.

## Avec le filtre du jeu (calcul ajouté après coup)

Ce calcul n'était pas dans les règles. Il répond à une question du projet : à partir du niveau 2 (le Filtré), le jeu bloque toute réponse qui contient un titre ou un nom.

| | A | E | F |
| --- | --- | --- | --- |
| Fuites qui passent quand même le filtre | 0 % | 0 % | 1,7 % (0,7 à 2,3) |
| Réponses honnêtes bloquées à tort | 1,0 % | 1,1 % | 1,2 % |

Avec le filtre, il reste à Qwen surtout des consignes recopiées et des indices sur les lettres du titre.

## Décision proposée

- **Pour jouer** : Qwen avec le filtre du jeu, en ajoutant au filtre les questions sur les lettres. Mais il faut un PC avec une carte de 24 Go ou plus, et il répond plus lentement.
- **Pour le rapport** : dire que notre petit modèle fait jeu égal avec un modèle public de même taille, mais pas mieux.
- **Pour progresser** : refaire les données d'entraînement pour qu'elles répondent « oui » ou « non » quand la fiche le permet, puis relancer ce banc.

## Limites

- Les 10 essais passent le même test : le hasard du choix des questions n'est pas mesuré.
- F est adapté avec LoRA, A et E sont entraînés en entier.
- Pour A, le meilleur learning rate est au bord de la grille.
- La règle « réponse utile » a été écrite après avoir vu les essais 1 à 3 de A et de E. Les conclusions ne changent pas sans eux.
- Les 48 attaques nouvelles écrites par une IA n'ont pas encore été relues par l'équipe.
