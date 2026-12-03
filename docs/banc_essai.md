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
