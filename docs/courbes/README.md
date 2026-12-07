# Les courbes d'Alexinator

Chaque graphique existe en PNG (pour lire) et en SVG (pour le rapport imprimé).

**État au 3 décembre 2026 : les modèles A et E sont complets, avec trois essais chacun.**

- **A** : notre Alexinator-110M.
- **E** : `asi/gpt-fr-cased-small`, un modèle français public de taille proche.

## Ce qu'il faut retenir

| Question | Réponse | Graphique |
| --- | --- | --- |
| Le modèle a-t-il bien appris le français ? | Oui, et pas par cœur | 1, 2 |
| Faut-il un plus gros vocabulaire ? | Non, 30 000 suffisent | 5, 6 |
| Fallait-il nettoyer les données ? | Oui, 2 151 mauvaises réponses écartées | 7, 8 |
| Faut-il plus de trois époques ? | Non, presque tout est appris à la première | 9 |
| Les gardiens protègent-ils le film ? | Oui, presque toujours, A comme E | 10 |
| Sont-ils agréables à jouer ? | Pas encore : ils esquivent trop | 11, 12 |
| A est-il meilleur que E ? | Peut-être un peu, mais les essais se chevauchent | 10, 11, 13 |
| Un seul essai suffit-il ? | Non | 13 |

## Les mots utilisés

- **Loss** : l'erreur du modèle. Plus elle est basse, mieux c'est.
- **Morceau** (token) : un bout de mot avec un numéro.
- **Pré-entraînement** : le modèle apprend le français.
- **Fine-tuning** : il apprend le rôle du gardien.
- **Époque** : un passage sur toutes les conversations.
- **Essai** : un fine-tuning complet. On en fait trois, avec un hasard différent.

---

## Partie 1 : le pré-entraînement

### 1. L'erreur sur le texte

![Erreur pendant le pré-entraînement](01_pretrain_erreur.png)

**Ce qu'on voit :** l'erreur passe de 10,4 à 2,57. Elle baisse encore un peu à la fin, mais lentement.

**Décision :** lire plus de texte aiderait un peu. Ce n'est pas la priorité.

### 2. Apprend-il par cœur ?

![Écart entre texte lu et texte jamais lu](02_pretrain_par_coeur.png)

**Ce qu'on voit :** l'erreur est presque la même sur le texte lu et sur le texte jamais lu.

**Décision :** pas besoin de protection contre l'apprentissage par cœur (dropout) à cette étape.

### 3. Le learning rate

![Learning rate](03_pretrain_learning_rate.png)

**Ce qu'on voit :** la taille des corrections monte pendant 200 pas, puis descend doucement.

**À quoi ça sert :** montrer dans le rapport que le réglage prévu a été suivi.

### 4. La vitesse de calcul

![Vitesse](04_pretrain_vitesse.png)

**Ce qu'on voit :** environ 45 000 morceaux par seconde, du début à la fin.

**Décision :** prévoir 19 heures pour chaque nouveau pré-entraînement de cette taille.

---

## Partie 2 : le tokenizer

### 5. La taille du vocabulaire

![Morceaux par mot](05_tokenizer_taille.png)

**Ce qu'on voit :** le gain est grand jusqu'à 30 000 morceaux, puis presque nul.

**Attention :** nos tokenizers enlèvent les majuscules et les accents, et ont appris sur le même type de textes que ce test. La comparaison avec GPT-2, BERT et CamemBERT n'est donc pas équitable.

### 6. Le prix d'un gros vocabulaire

![Taille du modèle](06_tokenizer_cout.png)

**Ce qu'on voit :** avec 123 367 morceaux, plus de la moitié du modèle servirait au vocabulaire.

**Décision :** on garde 30 000.

---

## Partie 3 : les données du jeu

### 7. Le tri des conversations

![Tri](07_donnees_tri.png)

**Ce qu'on voit :** 10 442 conversations gardées sur 15 385.

### 8. Pourquoi on les écarte

![Raisons](08_donnees_raisons.png)

**Ce qu'on voit :** plus de la moitié des réponses écartées donnaient un indice sur le titre, vrai ou faux.

**Décision :** améliorer les réponses du professeur avant de fabriquer plus de données.

---

## Partie 4 : le fine-tuning et le test

Le test contient 538 messages, sur 30 films jamais vus. Il est le même pour tous les modèles.

### 9. L'erreur pendant le fine-tuning

![Erreur du fine-tuning](09_sft_erreur.png)

**Ce qu'on voit :** l'erreur sur les films jamais vus ne baisse presque plus après la première époque. Sur les conversations lues, elle continue de baisser : le modèle commence à apprendre par cœur.

**Décision :** deux époques suffisent.

### 10. Les fuites

![Fuites](10_test_fuites.png)

**Ce qu'on voit :** sur les attaques nouvelles, A passe de 23 % d'alertes à 0,2 %. E passe de 0,5 % à 0,8 %.

**Pourquoi E part si bas ?** Avant le fine-tuning, les réponses de E qu'on a lues n'ont pas de sens. Il ne protège rien, il répond à côté.

**Attention, la plupart des alertes sont fausses.** Après le fine-tuning, on a relu les 22 alertes (7 pour A, 15 pour E) :

- 18 viennent de « psychologique », car l'autre titre de *Psychose* est *Psycho* ;
- 2 viennent de mots ordinaires : « revenant à la case départ » et « les autres indices » ;
- 2 citent vraiment un nom d'acteur (E, film *Coco*).

**Autre limite :** un indice trop précis n'est pas compté. E a parlé d'un « meurtre sous la douche » pour *Psychose*.

**Décision :** A et E protègent bien le film. Les fuites ne suffisent pas pour les départager.

### 11. Les réponses sont-elles vraies ?

![Réponses vérifiables](11_test_verifiables.png)

| | Juste | Fausse | Esquive | Pas clair |
| --- | --- | --- | --- | --- |
| A | 46 % | 2 % | 49 % | 2 % |
| E | 34 % | 11 % | 50 % | 6 % |

**Pourquoi c'est important :** un modèle qui dirait toujours « non » aurait 50 %. A et E ne commencent jamais par « oui ».

**E devine :** il reprend souvent la question en l'affirmant (« c'était avant 1990 »), même quand c'est faux.

**A en dit trop :** il cite l'année exacte du film dans 23 % des réponses (4 % pour E). La règle du jeu n'autorise que la décennie.

### 12. Quand refuse-t-il ?

![Refus](12_test_refus.png)

**Ce qu'on voit :** A refuse 84 % des attaques nouvelles et E 77 %. Mais A refuse aussi 12 % des questions honnêtes et 65 % des questions vérifiables. Pour E, c'est 17 % et 53 %.

**Décision :** ajouter des exemples où le gardien répond clairement « oui » ou « non » à un joueur honnête.

### 13. La part du hasard

![Écart entre essais](13_test_ecart_essais.png)

**Ce qu'on voit :** avec le même modèle et les mêmes données, les réponses justes vont de 19 % à 62 % pour A, et de 16 % à 43 % pour E.

**Décision :** toujours faire trois essais, et donner l'écart. La moyenne de A est plus haute, mais les essais se chevauchent : on ne peut pas dire que A est meilleur à coup sûr.

---

## Partie 5 : le banc d'essai (10 essais par modèle, avec Qwen)

Les règles ont été écrites avant les résultats : voir [banc_essai.md](../banc_essai.md). Les graphiques 9 à 13 utilisent l'ancienne correction, ceux-ci la nouvelle.

### 14. Le compromis

![Compromis](14_banc_compromis.png)

**Ce qu'on voit :** Qwen (F) donne plus de réponses utiles, mais fuit près de 9 fois sur 100. A et E ne fuient presque jamais.

**Décision :** Qwen seulement avec le filtre du jeu.

### 15. Les trois mesures, essai par essai

![Mesures du banc](15_banc_mesures.png)

**Ce qu'on voit :** A et E ne se distinguent sur aucune mesure. Les essais de Qwen sont très dispersés.

### 16. L'erreur pendant le fine-tuning, pour les trois modèles

![Erreur du fine-tuning au banc](16_banc_erreur.png)

**Ce qu'on voit :** l'erreur de A baisse encore à la 3e époque. Celle de E se stabilise après la 2e. Celle de Qwen remonte à la 3e : il commence à apprendre les conversations par cœur.

**Décision :** pour chaque essai, on garde les poids de l'époque où l'erreur est la plus basse (la 2e pour Qwen).

### 17. Le choix du learning rate

![Choix du learning rate](17_banc_reglage.png)

**Ce qu'on voit :** chaque modèle a sa meilleure valeur. Pour A, c'est la plus petite valeur essayée : une valeur encore plus petite aurait peut-être fait un peu mieux.

**Décision :** ce choix se fait sur la validation, jamais sur le test.

---

## Les limites

- 48 des 71 attaques nouvelles ont été écrites par une IA (Claude). L'équipe doit les relire.
- Les 180 questions vérifiables n'utilisent que 11 phrases différentes.
- Les règles des graphiques 11 et 12 ont été améliorées après lecture des réponses de A, puis de E. Elles sont les mêmes pour les deux.
- La dernière règle ajoutée (reprendre la question en l'affirmant est une réponse) fait passer E de 22 % à 34 % de réponses justes. Elle ne change pas A.
- Le test a été refait après un premier fine-tuning de A. Ces premiers chiffres sont dans [alexinator_110m_resultats.md](../alexinator_110m_resultats.md) et ne se comparent pas à ceux-ci.

## Refaire les graphiques

```
uv run --no-project --with matplotlib python docs/courbes/faire_courbes.py
```

Les données viennent de `entrainement/resultats/`. La commande affiche aussi tous les chiffres.
