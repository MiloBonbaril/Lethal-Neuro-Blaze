# Audit du cerveau d'Ale (lecture seule, 30/12/2026)

**Verdict. La couche cachée de 64 s'est effondrée. Sur les observations en mémoire, 42 neurones sur 64 ne s'activent jamais et 48 sur 64 sont actifs moins de 0,1 % du temps, ces 42 compris. La réparer passe avant toute couche ou mémoire supplémentaire.**

Les sources sont `runs/live-v2/avant-autojeu.npz` (98 858 transitions vues) et `auto.npz` (196 002), analysés sur copies. Chaque fichier garde les 20 000 dernières transitions. Rien n'a été modifié dans le dépôt ni les modèles, aucune partie lancée.

## Mesures

| | avant autojeu | auto |
|---|---|---|
| Entropie des actions jouées (1 = uniforme) | 0,957 | 0,974 |
| Entropie du choix glouton du réseau final, mêmes observations | 0,800 | 0,621 |
| Actions gloutonnes dominantes | Saut 30 %, Frappe→ 24 % | Frappe→ 42 %, Smash 28 % |
| Écart médian entre les deux meilleurs Q | 0,0038 | 0,0021 |
| Récompenses non nulles | 1,35 % | 1,20 % |
| KO (+2) / morts (-2) | 14 / 27 | 20 / 20 |
| Q moyen / retour observé* | 0,71 / -0,34 | 0,68 / 0,01 |
| Couche 128, muets / rang effectif | 3 / 24,4 | 1 / 23,9 |
| **Couche 64, muets / rang effectif** | **45 / 4,2** | **48 / 2,3** |
| Couche 64, neurones jamais actifs | 42 | 42 |
| Frappe choisie / dont frappe déjà active au pas précédent | 41 % / 71 % | 51 % / 87 % |

Muet = actif sur moins de 0,1 % des observations en mémoire.
*Trajectoires complètes seulement (4 402 et 11 914 transitions). Ces retours viennent des politiques qui ont joué, pas du réseau final. L'écart indique un optimisme, il ne le chiffre pas exactement.

### Actions
- La diversité jouée est trompeuse. L'exploration est à 5 %. La variété vient surtout d'une politique qui change en cours de route. Sur les mêmes observations, les deux réseaux ne sont d'accord que dans 9,6 % des cas.
- Avec 0,002 d'écart entre les deux meilleurs Q, un petit changement de poids suffit à changer d'action.
- Les frappes s'enchaînent sans relâchement. Si le jeu exige un nouvel appui, une partie est perdue. **À vérifier côté passerelle, non testé.**

### Récompenses
- Un lot de 64 contient en moyenne 0,76 transition récompensée. L’erreur TD absolue vaut 0,47 sur ces événements contre 0,03 en moyenne.
- Pas de progrès démontré. Épisodes contre CPU, 16 puis 17 victoires sur 49. Autojeu, Ale 1, 12 sur 26 puis 10 sur 27. L'autojeu ne mesure pas le niveau absolu.

### Synchronisation
Les groupes de décisions simultanées sont **inférés**, car la mémoire n'enregistre ni l'image ni la place. J'ai regroupé les transitions voisines qui ont la même position de balle et des positions de joueur différentes. Quelques groupes de plus de quatre montrent que la méthode n'est pas parfaite. Les pourcentages ci-dessous sont donc des estimations.

- Dans une même image estimée, deux Ale jouent la même action dans **49,2 %** des paires, contre 8,6 % en mélangeant les paires.
- L'effet dépend de la distance, avec 68 % pour les plus proches, 30 % pour les plus éloignées. Les quatre sont identiques dans 15,6 % des groupes de quatre.
- La cause probable est le partage des mêmes poids avec des observations proches. Le code calcule bien une observation, un tirage et un masque par place. Je n'y vois pas de copie de commande.

## Couche 64 avec rappel joueur/balle
- Avec une sonde linéaire (R², `auto`), la couche 128 garde dx 0,96, dy 0,83, bx 0,79. La couche 64 donne dx -1,20, dy -0,66, bx 0,11. L'information joueur/balle n'y est plus lisible linéairement.
- **Le rappel est donc justifié, mais dans la couche 64 existante**, pas dans une troisième couche placée derrière le goulot.
  - Le rappel relie 128 + 24 entrées brutes (les 24 premières, joueur, cible, balle) vers 64, soit +1 536 poids (+7 %).
  - Une troisième couche de 64 avec rappel coûte +5 696 poids (+25 %), et la couche effondrée reste en place.
- Attention, ajouter le rappel à poids nuls conserve la fonction, mais **ne réveille pas un neurone ReLU muet**, qui ne reçoit aucun gradient. Il faut aussi réinitialiser ses poids d'entrée, mettre ses poids de sortie à zéro et remettre ses moments Adam à zéro.
- `Brain.load` refuse une architecture différente. Prévoir une migration vers un nouveau fichier.

## Mémoire temporelle
- L'observation contient déjà les vitesses et un indicateur de frappe au pas précédent.
- Passer de 1 à 3 instants améliore peu la prédiction linéaire du pas suivant, avec vitesse verticale de balle 0,68 → 0,77, vitesse horizontale 0,27 → 0,28, positions inchangées. Aucun gain sur le retour (0,35 → 0,34).
- En conclusion, pas de GRU maintenant. Si besoin plus tard, commencer par 2 instants et l'action précédente complète. Une sonde linéaire peut manquer un gain non linéaire.

## Overlay fidèle
- Les 192 cases mélangent les deux couches sans séparation. L'intensité est divisée par le maximum de chaque image. Deux instants ne sont pas comparables, et l'effondrement de la couche 64 passe inaperçu.
- Le rouge (valeurs négatives) ne peut jamais apparaître avec ReLU.
- Il faudrait deux blocs étiquetés 128 et 64, une échelle fixe par couche, les muets sur une fenêtre glissante marqués à part, et les entrées rappelées dans une bande « entrées », jamais présentées comme des neurones. Le serveur doit envoyer les tailles de couches.
- En autojeu, garder visible le numéro de l'Ale affichée.

## Les 3 améliorations les plus rentables
1. **Réparer la couche 64 et y ajouter le rappel des 24 entrées.** Les critères sont moins de 10 muets, rang effectif supérieur à 10, sonde dx positive. Suivre ces chiffres à chaque génération.
2. **Mieux exploiter les récompenses rares.** Retours à 3-5 pas, calculés séparément par place, et part garantie d'événements dans chaque lot (par exemple 25 %, avec correction du biais). Le critère est un Q plus proche du retour observé, et un écart entre actions plus net.
3. **Évaluer à niveau fixe et rendre l'overlay honnête.** Même série de matchs contre les mêmes CPU, sans exploration ni apprentissage, pour chaque génération, avec l'affichage par couche ci-dessus. Sans cela, impossible de savoir si 1 et 2 aident.

L'ordre conseillé est l'évaluation de référence, puis 1, puis 2, un changement à la fois.

## Limites
- La mémoire d'`auto` couvre peu de jeu (20 000 transitions réparties sur quatre places) et 40 fins de vie seulement.
- Sondes linéaires, coupe temporelle 80/20. Un R² négatif signifie pire que la moyenne sur la fin de la mémoire.
- La cause de l'effondrement n'est pas établie. Il précède l'autojeu (45 muets avant). Les gains des trois propositions sont attendus, non testés.

Script temporaire, non conservé dans le dépôt, `/tmp/ale-audit/b.py`
