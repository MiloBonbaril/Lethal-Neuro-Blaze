# Aletheia · Lethal Neuro Blaze

Agent Double DQN pour le **Versus local de Lethal League Blaze** sur Linux. Le processus Python reçoit l'état numérique du jeu, pilote J1 et apprend face à un, deux ou trois adversaires. Une régie et une source OBS permettent de suivre les décisions.

[Aperçu de la régie](docs/regie.png) · [Aperçu de la source OBS](docs/overlay.png)

Ces captures montrent la V3 en mode laboratoire, un exercice d'interception sur des données temporaires, sans le jeu ni ses portraits. Les activations, les valeurs Q et les contributions sont celles calculées par le réseau au moment de la capture. Le fond sombre de la source OBS a été ajouté pour la lecture, elle est transparente dans OBS. En jeu, la cadence observée est d'environ 20 décisions par seconde.

## Jouer sur cette machine

Depuis le dépôt, avec Steam ouvert et connecté au compte qui possède le jeu, lancer dans un terminal du bureau KDE.

```bash
python3 main.py live --play
```

1. Ouvrir la [régie](http://127.0.0.1:8765/).
2. Dans la fenêtre du jeu, lancer un Versus local standard à vies, sans équipes. Garder J1 humain pour Ale et ajouter jusqu'à trois adversaires, humains ou CPU. Pour un premier essai, prendre trois CPU et quatre personnages différents. Choisir les personnages et le terrain. Laisser la fenêtre active.
3. Ne plus toucher aux commandes. La passerelle propose la revanche lorsque le bouton correspondant apparaît. Les menus initiaux et les éventuels écrans de déblocage restent manuels.
4. Dans OBS, ajouter une source navigateur de 1920 × 1080 avec [l'overlay transparent](http://127.0.0.1:8765/overlay) au-dessus de la capture de jeu.

Fermer le jeu pour arrêter la session ou utiliser Ctrl+C dans le terminal. La pause de la régie neutralise les actions de l'agent et suspend son apprentissage. Le jeu continue. Pour une vraie interruption, mettre le match en pause dans LLBlaze.

## Passer à la V3.4

La V3.4 écrit dans `runs/live-v3.4/`. Au premier lancement elle reprend **les poids seuls** de `runs/live-v3.3/auto.npz`, sans jamais écrire dans ce dossier. La mémoire, l'optimiseur et les compteurs repartent à neuf, car les entrées et les gains changent. Les huit entrées ajoutées partent avec des poids nuls, donc Ale fait d'abord les mêmes choix qu'avant. L'exploration repart de 0,15 et descend à 0,05 en 100 000 transitions. L'apprentissage commence après 5 000 transitions.

Arrêter la régie V3.3 avant ce premier lancement, pour que sa dernière sauvegarde soit complète. Le laboratoire repart à neuf dans `runs/lab-v3.4/`. La passerelle ne change pas.

Ce qui change par défaut.

- Le pas d'apprentissage passe de 0,0005 à 0,0001 et la mémoire de 20 000 à 200 000 transitions.
- Ale voit la balle selon son regard, devant elle ou dans son dos.
- Le guidage est renforcé quand la balle rebondit longtemps à la verticale loin d'elle.
- Une frappe qui part droit vers un adversaire rapporte un petit bonus.
- Une coupure très courte de la liaison n'efface plus les compteurs d'inactivité et de verticale. Rien n'est appris à travers ce trou.
- En autojeu et en ligue, des matchs de mesure contre un adversaire fixe s'intercalent régulièrement.

### Comparer des réglages

Chaque réglage se coupe séparément, et chaque combinaison a son propre dossier, par exemple `live-v3.4-lr0.0005-miroir`. Les expériences ne se mélangent donc pas.

| Option | Effet |
|---|---|
| `--lr 0.0005` | Revient au pas d'apprentissage de la V3.3 |
| `--memory 20000` | Revient à la taille de mémoire de la V3.3 |
| `--no-approach` | Retire le guidage renforcé sur balle verticale |
| `--no-danger` | Retire le bonus de frappe dangereuse |
| `--no-redo` | Coupe le recyclage des neurones |
| `--mirror` | Apprend aussi des situations retournées gauche et droite |
| `--exam-every 0` | Supprime les matchs de mesure |

Ne changer qu'une option à la fois, sinon on ne saura pas laquelle a compté. Les choix techniques côté Python sont détaillés dans [docs/v3.4-technique.md](docs/v3.4-technique.md).

### Le miroir

`--mirror` retourne une situation sur deux au moment de l'apprentissage, gauche et droite échangées, avec l'action correspondante. Il vise un défaut mesuré en V3.3, où Ale préférait la droite même quand la balle était à gauche. **Il est coupé par défaut et son effet n'est pas mesuré.**

- La course, les sauts, les murs, les rebonds et la visée sont symétriques dans le code du jeu et dans 60 000 transitions enregistrées. Cinq rebonds sur 391 s'écartent un peu de la règle, sans explication.
- Les spéciaux n'ont pas tous été vérifiés. Le miroir ne touche donc pas aux situations où Ale fait un spécial, ni à celles où la balle est tenue ou sous l'effet d'un spécial.
- Les positions au bord exact du terrain ou en dehors sont laissées telles quelles, car leur image serait fausse.
- Les décors avec des blocs et les objets n'ont pas été vérifiés. Ne pas utiliser le miroir avec eux.

## Recycler les neurones dormants

ReDo, ajouté en V3.3, est décrit par [Sokar et al., ICML 2023](https://proceedings.mlr.press/v202/sokar23a/sokar23a.pdf). Un neurone dormant ne transmet presque plus rien, et le réseau perd une partie de sa capacité à apprendre. ReDo le remet en service pendant l'entraînement.

- Un contrôle a lieu toutes les 1 000 mises à jour. Il tire au hasard 1 024 situations de la mémoire, ou toute la mémoire si elle est plus petite. L'article utilise un lot de 64. L'échantillon est plus grand ici pour une mesure plus stable.
- Le score d'un neurone est son activation moyenne divisée par la moyenne de sa couche. Il est dormant si ce score ne dépasse pas 0,025.
- Ses poids d'entrée sont tirés de nouveau au hasard, comme au départ, son biais revient à zéro et ses poids de sortie sont mis à zéro. Il n'ajoute donc rien aux Q tant qu'il n'a pas réappris. Seul disparaît le faible reste que transmettait l'ancien neurone. Si deux neurones reliés dorment, le zéro l'emporte sur leur lien.
- Les moments de l'optimiseur sont effacés pour ces poids. Le réseau cible ne change qu'à sa synchronisation normale.
- Ce critère a une limite. Une activation moyenne faible peut cacher un neurone utile dans une situation rare. S'il est recyclé, cette réaction est perdue et doit être réapprise.
- Seul le cerveau qui apprend est concerné. Les archives de ligue, le modèle évalué et l'observation ne sont jamais recyclés.

Le premier contrôle après la V3.2 recyclait beaucoup de neurones. Sur une copie de la sauvegarde V3.2, environ 72 neurones sur 128 et 56 sur 64 étaient dormants. La plupart ne s'allumaient jamais. Juste après ce recyclage, Ale gardait le même meilleur choix dans 99 % de 4 000 situations tirées de sa mémoire. Ces chiffres viennent d'un calcul hors jeu sur une seule sauvegarde.

`--no-redo` coupe le recyclage et garde tout le reste.

```bash
python3 main.py live --play --league --no-redo
```

**L'effet de ReDo sur le niveau d'Ale n'est pas mesuré à ce jour.** L'article porte sur d'autres jeux et des réseaux bien plus grands.

## Ce que voit et fait Ale

- Les 105 premières entrées sont celles de la V2. La suite est décrite par `arena.INPUTS`. Deux entrées de la V3.2 donnent la durée d'inactivité en cours et l'amplitude horizontale des déplacements sur la dernière seconde.
- Les huit dernières, ajoutées en V3.4, décrivent la balle selon le regard d'Ale. Elles disent si la balle est devant ou derrière, à quelle hauteur, à quelle distance, si elle se rapproche, si elle est à portée, de quel côté est la cible et depuis combien de temps la balle est verticale. La portée vient de 537 frappes enregistrées, pas des zones de frappe exactes du jeu.
- Le réseau a une couche de 128 neurones puis une de 64. La couche de 64 relit aussi les 24 premières entrées (joueur, cible et balle). Ce rappel répond à l'effondrement mesuré dans [l'audit de la V2](docs/audit-cerveau.md). Son effet en jeu reste à mesurer.
- Le réseau choisit parmi 20 actions, nommées dans `arena.KEYS`. Les Q sont des estimations du retour futur, pas des probabilités de victoire.
- L'apprentissage utilise des retours à 3 pas, calculés séparément par place, et une mémoire de 200 000 transitions à relecture priorisée. Les transitions à forte erreur sont rejouées plus souvent, avec correction du biais.
- Les poids commencent à changer après 5 000 transitions, puis toutes les quatre transitions.
- La récompense additionne huit termes, affichés séparément.
  - Les dégâts infligés et les dégâts subis, en proportion de la barre de vie.
  - Un KO crédité à Ale rapporte +2 et une vie perdue coûte 2.
  - Une frappe offensive rapporte +0,15, y compris sur sa propre balle. La balle doit partir avec une direction horizontale d'au moins 0,3. Les amortis et les frappes presque verticales ne paient pas.
  - Le guidage horizontal favorise le rapprochement vers la balle. Il vaut 0,99 fois le nouveau potentiel moins l'ancien, avec un potentiel de −0,1 fois l'écart horizontal.
  - Ce guidage est renforcé quand la balle rebondit à la verticale depuis plus d'une seconde et qu'elle est hors de portée. Il double au plus, atteint son maximum après deux secondes et s'efface en une demi-seconde quand la balle repart de côté. Un gel d'impact ne le change pas.
  - Une frappe dangereuse rapporte +0,10 une seule fois, en plus du bonus offensif. La balle doit partir en ligne droite vers un adversaire vivant qui peut être touché, avant tout mur. Les amortis, les rebonds et les frappes presque verticales ne comptent pas.
  - Le malus d'inactivité coûte 0,001 par décision au-delà d'une seconde et 0,002 au-delà de trois secondes. Il demande tout à la fois. Ale est à moins de 10 % d'un bord, bouge de moins de 3 % de la largeur, la balle est en jeu et à plus de 25 % de la largeur.
- Le compteur d'inactivité est suspendu, sans être effacé, quand la balle est proche et pendant un étourdissement, un gel d'impact, une charge ou un service. Il repart de zéro après un vrai déplacement, une sortie du coin, une frappe réussie, un KO ou une rupture de la partie. Sauter sur place, pousser contre le mur ou frapper dans le vide ne l'efface pas.
- Deux contournements restent possibles, de petits allers-retours de plus de 3 % et une charge tenue dans un coin. Le temps passé dans les coins permet de les repérer.
- **Le total d'apprentissage brut n'est pas un score.** À cause de l'actualisation, Ale immobile loin de la balle cumule environ 0,001 fois son écart horizontal à chaque décision, et jusqu'au double sous une balle verticale. Sur un blocage V3 de 58 secondes reconstitué, Ale 1 aurait ainsi cumulé +0,72 sans rien faire d'utile. Ce cumul est normal, car l'apprentissage actualise ces termes, qui se compensent alors entre eux. Il ne faut donc comparer deux modèles que sur les KO, le score des évaluations et le total des événements, qui exclut le guidage et le malus d'inactivité. Il exclut aussi le bonus de frappe dangereuse. Il garde ainsi le même sens depuis la V3.1.
- La vitesse de la balle est mesurée mais ne rapporte rien.
- À plusieurs, les dégâts adverses sont attribués à Ale si elle était la dernière à toucher la balle. Cette estimation peut se tromper quand les frappes sont rapprochées.

## Autojeu et ligue

```bash
python3 main.py live --play --selfplay
python3 main.py live --play --league
```

Dans **Versus local**, choisir le chacun pour soi à vies, J1 humain et J2 à J4 CPU, avec quatre personnages différents. Les CPU fournissent les places dans le menu, puis la passerelle remplace leurs commandes. Ces deux modes utilisent le port UDP local 19863.

- En **autojeu**, les quatre places partagent le même cerveau et alimentent la même mémoire. Une place moyenne entre copies d'une même politique ne mesure pas un niveau absolu.
- En **ligue**, J1 et J2 apprennent. J3 et J4 jouent des archives figées de `runs/live-v3.4/`, l'une ancienne (rotation d'un match à l'autre), l'autre la meilleure réellement évaluée. Faute d'évaluation suffisante ou d'archive, la régie affiche la raison du repli. Ni `auto.npz` ni les poids V2 ne sont utilisés comme adversaires.
- La vision et les neurones suivent l'Ale au focus, les épisodes suivent Ale 1 (voir plus bas). Les historiques sont dans `runs/live-v3.4/selfplay/` et `runs/live-v3.4/league/`.

## Évaluer un modèle

Une évaluation joue des matchs entiers contre les CPU avec des poids figés, sans exploration ni apprentissage.

```bash
python3 main.py live --play --evaluate generation-000010.npz --matches 10 --label "CPU niv 5, terrain X"
python3 evaluation.py
```

La régie permet aussi de démarrer et d'arrêter une évaluation en Versus classique. Elle commence au prochain début de match. Avec `--evaluate`, Ale ne demande plus de revanche une fois la série terminée. Pour continuer, lancer une nouvelle série depuis la régie puis choisir la revanche à la main. Sans nom, `--evaluate` prend `reference-initiale.npz`.

- Seul un match vu depuis son début compte, contre des CPU uniquement et sans équipes. Les personnages, les places et les vies doivent être ceux du premier match compté. La régie explique chaque refus.
- **La passerelle ne voit ni le terrain ni le niveau des CPU.** Les écrire dans `--label` et les garder identiques. On compare seulement des évaluations de même libellé et de même signature.
- Le score d'un match vaut 1 pour la première place et 0 pour la dernière. Une fin au temps sans classement compte comme match, sans victoire ni score.
- Les résultats sont ajoutés à `runs/live-v3.4/evaluations.jsonl`. `python3 evaluation.py` les compare en lecture seule, avec un intervalle de Wilson à 95 % sur le taux de victoire, et signale les modèles sous 10 matchs.
- Pour la ligue, la meilleure demande une évaluation terminée avec au moins 3 matchs classés.

**Ce qui est mesuré** se limite à ces matchs. Le jeu n'est pas déterministe, le terrain et le niveau sont déclarés, aucune significativité statistique n'est calculée et **aucun gain de niveau n'est démontré à ce jour**.

### Mesures automatiques

Tous les dix matchs d'autojeu ou de ligue, un match de mesure oppose Ale 1 figée à trois exemplaires de la référence initiale. Personne n'explore et rien n'est appris. Le résultat va dans `mesures.jsonl`, sans toucher aux épisodes, au record ni à la ligue. `python3 evaluation.py --exams` les affiche. Un match de mesure quitté avant la fin est rejoué. Une pause annule aussi la mesure en cours, qui reprend au match suivant. Pendant une mesure, la régie n'accepte que la pause, la reprise et le choix du siège affiché. Si l'apprentissage est coupé à la main, aucune mesure ne part. `--exam-every` change cet intervalle.

Ce match compare Ale à son propre point de départ. Il ne remplace pas une évaluation contre les CPU, et un seul match reste très bruité. Regarder la tendance sur plusieurs mesures.

### Comparer avec la V2

```bash
python3 migrate.py auto.npz
python3 main.py live --play --evaluate references/v2-auto.npz --matches 10 --label "CPU niv 5, terrain X"
```

La commande lit `runs/live-v2/` sans y écrire et copie uniquement les poids dans `runs/live-v3.4/references/`. La copie n'est pas entraînable, ne rejoint jamais la ligue et n'écrase rien.

## Sauvegardes et reprise

- `auto.npz` garde tout (poids, réseau cible, optimiseur, mémoire, générateur aléatoire). Il est écrit au premier KO, puis au plus toutes les 120 secondes, à chaque fin de match et à l'arrêt. Un fil séparé l'écrit, pour ne pas retarder les réponses au jeu. `auto-precedent.npz` conserve la sauvegarde d'avant.
- Si `auto.npz` est illisible, la régie le met de côté sous `auto-illisible-…npz` (sauf en observation) et reprend sur `auto-precedent.npz`.
- Les archives `generation-`, `autojeu-`, `ligue-` (tous les dix épisodes) et les sauvegardes manuelles sont légères, avec les poids seuls. Elles permettent d'évaluer, d'affronter ou de repartir d'un modèle, avec une mémoire vide.
- Charger une archive pendant l'entraînement enregistre d'abord l'apprenante et la garde dans `avant-chargement.npz`.
- Si l'espace libre passe sous 64 Mio ou sous trois fois la taille d'`auto.npz`, les nouvelles générations sont suspendues avec un avertissement. Aucune n'est supprimée. Une seule régie d'entraînement à la fois sur le même dossier.

## À qui appartient chaque chiffre

- **L'Ale au focus.** La vision, les neurones, les Q, l'action et le hasard de la décision viennent toujours d'une même place, nommée à l'écran. En automatique, c'est la première Ale encore en jeu. Quand Ale 1 est éliminée ou attend de réapparaître, le focus passe donc à la suivante puis revient. Une place choisie dans la régie est suivie dès sa prochaine décision. Si elle est hors jeu, le focus automatique la remplace en attendant.
- **Une Ale figée** (adversaire de ligue ou modèle évalué) joue sans hasard et n'apprend pas. Son hasard affiché vaut 0, même si l'exploration de l'apprentissage continue.
- **Pause et attente.** En Versus et en observation, les derniers chiffres restent affichés avec leur propriétaire. C'est la dernière décision, pas une décision en cours. En autojeu et en ligue, ils s'effacent quand plus aucune Ale ne joue.
- **Ale 1.** La récompense en cours, les épisodes, le record, la progression et la place au classement sont ceux d'Ale 1, quel que soit le focus. Un épisode va d'un KO marqué ou subi par Ale 1 au suivant. Son nombre de décisions ne compte que les siennes. Les anciennes lignes d'autojeu comptaient les quatre places.
- **Apprentissage commun.** L'exploration, la perte, les expériences et les mises à jour concernent le cerveau partagé. Le détail par siège compte depuis le lancement de la régie.
- **Bilan du match.** Il est tenu par place et reste affiché jusqu'au match suivant.
- **Observation.** Les Q sont les propositions d'Ale pour la situation de J1. L'historique affiché vient des entraînements passés en Versus.

## Lire le comportement

Ces mesures sont tenues par place, sur les vraies décisions du match en cours, y compris pendant une évaluation où rien n'est appris. Elles ne sont jamais calculées sur les retours à 3 pas de la mémoire.

- **Coins.** Temps passé à moins de 10 % d'un bord.
- **Inactivité.** Part du temps de jeu, plus longue séquence et malus cumulé. Une séquence compte dès qu'elle dépasse une seconde, et alors en entier. Le portrait signale une Ale en train de payer le malus.
- **Verticales.** Temps où la balle vole sans direction horizontale, rebonds compris. Un blocage est une séquence d'au moins une seconde. Il s'arrête quand la balle repart de côté, change de propriétaire ou qu'Ale la frappe.
- **Distances.** La distance directe et l'écart horizontal sont deux valeurs. Seul l'écart horizontal sert au guidage.
- **Frappes.** Les frappes réussies comptent toutes les directions. Les frappes offensives sont celles qui paient le bonus. Une frappe très brève avec la jauge d'énergie déjà pleine, ou une spéciale plus longue que la pause d'Ale, peut être manquée. Le détecteur préfère un oubli à un bonus gratuit.
- **Vitesse.** Moyenne et maximum en pixels par image, balle en jeu.

Chaque match terminé enregistre ces mesures dans `matches.jsonl` et chaque évaluation dans `evaluations.jsonl`. Un match abandonné n'est pas enregistré. `python3 evaluation.py` les affiche côte à côte, et `--folder live-v3.3` relit celles de la V3.3. Celles de la V3.1 se lisent de la même façon, sans mesure d'inactivité. Une baisse des blocages ou de l'inactivité montre un changement de comportement, pas un gain de niveau.

## Lire la télémétrie

- Les deux couches sont affichées séparément avec leurs activations réelles, chacune divisée par un pic à décroissance lente. La part d'activité porte sur les 2 000 dernières décisions. Un neurone est marqué très peu actif s'il s'allume dans moins de 0,1 % de ces décisions, après au moins 1 000 décisions.
- Ce repère n'est pas le dormant de ReDo. L'un compte les allumages dans les décisions jouées par un rôle, l'autre mesure l'amplitude sur un échantillon de la mémoire. Les deux nombres peuvent différer.
- Le bloc ReDo de la régie montre le seuil, la période, le prochain contrôle, puis les dormants de chaque couche avant et après le dernier. Le total compte des recyclages, un même neurone peut donc y figurer plusieurs fois. Il revient à zéro si une archive légère est chargée. L'overlay signale pendant 8 secondes un recyclage qui vient d'avoir lieu, sous le nom « Cerveau apprenant », sans l'attribuer à une place. Avec `--evaluate`, rien n'apprend et le bloc est masqué.
- Les contributions décomposent exactement l'avantage de l'action montrée, soit son Q moins la moyenne des Q. Les lectures par couche décrivent la même valeur et ne s'additionnent pas entre elles.
- Les 24 valeurs rappelées sont des **entrées**, pas des neurones.
- Le bloc d'apprentissage donne la perte, l'erreur TD, la norme du gradient, le Q moyen et la part de transitions récompensées en mémoire. Les neurones muets et le rang effectif sont calculés sur un échantillon de la mémoire, ou sur les décisions jouées pendant une évaluation.
- La stabilité est la part des situations de référence où Ale garde le même meilleur choix que dans la génération précédente. Une part basse montre une politique qui change beaucoup, pas une politique mauvaise.
- La liaison affiche le temps de réponse au jeu, les réponses parties trop tard, les décisions jamais reçues, les silences et les vraies ruptures. Une réponse prête après 6 ms n'est pas envoyée, et le jeu n'attend jamais plus de 8 ms.
- Ces chiffres décrivent le réseau. Ils ne prouvent pas qu'Ale joue mieux.

## Première installation sur un autre poste

Python 3.10+, NumPy, Pillow, Mono avec mcs et Mono.Cecil 0.11, GNU coreutils, version Steam Linux native de LLBlaze. Le script valide l'empreinte de l'assemblage testé sur le build 20415526 et refuse une version inconnue.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash bridge/build.sh
python3 main.py live --play
```

Le chemin du jeu peut être passé en argument à `bash bridge/build.sh`. Chaque construction prépare une copie privée dans `.local/` (environ 4 Go) et sélectionne celle-ci avec le lien `.local/current`. Les fichiers Steam restent intacts. La copie utilise toujours le compte Steam et les préférences Unity de l'utilisateur. Garder la copie et ses DLL hors de Git et ne pas les distribuer. Le pilotage automatique reste limité au Versus local. Le [contrat Steam, article 4](https://store.steampowered.com/subscriber_agreement/#4) interdit les bots et prévoit des restrictions de compte. Ne pas supposer qu'un salon sur invitation ou un autre compte permet de déroger à ces règles.

Si la copie privée correspond toujours à la même version du jeu, `bash bridge/build.sh --refresh` réutilise ses fichiers inchangés par liens physiques et reconstruit les deux DLL à part. Après une mise à jour Steam, refaire une copie complète avec `bash bridge/build.sh`.

Pour conserver la régie entre deux lancements, démarrer `python3 main.py live`, puis `bash bridge/play.sh` dans un second terminal. HTTP écoute sur 127.0.0.1:8765, modifiable via `--port`, et la passerelle sur UDP 127.0.0.1:19861. Une seule session live à la fois. Les commandes HTTP sont locales, sans authentification. Ne pas exposer ces ports. En cas d'attente, vérifier le mode de jeu, les joueurs, la fenêtre active et `.local/player.log`.

## Portraits et couleurs

Sur cette machine les douze portraits sont déjà prêts. Sur un autre poste, exécuter `uv run --no-project --with UnityPy python tools/portraits.py` après installation du jeu. Les images restent dans le cache utilisateur, hors du dépôt. Sans ces fichiers, la régie utilise des emblèmes et la carte affiche des repères simples. Les bordures, les PV et le badge de frappe reprennent la couleur de traînée de chaque équipe. La balle et son trait prennent la couleur du dernier frappeur, ou le blanc si celui-ci est inconnu.

## Observation expérimentale sur invitation

Fermer le jeu et la régie avant de changer de mode. Lancer `python3 main.py live --play --observe`. Héberger soi-même un salon privé sur invitation, rester J1, prévenir ses amis et jouer sans équipes. Le jeu signale le mode hébergé, sans confirmer les paramètres de confidentialité. Vérifier les invitations dans le salon. Les parties rapides, classées et les invités ne sont pas pris en charge.

La copie modifiée transmet uniquement des observations sur le port UDP local 19862. Elle ignore les images rejouées par le moteur réseau. Tu gardes la manette et la revanche. La régie affiche ce qu'Ale aurait choisi à la place de J1. Elle ne mesure pas tes touches, donc considère l'action précédente comme inconnue. Elle ne renvoie aucune commande, ne réentraîne pas Ale et ne modifie ni les poids sauvegardés ni les historiques. Même en observation la copie diffère du client original. La compatibilité avec les règles de Steam et du jeu n'est pas garantie.

## Exercice et vérifications

```bash
python3 main.py lab --port 8766
python3 benchmark.py
OPENBLAS_NUM_THREADS=1 python3 -m unittest
```

Le laboratoire entraîne un modèle indépendant dans `runs/lab-v3.4/` sur une interception horizontale à une seule frappe. Le benchmark entraîne un modèle neuf sur 40 000 transitions (`--steps` et `--seed` pour changer) et compare ses réussites sur les mêmes 200 trajectoires réservées, avec l'état des couches et la diversité des actions. Il n'écrit aucune sauvegarde. Ces résultats portent uniquement sur l'exercice. Pour isoler une expérience, ajouter `--runs chemin` au lancement de la régie.

Les historiques de jeu se trouvent dans `runs/live-v3.4/episodes.jsonl` et `matches.jsonl`. En live, un épisode correspond à un KO marqué ou subi par Ale.
