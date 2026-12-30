# Ale, audit des entrées et des actions

Lecture seule du 30/12/2026 de `arena.py`, `bridge/Bridge.cs` et du code désassemblé de la DLL installée.
Rien n'a été essayé en jeu. **[Code]** = lu dans le code. **[À vérifier]** = déduction ou zone non lue.

## En bref

1. **Le plus gros manque est l'observation.** Ale ne voit ni son énergie, ni sa charge, ni si elle touche le sol, ni si elle ou la balle est figée. Elle peut donc déclencher spécial et parade, mais sans savoir quand.
2. **Sept combinaisons utiles manquent**, à savoir Bas, Haut, frappe Bas+côté (×2) et amorti dirigé (×3).
3. **Un libellé est faux**, car l'action « Smash » n'est pas le smash du jeu.
4. **Charge, parade et spécial ne manquent pas**, ils sont atteignables avec les 13 actions actuelles.

## Ce que font vraiment les commandes

| Technique | Condition dans le jeu [Code] | Avec les 13 actions |
|---|---|---|
| Charge | Garder Frappe après l'armement, le coup part au relâchement ou à la durée maximale | Oui, en répétant une action contenant Frappe |
| Charge puis visée | Direction tenue sans Frappe au moment de l'impact | Côtés oui. **Haut et Bas non**, sauf en attendant la charge maximale |
| Smash | En l'air, Gauche/Droite + Frappe **neuve**, sans Haut ni Bas. Au sol, il faut en plus un Saut neuf | Oui en l'air, par `Frappe ←/→`. Non au sol en une décision |
| Action `Smash` (Bas+Frappe) | Frappe basse au sol, frappe plongeante en l'air | Oui, mais **mal nommée** |
| Frappe plongeante dirigée | Bas+Frappe, puis côté tenu à l'impact | **Bas+côté+Frappe manque**, mais enchaîner sur Gauche/Droite est possible si le délai convient |
| Lob | Haut+Frappe | Oui |
| Amorti dirigé | Amorti + côté, ou Amorti + Bas, à l'impact | **Manque**, sauf pour les côtés par enchaînement |
| Parade | Amorti **maintenu**, mis en attente pendant l'armement, puis lu pendant la pause d'impact | Oui, par Frappe puis Amorti |
| Spécial | Pendant la pause d'impact, avec l'énergie pleine (ou un bonus), Frappe **neuve** OU Saisie **maintenue** | Oui, par Frappe puis Saisie |
| Chute rapide | Bas **neuf**, sans Saut, en l'air, état normal | **Manque** |
| Accroupi | Bas neuf au sol | **Manque** |
| Double saut | Saut **neuf** en l'air | Oui, mais il faut relâcher, car `Saut` puis `Saut →` ne compte pas |

### Spécial, pas de raccourci simultané
`AbilityEntity.NewSpecialInput()` teste Frappe neuve **ou** Saisie maintenue. Appuyer sur les deux ensemble n'est donc pas une commande distincte, et une action Frappe+Saisie n'est pas justifiée. Garder Frappe enfoncée ne relance rien. La Saisie, elle, fonctionne sans relâchement préalable. Certains personnages lisent ensuite d'autres touches pendant leur spécial (`UpdateSpecial`), ce qui n'est pas détaillé ici.

### Angles
- Dans la convention du jeu, 270° = vers le haut, 90° = vers le bas.
- Pour l'amorti, 270° neutre, 245°/295° sur les côtés, 90° avec Bas.
- Pour la frappe plongeante, l'angle dépend du personnage et du côté. Exemples avant/arrière avec Raptor 83°/97°, Dust & Ashes 44°/163°, Doombox 59°/160°.
- **Haut+côté+Frappe apporte peu**, car dans la règle commune, l'angle « haut avant » reprend l'angle « haut ». Quelques personnages ont leur propre calcul. Ne pas l'ajouter d'abord.

## Recommandations

### P0, corriger sans changer le réseau
- Renommer `Smash` en « Frappe basse ». Préciser que `Frappe ←/→` devient un smash en l'air.

### P1, informations à envoyer
Ces champs existent dans les données du jeu que la passerelle lit déjà.

| Information | Champ | Pourquoi |
|---|---|---|
| Énergie | `energy` | Savoir si le spécial est possible |
| Charge | `chargePower`, `abilityStateTimer` | Savoir quand relâcher |
| État du joueur | `playerState`, `hitPauseState` | Repérer la fenêtre parade/spécial et les commandes ignorées |
| Sol, murs, sauts | `onGround`, `onLeftWall`, `onRightWall`, `extraJumps` | Choisir entre smash, saut et chute rapide |
| Orientation | `heading` | Avant/arrière dépend d'elle |
| Balle | `ballState`, `flySpeed`, `flyDirection`, `hitstunTimer` | Une balle figée paraît aujourd'hui immobile |
| Vulnérabilité | `canBeHitByBall` | Éviter ou attaquer au bon moment |

Ajouter aussi **les 8 touches tenues** à la décision précédente. Aujourd'hui, l'observation n'indique que Frappe. Ale ignore si un nouveau Saut ou Amorti compterait comme un appui neuf.

### P2, actions à ajouter, à la fin de la liste
| Action | Masque |
|---|---|
| Haut | 4 |
| Bas | 8 |
| Frappe basse ← / → | 41 / 42 |
| Amorti ← / → | 65 / 66 |
| Amorti bas | 72 |

Total de 20 actions. Pour plus tard, on peut garder le smash depuis le sol (49 / 50) et le saut avec Amorti ou Saisie.
**À ne pas ajouter** Frappe+Saisie, provocations, les 256 combinaisons.

## Risques

- **Modèles existants.** Les entrées et les sorties changent de taille. Il faut un nouveau dossier et une migration testée. Ajouter à la fin garde le sens des 13 actions et des anciennes expériences.
- **Apprentissage.** 20 actions au lieu de 13 diluent l'exploration. Mesurer P1 seul avant P2, sinon on ne saura pas ce qui a aidé.
- **Rythme.** Une décision toutes les 3 images (50 ms) peut manquer une fenêtre courte. Mesurer la durée réelle des pauses d'impact avant de changer la cadence.
- **Appui neuf.** Passer de `Frappe` à `Frappe →` ne crée pas de nouvelle frappe, cela prolonge la charge.
- **Équité.** Énergie, minuteries et états exacts des adversaires dépassent parfois ce qu'un humain voit. Commencer par les données d'Ale et de la balle.
- **Protocole.** Tout nouveau champ demande une version 3 du paquet, avec refus explicite de l'ancienne.

## À vérifier en jeu

1. Moment exact où la direction est lue à l'impact, donc si « Amorti puis Droite » suffit.
2. Valeur de l'énergie pleine et durée maximale de charge.
3. Durée des pauses d'impact selon la vitesse de balle.
4. Visée du lancer après Saisie, non étudiée ici.
5. Remplissage correct de ces champs pour les 12 personnages.

## Preuves (méthodes lues)

`HittingEntity.GetHitAngle`, `NeutralSwingAbility.Update`, `SmashAbility.CheckActivation`, constructeurs de `SmashAbility` et `DownAirSwingAbility`, `SpecialAbility.CheckActivation`, `AbilityEntity.NewSpecialInput`, `CanActivateSpecialFromHitstun`, `CheckParryInput`, `CheckParryBuffer`, `CrouchAbility.CheckActivation`, `MovableEntity.CheckJumpAndFastFall`, `SetEntityValues` des personnages. Côté dépôt, `KEYS` et `obs()` dans `arena.py`, `Frame()` et `Input()` dans `Bridge.cs`.
