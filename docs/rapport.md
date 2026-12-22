# VIGIE AI — Application de classification temporelle de fumée

## Statut scientifique du livrable

Ce document complète le rapport original sans le remplacer. Il rend les résultats disponibles consultables dans une application web et décrit leur intégration. Les 41 fichiers scientifiques fournis ont été conservés à l’identique de Projet_Vigie.zip. Aucun entraînement ni recalcul écrasant les résultats d’origine n’a été lancé.

La demande mentionne Vigie_T4.zip et une expérience GPU finale. Ces éléments ne figurent pas dans le dossier reçu. Le notebook Vigie_Colab.ipynb contient 15 cellules de code, sans sortie ni compteur d’exécution. Les résultats ci-dessous proviennent donc des fichiers bilan.json et comparaison.json fournis, sans attribution à une exécution GPU finale.

## Problème et données

Le problème est une classification d’événement vidéo : détecter un panache visible à partir de l’évolution d’une scène fixe. Il ne s’agit pas de détection d’objets avec rectangles ni de localisation d’un foyer. Le corpus provient de FIgLib/HPWREN, avec des vues espacées d’environ une minute.

Le manifeste fixe 82 dates et deux extraits de 20 vues par date : 164 extraits au total. Les divisions comprennent 44 dates/88 extraits d’apprentissage, 17 dates/34 extraits de validation et 21 dates/42 extraits de test. Les extraits d’une même date restent dans une seule division. La répétition de sites entre dates limite cependant l’indépendance géographique.

Pour une première apparition annotée à l’indice k, les extraits sont [k−38:k−18] (négatif) et [k−6:k+14] (positif). L’annotation du panache se situe ainsi à la septième observation de l’extrait positif. Les classes sont équilibrées artificiellement ; les négatifs proviennent de scènes avant un feu. Le protocole ne mesure pas les alarmes par heure de surveillance continue.

## Architecture et prétraitement conservés

FFmpeg décode en RGB et redimensionne à 384×216 avec interpolation area. Le code d’origine applique ensuite une interpolation bilinéaire avec antialiasing à 160×288 et la normalisation ImageNet. EfficientNet-B0 ImageNet V1 gelé produit les activations convolutives.

La référence fixe correspond à la moyenne des activations des trois premières vues, qui doivent être sans fumée. La différence à la référence produit 1 280 descripteurs profonds et huit statistiques spatiales. La projection 1 280→24 avec tanh est concaténée aux huit statistiques pour alimenter un LSTM de 20 unités sur quatre vues. Une couche linéaire produit un logit, transformé par sigmoid pour l’affichage.

Le premier score correspond à l’indice 6. La confirmation utilise deux scores consécutifs supérieurs ou égaux au seuil, donc au plus tôt à l’indice 7. Le score d’extrait est le maximum des minima entre paires successives. La référence n’inclut pas d’image future ; les tests d’origine vérifient l’absence d’influence de modifications futures sur les premières sorties.

Les poids temporels sont chargés depuis detecteur.pt avec weights_only=True ; aucune architecture de remplacement n’est entraînée. Le périphérique est choisi automatiquement par torch.cuda.is_available(). Les essais d’intégration ont été réalisés sur CPU.

## Résultats réels disponibles

Politiques équilibrées sélectionnées sur validation, test de 42 extraits (21 positifs et 21 négatifs) :

| Indicateur | EfficientNet-B0 + LSTM | Changements locaux + régression logistique |
|---|---:|---:|
| Seuil équilibré | 0,21 | 0,46 |
| Vrais positifs | 15 | 18 |
| Faux positifs | 14 | 18 |
| Faux négatifs | 6 | 3 |
| Vrais négatifs | 7 | 3 |
| Accuracy | 52,38 % | 50,00 % |
| Précision | 51,72 % | 50,00 % |
| Rappel | 71,43 % | 85,71 % |
| F1 | 0,6000 | 0,6316 |
| AUC ROC | 0,4921 | 0,5646 |
| Average precision | 0,5181 | 0,5740 |
| Délai médian des vrais positifs | 60 s | 120 s |
| Rappel à 5 minutes | 52,38 % | 71,43 % |

Les délais se mesurent depuis l’apparition annotée, et uniquement parmi les événements effectivement détectés pour la médiane. Le délai de première confirmation depuis le début d’une nouvelle acquisition est d’environ sept minutes au pas de 60 s ; ces deux notions ne doivent pas être confondues.

Le LSTM ne présente pas une bonne séparation globale sur ce test (AUC proche de 0,5). Le rappel relativement élevé au seuil équilibré s’accompagne de 14 fausses alertes sur 21 négatifs. La seconde méthode augmente le rappel mais aussi le nombre de fausses alertes ; sa comparaison est exploratoire car le premier test avait déjà été examiné.

Le code de cette seconde méthode calcule des statistiques locales de luminosité, contraste et désaturation, puis utilise StandardScaler et LogisticRegression. Les scores test sont disponibles dans comparaison.csv ; aucun poids sérialisé ne permet une nouvelle inférence sans réentraînement. L’application compare ses scores mais bloque l’inférence de cette méthode.

## Application et provenance des résultats

Le frontend React/TypeScript utilise Vite, Tailwind, Recharts et Lucide. L’API FastAPI importe directement le modèle scientifique et réalise l’acquisition/décodage, l’inférence temporelle et Grad-CAM. SQLite conserve les nouvelles analyses localement. Un travailleur de fond traite les analyses ; l’interface consulte leur progression sans bloquer la navigation.

Les exemples VP, VN, FP et FN sont les véritables séquences redimensionnées fournies avec l’expérience. La lecture est accélérée pour la soutenance, mais les courbes portent explicitement la mention précalculée. Une nouvelle analyse est étiquetée inférence réelle. Les prédictions de test ne sont pas ajoutées à l’historique comme si elles provenaient d’un import utilisateur.

Le curseur explore les scores enregistrés et recalcule matrice de confusion et métriques ; il ne sélectionne pas un nouveau seuil validé. Les seuils d’origine restent visibles et les fichiers scientifiques ne sont pas modifiés.

## Explicabilité et confusions

Grad-CAM utilise le logit courant, la référence et l’historique fixes. La dérivée est calculée par rapport aux activations convolutives ; une pondération spatiale des gradients est combinée aux activations de l’image courante, puis passée par ReLU et normalisée. La carte indique une contribution positive au score, pas une segmentation ni une preuve de présence de fumée.

Les faux positifs et faux négatifs sont consultables selon les contextes annotés : nuages, voile à l’horizon, nuit et lumières, ciel dégagé ou éblouissement. Ces annotations servent à l’évaluation et non à l’entrée du modèle. Les perturbations de robustesse (voile diffus, nuage mobile, jet de vapeur, halo lumineux) sont synthétiques, appliquées aux images de test. Elles ne doivent pas être assimilées à une validation sur vapeur réelle ou à un nouveau corpus terrain.

## Vérification et limites d’intégration

Les métriques issues des scores enregistrés reproduisent exactement les deux bilans équilibrés d’origine. Une nouvelle inférence CPU sur chacune des quatre séquences reproduit les scores avec un écart absolu maximal inférieur à 0,000020 (valeurs exactes dans audit.json), compatible avec les différences numériques d’environnement. Cette vérification ne constitue pas une nouvelle expérience d’apprentissage.

La validation comprend les cinq tests scientifiques d’origine, les tests API/unitaires avec inférence et Grad-CAM réelles, les tests frontend de confirmation et un parcours navigateur complet. Le navigateur a importé un MP4 construit à partir des images réelles, lancé le modèle, affiché sa carte Grad-CAM, consulté puis supprimé l’analyse. Cette vidéo accélérée est marquée hors distribution et n’est pas ajoutée au bilan scientifique.

L’interface est vérifiée à 1 440 px et 390 px. Les erreurs de modèle, de référence non confirmée, d’indice hors séquence et de format vidéo sont explicites. La caméra USB locale est implémentée mais aucun essai physique sur matériel n’est attesté. Les flux IP/RTSP ne sont pas intégrés. L’exécution GPU et les scripts Linux ne sont pas validés dans cet environnement Windows CPU.

Les hypothèses de caméra fixe, référence propre, cadence voisine de la minute, fenêtre bornée et référence unique restent contraignantes. La détection de flammes isolées, la calibration probabiliste, la généralisation géographique et les alarmes par heure ne sont pas établies. Un usage opérationnel exigerait une évaluation indépendante, des négatifs de surveillance continue et une analyse de dérive. Ce prototype est exclusivement académique.

## Attribution

Data courtesy of HPWREN, University of California San Diego. Les données HPWREN ne doivent pas être utilisées comme outil de décision ni remplacer de tels outils. FIgLib, Dewangan et al. (2022), DOI 10.3390/rs14041007 ; licence CC BY-NC 4.0. Images redimensionnées, cartes et perturbations adaptées dans le projet, sans approbation sous-entendue des auteurs. Références complètes dans Vigie/CREDITS.txt.
