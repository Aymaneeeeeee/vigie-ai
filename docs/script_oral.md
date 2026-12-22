# Script oral de soutenance

Durée indicative : 10 à 12 minutes avec une démonstration de 2 à 3 minutes. Les durées restent à adapter au rythme de parole.

## Diapositive 1 — Détection précoce de fumée en vidéo

Je présente Vigie AI, un projet de Computer Vision consacré à la détection de fumée dans des séquences de caméra fixe. Le livrable associe les expérimentations fournies à une application permettant de vérifier les scores, les erreurs et les explications visuelles. Je distingue tout au long de cet exposé les résultats précalculés et les nouvelles inférences. Les performances disponibles sont limitées : je les présenterai telles qu’elles sont, sans les transformer en promesse de surveillance opérationnelle.

## Diapositive 2 — Détecter une évolution, pas un rectangle

Le signal étudié est un panache qui devient visible au cours du temps. Une seule image peut être ambiguë, notamment avec les nuages ou les changements d’éclairage. L’objectif est donc de classer un événement vidéo en tenant compte de son évolution. La sortie ne représente pas un objet localisé : aucune boîte englobante n’est produite. Le titre incendie ne doit pas laisser croire à une validation spécifique des flammes isolées, absente du corpus évalué ici.

## Diapositive 3 — 164 extraits, 82 dates

Le manifeste définit précisément les séquences retenues. Pour chaque date, le projet utilise un extrait négatif avant l’événement et un extrait positif autour de la première apparition annotée. Le regroupement par date évite qu’une paire d’extraits très liée se retrouve à la fois en apprentissage et en test. Cela ne garantit toutefois pas une séparation géographique : certains sites peuvent revenir à des dates différentes. Le nombre de séquences de test reste petit, et l’équilibre des classes diffère d’une surveillance réelle.

## Diapositive 4 — EfficientNet-B0 + LSTM

Je réutilise l’architecture exacte du projet. Le backbone gelé produit des activations, auxquelles on soustrait une référence de scène obtenue sur les trois premières observations. Les différences sont résumées par des descripteurs profonds et des statistiques spatiales. Une projection compacte puis un LSTM traitent quatre observations postérieures à la référence. L’application importe directement ce code et charge les poids existants ; aucune phase d’apprentissage ne se produit au lancement.

## Diapositive 5 — Deux observations pour confirmer

La règle de persistance évite de confirmer un pic isolé. Elle impose de disposer de deux scores successifs au-dessus du seuil. Trois observations initialisent la référence, puis quatre permettent la première sortie ; une huitième observation permet la première confirmation. À une observation par minute, il faut donc environ sept minutes depuis le début. Cette chronologie doit être distinguée du délai calculé depuis l’apparition annotée, dont je parlerai dans les résultats.

## Diapositive 6 — Ce que l’archive permet d’affirmer

L’audit impose une distinction essentielle. Le dossier reçu provient de Projet_Vigie.zip, et non de l’archive T4 mentionnée dans la demande. Le notebook ne contient pas les sorties d’une exécution finale. Je ne peux donc pas attribuer les tableaux à un entraînement GPU final. Les poids LSTM permettent une véritable nouvelle inférence. Pour la seconde méthode, seuls les scores sont disponibles : l’application les compare mais ne prétend pas disposer d’un modèle sérialisé absent.

## Diapositive 7 — LSTM : rappel élevé, fausses alertes nombreuses

Au seuil équilibré, le LSTM retrouve quinze événements positifs sur vingt et un, mais déclenche aussi quatorze fausses alertes parmi les vingt et un négatifs. La précision se situe autour de cinquante-deux pour cent et l’AUC est proche de zéro virgule cinq. Ces résultats ne démontrent pas une séparation robuste des classes. Le délai médian de soixante secondes concerne seulement les événements retrouvés, depuis l’apparition annotée qui est alignée dans les extraits positifs. Il ne correspond pas à une analyse complète démarrant en une minute.

## Diapositive 8 — La méthode locale privilégie le rappel

La régression logistique exploite des changements locaux de luminosité, texture et désaturation. Elle retrouve davantage de positifs au seuil choisi, mais classe presque tous les négatifs comme alertes. Le gain de rappel doit donc être interprété avec les faux positifs, et non seul. Cette comparaison a été conduite après examen du premier test ; elle reste exploratoire. Dans l’application, un seuil commun sert à explorer le compromis sur les mêmes scores, tout en rappelant les seuils validés propres à chaque méthode.

## Diapositive 9 — Les confusions font partie du résultat

Une démonstration scientifique ne doit pas sélectionner uniquement un exemple réussi. Les quatre types de décision sont donc accessibles. Le jury peut observer les images, lire les scores et déplacer le seuil pour voir comment la décision change. Les contextes réels sont présentés pour analyser les confusions, mais ne sont pas utilisés comme entrées du modèle. Explorer ce test ne doit pas être confondu avec une nouvelle validation ou une estimation indépendante des performances.

## Diapositive 10 — Grad-CAM : une contribution, pas une preuve

Grad-CAM permet d’inspecter les régions qui contribuent positivement au logit courant. La référence et la fenêtre temporelle sont maintenues fixes ; le gradient est calculé par rapport aux activations. Une carte chaude peut mettre en évidence une région pertinente ou un raccourci visuel du modèle. Ce n’est ni une segmentation ni une preuve que la fumée est effectivement présente. Je présente séparément les planches enregistrées à l’origine et les cartes nouvellement calculées.

## Diapositive 11 — Une chaîne complète, exécutée localement

L’application sépare la présentation de l’inférence. Le navigateur importe une vidéo et affiche sa progression ; le backend décode les observations, charge les poids et applique la même règle temporelle que l’expérience. Les analyses sont stockées localement dans SQLite et peuvent être consultées ou supprimées. Les ressources graphiques ne dépendent pas d’un CDN. Après l’installation initiale et la mise en cache des poids ImageNet, la démonstration fonctionne hors ligne.

## Diapositive 12 — Un parcours vérifiable devant le jury

Je commence par les archives réelles afin de rendre la démonstration indépendante du réseau et de la durée d’acquisition. Je montre un vrai positif, puis un échec, avant de modifier le seuil. Je passe ensuite à une nouvelle inférence et à une carte Grad-CAM. Si j’utilise la vidéo accélérée préparée pour l’essai d’intégration, je précise explicitement que son pas court est hors distribution : elle prouve le fonctionnement de la chaîne logicielle, pas une nouvelle performance scientifique.

## Diapositive 13 — Vérifier le logiciel, respecter les limites du modèle

Les tests reproduisent les bilans enregistrés et vérifient la règle de confirmation, les erreurs de l’API, le chargement du modèle et Grad-CAM. Le parcours navigateur utilise réellement le backend et le LSTM. L’écart numérique sur les quatre séquences fournies reste très faible. Ces vérifications ne prouvent pas la généralisation du détecteur. L’acquisition caméra reste à vérifier sur du matériel physique ; les tests de robustesse synthétiques ne remplacent pas une évaluation terrain.

## Diapositive 14 — Une base expérimentale transparente

Le livrable aboutit à une application fonctionnelle qui conserve les résultats existants et rend leurs limites visibles. La prochaine étape scientifique serait un protocole indépendant avec des négatifs de surveillance continue, une séparation géographique et une mesure des fausses alertes par heure. Il faudrait également étudier la calibration et les changements de scène avant d’envisager un usage opérationnel. Les données proviennent de FIgLib et HPWREN, avec les restrictions d’usage rappelées dans le rapport. Je peux maintenant répondre à vos questions et parcourir les exemples avec vous.
