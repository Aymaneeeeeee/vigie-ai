# Validation de VIGIE AI

Validation réalisée sur Windows, Python 3.13.18, Node 24.15.0, CPU. Les bibliothèques installées sont consignées dans `backend/requirements-lock.txt` et `frontend/package-lock.json`.

| Vérification | Résultat |
|---|---|
| Tests API et unitaires (`python -m pytest tests -q`) | 9 réussis, dont inférence LSTM et génération Grad-CAM réelles |
| Tests scientifiques d’origine (`python -m unittest -v`, dans Vigie) | 5 réussis : indices, confirmation, causalité, seuils et séparation des dates |
| Tests frontend (`npm.cmd test`) | 3 réussis : pic isolé, égalité au seuil et score par paires |
| Compilation TypeScript / Vite (`npm.cmd run build`) | Réussie ; ressources servies localement |
| Audit npm (`npm.cmd audit`) | Aucune vulnérabilité signalée |
| Parcours navigateur sur Vite, port 5173 | Réussi |
| Parcours navigateur sur la version compilée, port 8000 | Réussi, 7 contrôles, aucune erreur JavaScript |
| Responsive | Vérifié à 1 440 px et 390 px, aucun débordement horizontal mobile |
| Scripts Windows d’arrêt et de démarrage | Exécutés avec succès ; ouverture du navigateur après disponibilité du serveur |
| Conservation des fichiers scientifiques | 41/41 identiques à l’archive fournie |
| Reproduction des métriques enregistrées | Bilans équilibrés des deux méthodes reproduits exactement à partir des scores |
| Reproduction CPU des quatre séquences fournies | Écart maximal aux scores enregistrés : 0,0000199676 |

Le parcours navigateur couvre la connexion à l’API, les métriques du dashboard, la sélection et la lecture d’un exemple FP, le changement de méthode et de seuil, l’import d’un MP4, son décodage FFmpeg, l’inférence réelle, la confirmation, l’affichage hors distribution, Grad-CAM, la consultation SQLite, la suppression et la navigation mobile. Résultats structurés : `browser-tests.json`. Captures : `dashboard.png` et `mobile.png`.

La vidéo d’intégration est construite à partir des images réelles de VP.npy, à une vue par seconde. Son inférence au pas de 1 s est signalée hors distribution. Elle sert à vérifier la chaîne logicielle et ne modifie pas le bilan scientifique. Les tests API utilisent un stockage temporaire isolé ; l’essai navigateur crée et supprime son analyse locale.

L’audit `audit.json` inventorie chaque fichier fourni, compare ses empreintes à Projet_Vigie.zip, examine les compteurs et sorties du notebook, vérifie la structure du corpus et mesure les écarts numériques des inférences.

Le PowerPoint généré contient 14 diapositives, toutes accompagnées de notes orales. Le rapport PDF et les sources Markdown sont générés séparément du rapport original.

## Limites non levées

- Poids de la régression logistique absents : comparaison précalculée uniquement.
- Archive T4 et résultats GPU finaux absents ; aucun résultat CPU n’est réétiqueté GPU.
- Caméra USB physique, scripts Linux et autres codecs de caméra non testés sur matériel réel. La vérification CUDA complémentaire est détaillée ci-dessous.
- MOV/AVI acceptés et décodés par FFmpeg, mais le parcours navigateur complet a utilisé MP4. L’aperçu HTML dépend du codec pris en charge par le navigateur.
- Une alerte nécessite huit observations ; les vidéos trop courtes au pas choisi donnent une erreur explicite. Les trois vues initiales propres et le plan fixe restent des hypothèses confirmées par l’utilisateur.
- Un avertissement de dépréciation du TestClient Starlette concernant httpx apparaît dans les tests ; les tests réussissent. Il ne concerne pas le traitement des vidéos par l’application.
- Le prototype ne démontre pas une détection opérationnelle fiable : les faux positifs du test sont nombreux et aucune fréquence d’alertes par heure n’est évaluée.

## Vérification avant publication GitHub

Les 9 tests API/unitaires ont également réussi avec PyTorch 2.14.1+cu130 et CUDA disponible, incluant une inférence réelle et Grad-CAM. Une incompatibilité du backward cuDNN avec le LSTM en mode évaluation a été corrigée dans l’adaptateur API : Grad-CAM utilise temporairement les kernels natifs, puis restaure le réglage cuDNN. Le modèle reste en mode évaluation et les fichiers scientifiques demeurent inchangés. Le test vérifie aussi ces deux propriétés.

Les 3 tests frontend et la compilation TypeScript/Vite ont été relancés avec succès avant publication. Cette validation logicielle CUDA ne constitue pas une nouvelle expérience scientifique ni les résultats GPU finaux absents du notebook fourni.
