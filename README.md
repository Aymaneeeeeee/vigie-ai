# VIGIE AI

Application française de démonstration : React, TypeScript, Vite, Tailwind, Recharts, Lucide ; API FastAPI, PyTorch, Torchvision, OpenCV, FFmpeg et SQLite. Le modèle réalise une **classification d’événement vidéo**, sans boîte englobante.

## Démarrer sur ce poste

Les dépendances et les poids EfficientNet ont été installés. Double-cliquer sur **lancer.cmd**, ou ouvrir PowerShell dans ce dossier :

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1
```

Ouvrir **http://127.0.0.1:8000**. Une seule commande sert l’API et le frontend compilé, sans CDN ni connexion Internet. Sous Windows, le script démarre le serveur en arrière-plan, attend sa disponibilité puis ouvre le navigateur. Un serveur VIGIE AI déjà actif est réutilisé. Le port 8000 doit être libre au premier démarrage. Les logs sont dans `runtime/server.out.log` et `runtime/server.err.log`.

Arrêter le serveur lancé par le script :

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop.ps1
```

Première installation sur un autre poste : Python **3.13**, Node **24** et npm sont nécessaires (Python 3.12 convient aussi avec des versions PyTorch compatibles). Le script Windows utilise explicitement Python 3.13 ; remplacer `py -3.13` si nécessaire.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start.ps1
```

Le téléchargement initial des bibliothèques et des poids ImageNet nécessite Internet. FFmpeg est fourni par `imageio-ffmpeg`, sans installation système. L’application est ensuite utilisable hors ligne. Le notebook original conserve ses propres instructions d’installation et reste autonome.

Linux : Python 3.12/3.13, Node 24 et npm installés :

```bash
bash scripts/bootstrap.sh
bash scripts/start.sh
```

Les scripts Linux sont fournis ; l’exécution a été validée sur Windows uniquement. Docker n’est pas requis pour cette démonstration locale, notamment pour conserver un accès simple à la caméra USB.

## Développement

Terminal backend, depuis la racine :

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal frontend :

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Interface de développement : **http://127.0.0.1:5173**. Vite relaie `/api` vers FastAPI. Documentation API : **http://127.0.0.1:8000/docs**. Après une modification frontend, `npm.cmd run build` dans `frontend` actualise la version servie sur le port 8000 ; redémarrer le backend si `dist` n’existait pas à son lancement.

## Organisation et conservation scientifique

| Dossier | Contenu |
|---|---|
| `Vigie/` | 41 fichiers scientifiques fournis, conservés à l’identique : notebook, rapport original, sources, caractéristiques, poids et résultats |
| `backend/` | API, adaptation du modèle et calcul des métriques à partir des scores enregistrés |
| `frontend/` | Application React responsive, dépendances verrouillées par package-lock.json |
| `runtime/` | SQLite, vidéos importées et images décodées des nouvelles analyses ; uniquement local |
| `docs/` | Audit, rapport complémentaire PDF/Markdown, PowerPoint, script oral, questions du jury et preuves des essais |
| `scripts/` | Installation, lancement, audit, génération documentaire et essai navigateur |
| `tests/` | Tests des métriques, de l’API, du modèle réel et de Grad-CAM |

`docs/audit.json` fournit l’inventaire SHA-256 de chaque fichier scientifique et sa comparaison avec l’archive `Projet_Vigie.zip`. Les 41 fichiers correspondent à l’archive fournie. Aucun entraînement n’a été lancé ; `lancer.py` d’origine, qui relance des expériences, n’est pas utilisé par la nouvelle application.

## Modèles réellement disponibles

1. **EfficientNet-B0 + LSTM** : architecture et prétraitement de `Vigie/modele.py` importés directement. Poids temporels `resultats/detecteur.pt`, chargement `weights_only=True`. EfficientNet ImageNet V1 gelé. Seuil équilibré validé : **0,21**. Inférence réelle vidéo et caméra, GPU automatique si une version CUDA de PyTorch et un GPU compatible sont disponibles. Le poste a été testé sur CPU ; une installation CPU de PyTorch ne devient pas CUDA automatiquement.
2. **Changements locaux + régression logistique** : `changements.py`, seuil équilibré **0,46**. Les scores et métriques de test sont fournis, **les poids sérialisés sont absents**. Comparaison réelle des scores précalculés disponible ; aucune nouvelle inférence n’est proposée pour cette méthode. Aucun réentraînement implicite.

L’archive nommée `Vigie_T4.zip` et les sorties GPU finales décrites dans la demande ne sont pas présentes. Le notebook fourni contient 15 cellules de code, aucune sortie ni compteur d’exécution. Le rapport complémentaire utilise exclusivement les résultats de cette archive ; il ne les attribue pas à une expérience GPU finale.

## Utiliser l’application

- **Vue d’ensemble** : compteurs SQLite, métriques issues des scores réels, exemples VP/VN/FP/FN fournis. Les catégories des exemples sont celles du seuil original ; leur décision explorée peut changer avec le curseur.
- **Détection vidéo** : MP4/MOV/AVI, aperçu navigateur si le codec est pris en charge, pas temporel, confirmation de la référence propre. Les fichiers sont décodés par FFmpeg puis analysés en tâche de fond ; le statut est interrogé périodiquement.
- **Surveillance** : import vidéo ou caméra USB connectée au serveur, indice 0 à 8. Acquisition jusqu’à 20 vues, scores mis à jour à partir de la huitième. Arrêt manuel disponible. L’accès physique à une caméra n’a pas été validé sur ce poste. Les flux RTSP/IP et la webcam distante du navigateur ne sont pas intégrés.
- **Explicabilité** : planches Grad-CAM originales et génération réelle avec les poids LSTM. Depuis le résultat d’une analyse, le bouton d’explication calcule sa propre carte, identifiée par le nom de la vidéo. Le curseur de la démonstration permet aussi de choisir une observation d’archive. Grad-CAM n’explique pas la régression logistique.
- **Performances** : accuracy, précision, rappel, F1, matrice de confusion, ROC, précision-rappel, erreurs et contextes réels.
- **Comparaison** : deux méthodes sur les mêmes 42 extraits, au même seuil exploré. Les seuils validés propres à chaque méthode sont rappelés. Le curseur ne change aucun fichier de résultats.
- **Historique** : consultation et suppression locales ; les analyses en cours ne peuvent pas être supprimées. Après un redémarrage, les travaux interrompus sont indiqués en erreur et ne reprennent pas automatiquement.

Le score d’extrait est `max(min(p[t-1], p[t]))`. Une alerte est confirmée au second score consécutif supérieur ou égal au seuil. Il ne s’agit ni d’une confiance calibrée ni d’une probabilité d’incendie démontrée.

## Cadence et limites

Prétraitement exact : décodage RGB 384×216 avec redimensionnement FFmpeg `area`, puis interpolation PyTorch bilinéaire 160×288 avec antialiasing et normalisation ImageNet. La référence est la moyenne des activations des trois premières vues. Les quatre vues de la fenêtre temporelle sont postérieures à la référence ; première sortie à l’indice 6 et première confirmation à l’indice 7.

À une vue par minute : huit observations nécessitent environ **7 minutes depuis le début**. Le délai médian de 60 s du test se mesure **depuis l’apparition annotée**, qui se trouve à la septième observation positive ; ce n’est pas le délai depuis l’import. La vidéo doit être assez longue pour fournir huit observations au pas choisi. Un pas hors de 50 à 70 s est signalé hors distribution. Le programme traite au maximum 240 observations, avec une référence fixe unique.

La démonstration lit les images réelles accélérées ; ses scores restent ceux de l’expérience originale. `scripts/prepare_demo.py` produit une vidéo d’essai de ces images à 1 vue/s, destinée à vérifier l’intégration : sa nouvelle inférence au pas de 1 s est explicitement hors distribution. Elle n’est pas une nouvelle mesure scientifique.

Les faux positifs sont nombreux (14/21 négatifs pour le LSTM équilibré). Le corpus comprend 82 dates, réparties 44/17/21, avec deux extraits par date. Taille du test, équilibre artificiel des classes, répétition de sites, négatifs précédant un feu et comparaison secondaire exploratoire limitent la généralisation. Les perturbations synthétiques de `simulations.csv` restent séparées des observations réelles. Aucune métrique spécifique aux flammes isolées, à la vapeur réelle ou aux alarmes par heure n’est revendiquée. Prototype pédagogique, sans usage de sécurité.

## Tests et reproductibilité

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx playwright python-pptx reportlab
.\.venv\Scripts\python.exe -m pytest tests -q
cd Vigie
..\.venv\Scripts\python.exe -m unittest -v
cd ..\frontend
npm.cmd test
npm.cmd run build
npm.cmd audit
cd ..
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe scripts\prepare_demo.py
.\.venv\Scripts\python.exe scripts\browser_test.py http://127.0.0.1:5173
.\.venv\Scripts\python.exe scripts\audit.py
```

L’essai navigateur requiert les deux serveurs démarrés et crée puis supprime une analyse de `demo-test.mp4`. Il est destiné à un environnement de démonstration sans autre analyse de même nom. Les tests API utilisent une base temporaire séparée. L’essai d’inférence nécessite les poids EfficientNet déjà en cache ou Internet au premier chargement.

Résultats consignés dans `docs/validation.md` et `docs/browser-tests.json`. Environnement exact installé : `backend/requirements-lock.txt` (inclut les outils de test et de génération). Le fichier `backend/requirements.txt` décrit les dépendances applicatives ; le verrou correspond au poste Windows Python 3.13. Les versions d’origine restent dans `Vigie/versions.txt`.

## Soutenance

- `docs/Rapport_VIGIE_AI.pdf` et `docs/rapport.md` : complément au rapport original, avec résultats et limites vérifiables.
- `docs/Soutenance_VIGIE_AI.pptx` : 14 diapositives éditables avec notes orales.
- `docs/script_oral.md`, `docs/questions_jury.md` : préparation à l’exposé et aux questions.
- `docs/dashboard.png`, `docs/mobile.png` : captures de l’application testée.

Régénérer les documents avec `.\.venv\Scripts\python.exe scripts\generate_docs.py`.

## Références et attribution

Data courtesy of HPWREN, University of California San Diego. Les données HPWREN ne doivent pas servir d’outil de décision ni remplacer de tels outils. Sources FIgLib sous CC BY-NC 4.0, images redimensionnées et cartes adaptées ; aucune approbation des auteurs n’est sous-entendue. Mentions complètes : `Vigie/CREDITS.txt`.

- [FIgLib et SmokeyNet, Dewangan et al.](https://doi.org/10.3390/rs14041007)
- [HPWREN](https://www.hpwren.ucsd.edu/) · [Licence CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
- [FastAPI — fichiers importés](https://fastapi.tiangolo.com/tutorial/request-files/)
- [Torchvision — EfficientNet-B0](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html) : le projet conserve son prétraitement expérimental propre, et non les transforms par défaut de cette documentation.
