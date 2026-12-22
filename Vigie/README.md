# Vigie • Sujet 15

**Pour voir les résultats immédiatement**, ouvrir le fichier Vigie.html fourni avec le projet dans un navigateur moderne avec JavaScript. Il contient les images du test et tous les scores. Il fonctionne hors ligne. Les curseurs servent à explorer les résultats déjà calculés. Le rapport présente l’expérience au seuil fixé sur la validation.

## Utilisation

Le notebook autonome Vigie_Colab.ipynb réexécute les étapes depuis les MP4 publics dans une nouvelle session Colab. Choisir « Tout exécuter ». Aucune clé, aucun montage de Drive, aucun paramètre à modifier. Le téléchargement des archives et des poids nécessite une connexion. Le stockage de Colab est temporaire. Le notebook produit une archive locale dans le dossier parent du projet. Les versions de PyTorch, le décodeur et le matériel peuvent faire varier les scores.

En local, utiliser Python 3.12, FFmpeg accessible dans le PATH pour les vidéos, et exécuter depuis le dossier extrait. Le fichier requirements.txt utilise les combinaisons de torch et torchvision compatibles choisies par pip. Les versions de l’expérience figurent dans versions.txt.

```bash
python -m venv .venv
# Linux et macOS
source .venv/bin/activate
# Sous Windows PowerShell, utiliser à la place .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Au premier démarrage, torchvision récupère les poids ImageNet d’EfficientNet-B0 si nécessaire. L’application charge la tête temporelle entraînée et affiche des exemples. Pour une nouvelle vidéo, choisir « Importer une vidéo ». Utiliser un plan fixe commençant sans fumée. Il faut au moins huit observations. Le pas de référence est de 60 secondes pour une vidéo en temps réel. Une résolution temporelle différente est une expérience hors distribution. Éviter les résumés accélérés pour ce mode. Pour FIgLib, utiliser le manifeste et les décalages publiés. L’application traite les 240 premières vues au maximum et utilise une seule référence fixe.

## Reproduire les mesures

Les commandes suivantes écrivent dans resultats/. Conserver une copie des résultats fournis pour comparer des variantes. La reproduction à partir des caractéristiques évite les gros téléchargements.

```bash
python -m unittest -v
python experience.py
```

Pour régénérer aussi les caractéristiques et les cartes depuis les vidéos publiques, utiliser dans cet ordre les trois commandes suivantes. Le dossier cache/ mémorise les extraits décodés. En cas d’indisponibilité d’un MP4, le téléchargement signale l’erreur et garde ce qui est déjà décodé.

```bash
python donnees.py
python experience.py
python robustesse.py
```

## Organisation

- **sources.json** donne l’URL MP4, les secondes relatives, le lot et le contexte visuel des négatifs de test. L’index d’origine d’une séquence s’obtient en remplaçant le nom du MP4 par index.html.
- **donnees.npz** regroupe les caractéristiques en float16, les classes, les dates, les lots et le temps de chaque vue. Les dates, types et horodatages servent exclusivement à la séparation et à l’évaluation.
- **modele.py** implémente le prétraitement RGB, EfficientNet-B0 gelé, la référence de scène, la fenêtre LSTM et Grad-CAM. **experience.py** entraîne la partie temporelle et exporte les résultats.
- **resultats/detecteur.pt** contient les paramètres de la projection, du LSTM, de la couche de sortie et de la normalisation. Charger avec weights_only=True et le modèle fourni.
- **resultats/validation.csv** compare les seuils de validation. **bilan.json** donne les trois politiques au test. **seuils_test.csv** sert à l’exploration après évaluation. **traces.json** et **predictions.csv** contiennent les scores temporels et les erreurs. **apprentissage.csv** suit la perte. **courbes.png** regroupe ROC, précision-rappel et le compromis FP/FN.
- **robustesse.py** produit **simulations.csv**, ainsi qu’un exemple de chaque décision disponible. Les fichiers .npy contiennent les vues originales redimensionnées, .jpg les cartes et .json la trace associée.
- **test_projet.py** vérifie notamment le découpage et l’absence d’influence d’images futures. **CREDITS.txt** fournit les sources, la licence des archives et les mentions d’attribution.

## Protocole et limites

La sélection initiale utilise la première caméra dont le nom finit par mobo-c pour chaque date disponible avant 2026 dans l’ordre du catalogue, puis 108 indices espacés régulièrement. On exclut les séries sans zéro, trop courtes, dont les écarts sortent de 50 à 70 secondes ou dont le résumé n’est pas décodable avec le nombre d’images annoncé. Le manifeste fige les 82 séries retenues même si le catalogue change. Les deux extraits de chaque date restent groupés.

Soit k l’indice de la première apparition annotée. En notation Python, les extraits sont [k−38:k−18] et [k−6:k+14]. Le premier est négatif. Le second contient six vues initiales sans panache et quatorze vues à partir de l’annotation. Les scores sont supervisés uniquement à partir de la septième vue. L’alarme est confirmée par deux scores consécutifs au-dessus ou au niveau du seuil. Le premier délai possible est donc proche d’une minute et la dernière observation positive est proche de 13 minutes. L’annotation indique le panache visible, sans garantir que la fumée reste visible sur toutes les vues suivantes.

Les politiques « prudent », « equilibre » et « sensible » minimisent respectivement FP + 0,5 FN, FP + FN et FP + 2 FN sur la validation. En cas d’égalité, on privilégie le F1, puis la proximité de 0,5, puis le premier seuil rencontré. Le score d’extrait est le maximum du minimum de deux scores successifs. La précision est conventionnellement codée 0 dans le CSV si aucune alerte n’est émise. Les délais sont calculés uniquement sur les vrais positifs. Le rappel à 5 minutes compte les événements manqués au dénominateur.

Ce prototype mesure une alerte par extrait, sans estimation de la fréquence d’alarmes par heure de surveillance continue. La répétition de certains sites, l’équilibre artificiel des classes, le début d’événement aligné, le découpage des négatifs avant un feu et la taille du test limitent la généralisation. Aucun résultat spécifique aux flammes isolées ni à la vapeur réelle n’est revendiqué. Ne pas employer pour des décisions de sécurité.

## Comparaison exploratoire

Après examen du premier test, le script changements.py a servi à comparer le réseau avec une régression logistique. La commande `python changements.py` réutilise changements.npy, ou le reconstruit depuis cache/ en l’absence de ce fichier. La comparaison est enregistrée dans resultats/comparaison.json et resultats/comparaison.csv. En cas de changement de corpus, recréer le cache de caractéristiques locales. L’ordre des extraits doit correspondre à sources.json. La comparaison est exploratoire puisque le test du premier modèle avait déjà été consulté.

## Exécution automatique en local

Pour tout recalculer à partir des deux fichiers de caractéristiques fournis et ouvrir l’application, installer les dépendances puis lancer `python lancer.py`. Avec `python lancer.py --sources`, le programme retélécharge aussi les vidéos absentes du cache, réextrait les caractéristiques et recalcule les cartes et simulations. Le mode par défaut conserve les cartes et simulations de l’expérience initiale et écrit les nouvelles mesures dans reproduction/. L’application affiche toujours les mesures de resultats/ afin de ne pas mélanger les deux exécutions.
