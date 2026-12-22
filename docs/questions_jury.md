# Questions probables du jury

**1. Que détecte réellement votre application ?**
Un événement de fumée visible dans une séquence de caméra fixe. Elle classe temporellement un extrait ; elle ne localise pas un foyer et ne produit pas de boîte englobante. Les flammes isolées ne sont pas spécifiquement évaluées.

**2. Pourquoi EfficientNet-B0 et un LSTM ?**
EfficientNet extrait des activations visuelles sans entraîner de grand réseau sur ce petit corpus. Le LSTM associe les variations par rapport à une scène de référence à leur évolution sur quatre observations. Ce choix architectural n’implique pas une supériorité expérimentale : l’AUC obtenue ici est proche de 0,5.

**3. Quelles couches sont entraînées ?**
La projection, le LSTM et la sortie linéaire, avec les statistiques de normalisation. Le backbone ImageNet est gelé. L’intégration ne relance aucun entraînement.

**4. Pourquoi les trois vues initiales doivent-elles être propres ?**
Elles définissent une référence fixe moyenne dans l’espace des activations. Une référence contenant de la fumée peut réduire les variations associées au panache. L’utilisateur confirme cette hypothèse ; l’application ne peut pas la garantir automatiquement.

**5. Pourquoi attendre huit observations ?**
Trois vues constituent la référence, quatre autres la première fenêtre, puis une nouvelle vue permet un deuxième score. La première confirmation est à l’indice 7, soit environ sept minutes depuis le début au pas d’une minute.

**6. Comment annoncer un délai médian de 60 s alors ?**
Le délai du test est relatif à l’apparition annotée, alignée sur la septième observation de l’extrait positif. La médiane porte uniquement sur les vrais positifs. Ce n’est pas un délai d’une minute depuis le lancement d’une vidéo.

**7. Pourquoi deux scores consécutifs ?**
La persistance rejette un pic isolé. La décision est inclusive au seuil ; le score extrait est le maximum des minima entre deux scores successifs. Cela impose un retard supplémentaire et ne garantit pas l’absence de fausses alertes.

**8. Comment avez-vous choisi les seuils ?**
Sur la validation, avec des coûts FP/FN définis dans le code. Les politiques prudente, équilibrée et sensible restent enregistrées. Les seuils équilibrés sont 0,21 pour le LSTM et 0,46 pour la méthode locale. Le curseur de l’application explore le test après évaluation et ne fournit pas un nouveau seuil validé.

**9. Les résultats sont-ils satisfaisants ?**
Ils sont limités. Le LSTM a un rappel de 71,43 %, mais 14 faux positifs parmi 21 négatifs, une précision de 51,72 % et une AUC de 0,4921. L’intérêt du livrable est aussi la transparence du protocole et de ses limites, pas une promesse opérationnelle.

**10. La seconde méthode est-elle meilleure ?**
Son F1 équilibré est légèrement plus élevé et son rappel supérieur, mais elle produit 18 faux positifs sur 21 négatifs. La comparaison est exploratoire, réalisée après consultation du premier test. On ne peut pas conclure à une supériorité généralisable.

**11. Peut-on importer une vidéo avec la régression logistique ?**
Pas avec l’archive reçue : ses poids n’ont pas été sauvegardés. L’application compare ses scores test existants et signale l’absence des poids pour l’inférence. Elle ne la réentraîne pas discrètement.

**12. Avez-vous des résultats GPU finaux ?**
Le notebook fourni ne contient aucune sortie enregistrée ; les fichiers de cette exécution finale ne sont pas disponibles. Le rapport présente les résultats réellement présents. L’intégration locale a été validée sur CPU avec les poids conservés.

**13. Comment évitez-vous la fuite de données ?**
Les deux extraits d’une date restent dans la même division. La référence utilise uniquement les trois premières vues et le score courant une fenêtre passée bornée. Un test vérifie que modifier des activations futures ne change pas les sorties antérieures. La répétition possible des sites entre dates reste une limite.

**14. Que montre Grad-CAM ?**
Les zones dont les activations contribuent positivement au logit courant, à historique et référence fixes. Une zone chaude ne prouve ni une causalité physique ni une localisation exacte de fumée ; la carte n’explique pas la régression logistique.

**15. Vos tests de vapeur ou de nuages sont-ils réels ?**
Les contextes annotés des extraits sont réels. Les expériences de voile diffus, nuage mobile, jet de vapeur et halo lumineux de simulations.csv sont des perturbations synthétiques. Aucun résultat spécifique à la vapeur réelle n’est revendiqué.

**16. Une vidéo accélérée est-elle valide ?**
Pour rejouer les images et leurs scores précalculés, oui comme démonstration. Une nouvelle inférence sur une vidéo accélérée à un pas court est hors distribution temporelle et doit être annoncée ainsi. L’application affiche cet état.

**17. Pourquoi utiliser un backend séparé ?**
PyTorch, le décodage vidéo et les gradients s’exécutent en Python. React présente les observations, les courbes et les états. SQLite conserve les analyses localement. Le frontend et l’API peuvent aussi être servis ensemble par FastAPI pour le mode hors ligne.

**18. Le traitement est-il en temps réel ?**
L’acquisition caméra actualise les scores aux nouvelles observations, à la cadence prévue par le modèle. Ce n’est pas un détecteur à 30 images par seconde. Aucun débit ou temps de latence GPU de production n’est revendiqué.

**19. Comment prouvez-vous que les prédictions ne sont pas inventées ?**
Les tableaux proviennent des fichiers de scores fournis, avec recalcul des métriques testé. Les nouveaux imports traversent réellement FFmpeg, EfficientNet et le LSTM. L’audit compare les 41 fichiers scientifiques à l’archive et mesure l’écart des nouvelles inférences sur quatre séquences.

**20. Quelles seraient les prochaines expériences ?**
Constituer des négatifs de surveillance continue, séparer aussi géographiquement les sites, évaluer une cohorte indépendante, mesurer les fausses alertes par heure, étudier la calibration et les changements saisonniers. Toute nouvelle sélection de modèle ou de seuil nécessiterait une validation distincte.
