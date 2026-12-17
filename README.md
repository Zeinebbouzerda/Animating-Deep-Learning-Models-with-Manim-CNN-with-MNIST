# Deep Learning avec Manim et MNIST

Projet VS Code en deux parties :
1. Animation pédagogique d'un RNN et d'un LSTM avec Manim.
2. CNN entraîné uniquement sur MNIST, puis utilisé pour lire des nombres de plusieurs chiffres composés à partir d'images MNIST.

## 1. Préparer l'environnement (Windows)

Ouvrir le dossier du projet dans VS Code, puis ouvrir le terminal intégré.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloque l'activation, utiliser le terminal CMD de VS Code :
```cmd
.venv\Scripts\activate.bat
```

Manim nécessite également un environnement de rendu vidéo. Installer FFmpeg et LaTeX si nécessaire en suivant la documentation officielle de Manim Community. Pour tester Manim :
```powershell
manim --version
```

Dans VS Code, sélectionner l'interpréteur Python situé dans `.venv`.

## 2. Partie 1 : animations RNN et LSTM

Depuis la racine du projet :
```powershell
manim -pql src/animations.py RNNScene
manim -pql src/animations.py LSTMScene
```
Les vidéos sont créées dans `media/videos/`.

Pour une meilleure qualité, remplacer `-pql` par `-pqh`.

## 3. Partie 2 : entraîner et évaluer le CNN

Le script télécharge le jeu officiel MNIST. L'entraînement utilise uniquement le jeu d'entraînement officiel. Les images multi-chiffres sont créées par le programme à partir de ces chiffres MNIST, sans autre dataset.

Lancer :
```powershell
python src/cnn_mnist.py --epochs 3
```

Pour un premier test plus rapide :
```powershell
python src/cnn_mnist.py --epochs 1 --multi-test 100
```

Le premier lancement télécharge MNIST et peut prendre un peu de temps.

Résultats créés dans `outputs/` :
- `metrics.csv` : précision chiffre et nombre exact pour chaque expérience ;
- `sample_multidigit.png` : exemple utilisé pour l'animation ;
- `failures/` : au moins trois erreurs lorsque le test en trouve ;
- `baseline.pt` et `augmentation.pt` : modèles entraînés.

Les expériences sont :
- Baseline : CNN de base, sans augmentation, segmentation par composantes connexes ;
- Amélioration 1 : même CNN avec augmentation des images MNIST ;
- Amélioration 2 : même modèle augmenté avec segmentation améliorée (projection verticale pour tenter de séparer les composantes trop larges).

Les résultats réels dépendent de l'entraînement. Ne pas inventer ni modifier les valeurs du fichier `metrics.csv` dans le rapport.

## 4. Animation du pipeline CNN (30 à 60 secondes)

Après avoir exécuté le CNN :
```powershell
manim -pql src/animations.py CNNPipelineScene
```

Cette scène utilise `outputs/sample_multidigit.png`. Exécuter d'abord le script CNN pour créer cette image.

## 5. Ordre conseillé pour le rendu

1. `RNNScene.mp4`
2. `LSTMScene.mp4`
3. `CNNPipelineScene.mp4` (30 à 60 secondes)
4. Le code Python dans `src/`
5. Le tableau `outputs/metrics.csv`
6. Trois exemples d'échecs dans `outputs/failures/`, accompagnés de leur cause probable.

## Important pour le rapport

- Les images multi-chiffres générées sont des exemples synthétiques, pas un nouveau dataset externe.
- Le test de chiffres seuls est fait sur le jeu officiel MNIST test.
- Le test multi-chiffres est fait sur des compositions synthétiques réservées à l'évaluation, construites à partir d'images MNIST du jeu d'entraînement.
- Les causes d'échec indiquées par le programme sont des hypothèses à vérifier visuellement (chiffres collés, segmentation imparfaite, écriture ambiguë ou mauvaise classification).
- Les performances ne sont pas garanties. Rapporter les valeurs effectivement obtenues sur ton ordinateur.
