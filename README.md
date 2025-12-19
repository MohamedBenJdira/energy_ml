# 🔌 Projet NILM : Désagrégation Non Intrusive de la Consommation Énergétique

## 📚 Description du Projet

Ce projet implémente un **pipeline complet de désagrégation énergétique (NILM)** avec une approche d'**apprentissage fédéré de type Fed-GBM** pour préserver la confidentialité des données.

### Objectifs

1. **Identifier les appareils électroménagers** actifs à partir du signal de consommation globale
2. **Extraire des caractéristiques pertinentes** du signal électrique
3. **Construire des modèles de classification** supervisée (Random Forest, Gradient Boosting)
4. **Simuler l'apprentissage fédéré** sur plusieurs maisons
5. **Comparer** les approches locale, centralisée et fédérée

---

## 📁 Structure du Projet

```
energy_ml/
│
├── ukdale.h5                          # Dataset UK-DALE (6 Go)
│
├── feature_extraction.py              # Module d'extraction de features
│   ├── SignalPreprocessor             # Prétraitement des signaux
│   ├── FeatureExtractor               # Extraction de features
│   └── SupervisedDatasetBuilder       # Construction du dataset supervisé
│
├── build_nilm_dataset.py              # Script principal de construction de dataset
├── visualize_data.py                  # Script de visualisation
├── NILM_Pipeline_Complete.ipynb       # Notebook Jupyter complet
│
├── data/                              # Datasets générés (CSV/Pickle)
└── figures/                           # Visualisations générées
```

---

## 🚀 Installation et Configuration

### Prérequis

- Python 3.8+
- Conda ou venv

### Installation des dépendances

```bash
# Créer un environnement virtuel
conda create -n nilm_env python=3.12
conda activate nilm_env

# Installer NILMTK
pip install nilmtk

# Installer les autres dépendances
pip install pandas numpy matplotlib seaborn scikit-learn xgboost scipy
```

### Vérification

```bash
python -c "from nilmtk import DataSet; print('NILMTK OK')"
```

---

## 🔧 Utilisation

### 1. Construction d'un Dataset Supervisé

#### Mode interactif (recommandé pour débuter)

```bash
python build_nilm_dataset.py
```

Ce mode :
- Charge automatiquement `ukdale.h5`
- Liste les appareils disponibles dans la maison 1
- Construit un dataset pour le premier appareil disponible (ex: frigo)
- Sauvegarde dans `data/`

#### Mode ligne de commande (personnalisé)

```bash
# Lister les appareils disponibles
python build_nilm_dataset.py --list-appliances --building 1

# Construire un dataset pour un appareil spécifique
python build_nilm_dataset.py \
    --building 1 \
    --appliance fridge \
    --start 2013-04-01 \
    --end 2013-04-30 \
    --threshold 10.0 \
    --window 10 \
    --overlap 0.5 \
    --output data/

# Autres exemples
python build_nilm_dataset.py --appliance "washing machine" --building 1
python build_nilm_dataset.py --appliance kettle --threshold 50.0 --window 20
```

#### Paramètres disponibles

| Paramètre | Description | Défaut |
|-----------|-------------|--------|
| `--dataset` | Chemin vers ukdale.h5 | `ukdale.h5` |
| `--building` | Numéro du bâtiment (1-5) | `1` |
| `--appliance` | Type d'appareil | **Requis** |
| `--start` | Date de début (YYYY-MM-DD) | Toute la période |
| `--end` | Date de fin (YYYY-MM-DD) | Toute la période |
| `--threshold` | Seuil ON/OFF en Watts | `10.0` |
| `--window` | Taille de la fenêtre glissante | `10` |
| `--overlap` | Taux de chevauchement (0-1) | `0.5` |
| `--output` | Dossier de sortie | `data` |

---

### 2. Visualisation des Données

#### Visualiser un dataset existant

```bash
python visualize_data.py --dataset data/dataset_fridge.csv
```

Cette commande génère automatiquement :
- Distribution des classes (ON/OFF)
- Distributions des features
- Matrice de corrélation
- Figures sauvegardées dans `figures/`

#### Visualiser les signaux bruts depuis UK-DALE

```bash
python visualize_data.py --raw --building 1 --appliance fridge
```

#### Mode interactif

```bash
python visualize_data.py
```

---

### 3. Utilisation du Notebook Jupyter

Le notebook `NILM_Pipeline_Complete.ipynb` contient un pipeline complet :

```bash
jupyter notebook NILM_Pipeline_Complete.ipynb
```

ou avec VS Code :
- Ouvrir le fichier `.ipynb`
- Sélectionner le kernel Python approprié
- Exécuter les cellules séquentiellement

#### Contenu du Notebook

1. **Chargement et exploration** du dataset UK-DALE
2. **Prétraitement** et alignement temporel
3. **Extraction de features** (statistiques, temporelles, fréquentielles)
4. **Construction du dataset supervisé**
5. **Entraînement de modèles** (Random Forest, XGBoost)
6. **Évaluation des performances**
7. **Simulation d'apprentissage fédéré** (Fed-GBM)
8. **Comparaison** des approches
9. **Analyse de confidentialité**

---

## 📊 Features Extraites

### Features Statistiques
- Puissance moyenne, écart-type, min, max, médiane
- Quartiles (Q25, Q75), intervalle interquartile (IQR)
- Skewness, kurtosis
- Énergie cumulée, RMS

### Features Temporelles
- Nombre de transitions marche/arrêt
- Transition maximale et moyenne
- Taux de changement
- Durée au-dessus d'un seuil
- Coefficient de variation

### Features Fréquentielles
- Fréquence dominante (FFT)
- Énergie spectrale
- Entropie spectrale

---

## 🎯 Exemples d'Utilisation

### Exemple 1 : Dataset pour le frigo (maison 1)

```bash
python build_nilm_dataset.py \
    --building 1 \
    --appliance fridge \
    --start 2013-04-01 \
    --end 2013-04-07 \
    --output data/week1/
```

### Exemple 2 : Dataset pour la machine à laver (seuil personnalisé)

```bash
python build_nilm_dataset.py \
    --building 1 \
    --appliance "washing machine" \
    --threshold 50.0 \
    --window 20 \
    --overlap 0.3
```

### Exemple 3 : Pipeline complet avec visualisation

```bash
# 1. Construire le dataset
python build_nilm_dataset.py --appliance fridge --building 1

# 2. Visualiser
python visualize_data.py --dataset data/dataset_fridge.csv

# 3. Consulter les figures générées
ls figures/
```

---

## 🔬 Méthodologie Scientifique

### Prétraitement
1. **Rééchantillonnage** à 6 secondes (période commune)
2. **Nettoyage** : suppression des valeurs négatives, interpolation des manquantes
3. **Alignement temporel** entre signal global et signaux individuels

### Extraction de Features
- **Fenêtres glissantes** sur le signal global (mains)
- **30+ features** par fenêtre (statistiques, temporelles, fréquentielles)
- Agrégation des labels par fenêtre (méthode majoritaire)

### Labellisation
- **Labels binaires** : ON (1) / OFF (0)
- Seuil adaptatif par appareil (défaut : 10W)
- Agrégation : majorité, any, all, ou moyenne

### Modèles de Classification
- **Random Forest** : robuste, interprétable
- **Gradient Boosting** (XGBoost, LightGBM) : haute performance
- **Hyperparamètres** : validation croisée

### Apprentissage Fédéré (Fed-GBM)
- Chaque **maison = 1 client fédéré**
- Entraînement **local** par maison
- **Agrégation** des modèles au niveau serveur
- Préservation de la **confidentialité**

---

## 📈 Évaluation des Performances

### Métriques par Appareil
- **Accuracy, Precision, Recall, F1-Score**
- **Matrice de confusion**
- **Importance des features**

### Erreur Énergétique
- **Erreur absolue moyenne** (MAE)
- **Erreur relative d'énergie** (%)

### Comparaison des Approches
| Approche | Description | Confidentialité |
|----------|-------------|----------------|
| **Locale** | Modèle par maison | ✅ Maximale |
| **Centralisée** | Toutes les données | ❌ Aucune |
| **Fédérée** | Agrégation de modèles | ✅ Préservée |

---

## ⚠️ Enjeux de Confidentialité

### Risques
- **Reconstruction de profils d'usage** à partir des consommations
- **Fuites d'information** dans les gradients partagés
- **Inférence d'activités** sensibles (présence, habitudes)

### Pistes de Mitigation
- **Differential Privacy** : ajout de bruit aux gradients
- **Agrégation sécurisée** : chiffrement homomorphe
- **Anonymisation** des données temporelles
- **Agrégation minimale** : réduire la fréquence de partage

---

## 🐛 Dépannage

### Erreur : "ukdale.h5 introuvable"
- Vérifiez que le fichier est dans le répertoire courant
- Utilisez `--dataset` avec le chemin absolu

### Erreur : "NILMTK n'est pas installé"
```bash
pip install nilmtk
```

### Erreur : "Appareil non trouvé"
- Listez les appareils disponibles :
```bash
python build_nilm_dataset.py --list-appliances --building 1
```

### Erreur : Mémoire insuffisante
- Réduisez la période :
```bash
--start 2013-04-01 --end 2013-04-07
```

---

## 📚 Ressources

### Dataset UK-DALE
- **Site officiel** : https://jack-kelly.com/data/
- **5 maisons**, plusieurs mois de données
- Fréquence : 1/6 Hz (6 secondes)

### NILMTK
- **Documentation** : https://github.com/nilmtk/nilmtk
- **Paper** : Batra et al. (2014)

### Apprentissage Fédéré
- **FederatedAI** : https://fate.fedai.org/
- **TFF** : TensorFlow Federated

---

## 👥 Contribution

Ce projet est développé dans un cadre académique. Pour toute question ou amélioration :

1. Forker le projet
2. Créer une branche (`git checkout -b feature/amelioration`)
3. Commiter (`git commit -m 'Ajout feature'`)
4. Pusher (`git push origin feature/amelioration`)
5. Ouvrir une Pull Request

---

## 📄 Licence

Projet académique - Usage éducatif et recherche uniquement.

---

## 🙏 Remerciements

- **UK-DALE** : Jack Kelly et al.
- **NILMTK** : Nipun Batra et al.
- Communauté Python et scikit-learn

---

**Date de dernière mise à jour** : December 2025  
**Version** : 1.0.0
