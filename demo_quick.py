"""
Script de dÃ©monstration rapide du pipeline NILM

Ce script execute un exemple complet en quelques minutes :
1. Charge UK-DALE
2. Construit un dataset pour un appareil
3. Entraine un modele Random Forest
4. Affiche les performances

Usage : python demo_quick.py
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

print("="*70)
print(" DEMONSTRATION RAPIDE DU PIPELINE NILM")
print("="*70)

# Etape 1 : Charger le dataset
print("\n[1/5] Chargement du dataset UK-DALE...")
try:
    from nilmtk import DataSet
    dataset = DataSet('ukdale.h5')
    print("      âœ“ Dataset charge avec succes")
except Exception as e:
    print(f"      âœ— Erreur : {e}")
    print("\n      Verifiez que :")
    print("      - ukdale.h5 est dans le repertoire courant")
    print("      - NILMTK est installe : pip install nilmtk")
    exit(1)

# Etape 2 : Construire le dataset supervise
print("\n[2/5] Construction du dataset supervise...")
try:
    from build_nilm_dataset import NILMDatasetBuilder
    
    builder = NILMDatasetBuilder('ukdale.h5')
    
    # Lister les appareils
    appliances = builder.get_available_appliances(1)
    target_appliance = 'fridge' if 'fridge' in appliances else appliances[0]
    
    print(f"      Appareil cible : {target_appliance}")
    
    # Construire le dataset (PERIODE COURTE : 3 jours pour demo RAPIDE)
    # IMPORTANT : filtrer AVANT le chargement pour eviter 21 millions d'echantillons
    df_dataset = builder.build_complete_dataset(
        building=1,
        appliance_type=target_appliance,
        start_date='2013-04-12',  # Debut
        end_date='2013-04-15',    # 3 jours seulement
        threshold=10.0,
        window_size=10,
        overlap=0.5
    )
    
    print(f"      Dataset construit : {len(df_dataset)} echantillons (3 jours)")
    
except Exception as e:
    print(f"      âœ— Erreur : {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Etape 3 : Preparer les donnees
print("\n[3/5] Preparation des donnees...")
try:
    feature_cols = [col for col in df_dataset.columns if col.startswith(('stat_', 'temp_', 'freq_'))]
    label_col = f'label_{target_appliance.replace(" ", "_")}'
    
    # Split train/test
    from sklearn.model_selection import train_test_split
    
    X = df_dataset[feature_cols].values
    y = df_dataset[label_col].values
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f"      Train : {X_train.shape[0]} echantillons")
    print(f"      Test  : {X_test.shape[0]} echantillons")
    print(f"      Features : {X_train.shape[1]}")
    
except Exception as e:
    print(f"      âœ— Erreur : {e}")
    exit(1)

# Etape 4 : Entrainer un modele
print("\n[4/5] Entrainement d'un modele Random Forest...")
try:
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("      âœ“ Modele entraine avec succes")
    
except Exception as e:
    print(f"      âœ— Erreur : {e}")
    exit(1)

# Etape 5 : Evaluation
print("\n[5/5] Evaluation des performances...")
try:
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n      Resultats sur l'ensemble de test :")
    print(f"      {'='*50}")
    print(f"      Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"      F1-Score : {f1:.4f}")
    print(f"\n      Rapport de classification :")
    print(classification_report(y_test, y_pred, target_names=['OFF', 'ON']))
    
    # Feature importance
    feature_importance = model.feature_importances_
    top_indices = np.argsort(feature_importance)[-5:][::-1]
    
    print(f"\n      Top 5 Features les Plus Importantes :")
    for i, idx in enumerate(top_indices, 1):
        print(f"      {i}. {feature_cols[idx]:30s} : {feature_importance[idx]:.4f}")
    
except Exception as e:
    print(f"      âœ— Erreur : {e}")
    exit(1)

# Conclusion
print("\n" + "="*70)
print(" DEMONSTRATION TERMINEE AVEC SUCCES !")
print("="*70)
print("\nProchaines etapes :")
print("  1. Utiliser le notebook : NILM_Pipeline_Complete.ipynb")
print("  2. Construire des datasets complets : python build_nilm_dataset.py")
print("  3. Visualiser les donnees : python visualize_data.py")
print("  4. Consulter le README.md pour plus d'informations")
print("\n" + "="*70 + "\n")

