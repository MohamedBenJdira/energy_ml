"""
Script principal pour construire un dataset supervise de desagregation energetique
a partir du dataset UK-DALE

Ce script :
1. Charge le dataset UK-DALE avec NILMTK
2. Extrait les signaux de consommation globale et d'un appareil cible
3. Preprocesse les signaux
4. Extrait des features pertinentes
5. Construit un dataset supervise avec labels ON/OFF
6. Sauvegarde le dataset pour l'apprentissage

Utilisation :
    python build_nilm_dataset.py --building 1 --appliance fridge --output data/

Auteur : Assistant NILM Expert
Date : Novembre 2025
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import NILMTK
try:
    from nilmtk import DataSet
    print("NILMTK importe avec succes")
except ImportError:
    print("ERREUR : NILMTK n'est pas installe")
    print("Installez-le avec : pip install nilmtk")
    exit(1)

# Import des modules locaux
from feature_extraction import (
    SignalPreprocessor, 
    FeatureExtractor, 
    SupervisedDatasetBuilder,
    print_dataset_summary
)


class NILMDatasetBuilder:
    """
    Classe principale pour construire un dataset NILM a partir de UK-DALE
    """
    
    def __init__(self, dataset_path: str, sampling_period: str = '6S'):
        """
        Initialise le constructeur de dataset
        
        Args:
            dataset_path: Chemin vers le fichier ukdale.h5
            sampling_period: Periode d'echantillonnage cible (ex: '6S' pour 6 secondes)
        """
        self.dataset_path = dataset_path
        self.sampling_period = sampling_period
        # Convertir '6S' en 6 (nombre de secondes pour NILMTK)
        self.sampling_period_seconds = int(sampling_period.replace('S', '').replace('s', ''))
        
        # Initialiser les composants
        self.preprocessor = SignalPreprocessor(sampling_period=sampling_period)
        self.feature_extractor = FeatureExtractor(window_size=10, overlap=0.5)
        self.dataset_builder = SupervisedDatasetBuilder(
            self.feature_extractor, 
            self.preprocessor
        )
        
        # Charger le dataset
        print(f"\nChargement du dataset UK-DALE depuis : {dataset_path}")
        self.dataset = DataSet(dataset_path)
        print(f"Dataset charge avec succes !")
        print(f"Batiments disponibles : {list(self.dataset.buildings.keys())}")
    
    def get_available_appliances(self, building: int) -> list:
        """
        Retourne la liste des appareils disponibles dans un batiment
        
        Args:
            building: Numero du batiment
            
        Returns:
            Liste des noms d'appareils
        """
        elec = self.dataset.buildings[building].elec
        appliances = []
        
        for meter in elec.meters:
            if meter.appliances:
                for appliance in meter.appliances:
                    appliances.append(appliance.type['type'])
        
        return list(set(appliances))  # Enlever les doublons
    
    def load_mains_signal(self, building: int, 
                          start_date: str = None, 
                          end_date: str = None) -> pd.Series:
        """
        Charge le signal de consommation globale (mains)
        
        Args:
            building: Numero du batiment
            start_date: Date de debut (format 'YYYY-MM-DD')
            end_date: Date de fin (format 'YYYY-MM-DD')
            
        Returns:
            Serie pandas avec le signal de consommation globale
        """
        print(f"\nChargement du signal global (mains) pour le batiment {building}...")
        
        elec = self.dataset.buildings[building].elec
        mains = elec.mains()
        
        # Charger les donnees
        df_mains = next(mains.load(sample_period=self.sampling_period_seconds))
        
        # Filtrer par periode si necessaire
        if start_date and end_date:
            # Convertir les dates en Timestamp avec timezone UTC
            start_ts = pd.Timestamp(start_date, tz='UTC')
            end_ts = pd.Timestamp(end_date, tz='UTC')
            # Filtrer avec loc
            df_mains = df_mains.loc[start_ts:end_ts]
        
        # Verifier que le DataFrame n'est pas vide
        if df_mains.empty or len(df_mains.columns) == 0:
            raise ValueError(f"Aucune donnee disponible pour la periode {start_date} - {end_date}")
        
        # Prendre la premiere colonne (power, active)
        series_mains = df_mains.iloc[:, 0]
        series_mains.name = 'mains_power'
        
        print(f"Signal charge : {len(series_mains)} echantillons")
        print(f"Periode : {series_mains.index[0]} a {series_mains.index[-1]}")
        print(f"Puissance moyenne : {series_mains.mean():.2f} W")
        print(f"Puissance max : {series_mains.max():.2f} W")
        
        return series_mains
    
    def load_appliance_signal(self, building: int, 
                             appliance_type: str,
                             start_date: str = None,
                             end_date: str = None) -> pd.Series:
        """
        Charge le signal de consommation d'un appareil specifique
        
        Args:
            building: Numero du batiment
            appliance_type: Type d'appareil (ex: 'fridge', 'washing machine')
            start_date: Date de debut
            end_date: Date de fin
            
        Returns:
            Serie pandas avec le signal de l'appareil
        """
        print(f"\nChargement du signal de l'appareil : {appliance_type}...")
        
        elec = self.dataset.buildings[building].elec
        
        # Trouver l'appareil
        appliance = elec[appliance_type]
        
        # Charger les donnees
        df_appliance = next(appliance.load(sample_period=self.sampling_period_seconds))
        
        # Filtrer par periode si necessaire
        if start_date and end_date:
            # Convertir les dates en Timestamp avec timezone UTC
            start_ts = pd.Timestamp(start_date, tz='UTC')
            end_ts = pd.Timestamp(end_date, tz='UTC')
            # Filtrer avec loc
            df_appliance = df_appliance.loc[start_ts:end_ts]
        
        # Verifier que le DataFrame n'est pas vide
        if df_appliance.empty or len(df_appliance.columns) == 0:
            raise ValueError(f"Aucune donnee disponible pour {appliance_type} sur la periode {start_date} - {end_date}")
        
        # Prendre la premiere colonne
        series_appliance = df_appliance.iloc[:, 0]
        series_appliance.name = f'{appliance_type}_power'
        
        print(f"Signal charge : {len(series_appliance)} echantillons")
        print(f"Puissance moyenne : {series_appliance.mean():.2f} W")
        print(f"Puissance max : {series_appliance.max():.2f} W")
        
        return series_appliance
    
    def build_complete_dataset(self, 
                              building: int,
                              appliance_type: str,
                              start_date: str = None,
                              end_date: str = None,
                              threshold: float = 10.0,
                              window_size: int = 10,
                              overlap: float = 0.5) -> pd.DataFrame:
        """
        Construit un dataset supervise complet
        
        Args:
            building: Numero du batiment
            appliance_type: Type d'appareil cible
            start_date: Date de debut
            end_date: Date de fin
            threshold: Seuil de detection ON/OFF (Watts)
            window_size: Taille de la fenetre glissante
            overlap: Taux de chevauchement des fenetres
            
        Returns:
            DataFrame avec features et labels
        """
        print(f"\n{'='*70}")
        print(f"CONSTRUCTION DU DATASET SUPERVISE")
        print(f"{'='*70}")
        print(f"Batiment : {building}")
        print(f"Appareil : {appliance_type}")
        print(f"Periode : {start_date or 'debut'} -> {end_date or 'fin'}")
        print(f"Seuil ON/OFF : {threshold} W")
        print(f"Fenetre : {window_size} echantillons, chevauchement {overlap*100}%")
        
        # Mettre a jour les parametres du feature extractor
        self.feature_extractor.window_size = window_size
        self.feature_extractor.overlap = overlap
        self.feature_extractor.step = int(window_size * (1 - overlap))
        
        # Charger les signaux
        mains_signal = self.load_mains_signal(building, start_date, end_date)
        appliance_signal = self.load_appliance_signal(building, appliance_type, start_date, end_date)
        
        # Nettoyer les signaux
        print("\nPretraitement des signaux...")
        mains_clean = self.preprocessor.clean_signal(mains_signal.to_frame())
        appliance_clean = self.preprocessor.clean_signal(appliance_signal.to_frame())
        
        # Construire le dataset
        print("\nExtraction des features et construction du dataset...")
        df_dataset = self.dataset_builder.build_supervised_dataset(
            mains_signal=mains_clean.iloc[:, 0],
            appliance_signal=appliance_clean.iloc[:, 0],
            appliance_name=appliance_type.replace(' ', '_'),
            threshold=threshold,
            label_method='threshold',
            label_aggregation='majority'
        )
        
        # Afficher le resume
        print_dataset_summary(df_dataset, appliance_type.replace(' ', '_'))
        
        return df_dataset
    
    def save_dataset(self, df: pd.DataFrame, output_path: str, filename: str = None):
        """
        Sauvegarde le dataset au format CSV et pickle
        
        Args:
            df: DataFrame a sauvegarder
            output_path: Dossier de destination
            filename: Nom du fichier (sans extension)
        """
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        if filename is None:
            appliance = df['appliance'].iloc[0]
            filename = f"dataset_{appliance}"
        
        # Sauvegarder en CSV
        csv_path = os.path.join(output_path, f"{filename}.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nDataset sauvegarde (CSV) : {csv_path}")
        
        # Sauvegarder en pickle (plus rapide pour recharger)
        pkl_path = os.path.join(output_path, f"{filename}.pkl")
        df.to_pickle(pkl_path)
        print(f"Dataset sauvegarde (Pickle) : {pkl_path}")
        
        return csv_path, pkl_path


def main():
    """
    Fonction principale avec interface en ligne de commande
    """
    parser = argparse.ArgumentParser(
        description='Construire un dataset supervise pour la desagregation energetique'
    )
    
    parser.add_argument('--dataset', type=str, default='ukdale.h5',
                       help='Chemin vers le fichier UK-DALE')
    parser.add_argument('--building', type=int, default=1,
                       help='Numero du batiment (1-5)')
    parser.add_argument('--appliance', type=str, required=True,
                       help='Type d\'appareil (ex: fridge, washing machine)')
    parser.add_argument('--start', type=str, default=None,
                       help='Date de debut (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None,
                       help='Date de fin (YYYY-MM-DD)')
    parser.add_argument('--threshold', type=float, default=10.0,
                       help='Seuil ON/OFF en Watts')
    parser.add_argument('--window', type=int, default=10,
                       help='Taille de la fenetre glissante')
    parser.add_argument('--overlap', type=float, default=0.5,
                       help='Taux de chevauchement (0-1)')
    parser.add_argument('--output', type=str, default='data',
                       help='Dossier de sortie')
    parser.add_argument('--list-appliances', action='store_true',
                       help='Lister les appareils disponibles et quitter')
    
    args = parser.parse_args()
    
    # Verifier que le fichier existe
    if not os.path.exists(args.dataset):
        print(f"ERREUR : Le fichier {args.dataset} n'existe pas")
        return
    
    # Creer le constructeur
    builder = NILMDatasetBuilder(args.dataset)
    
    # Lister les appareils si demande
    if args.list_appliances:
        print(f"\nAppareils disponibles dans le batiment {args.building}:")
        appliances = builder.get_available_appliances(args.building)
        for i, app in enumerate(sorted(appliances), 1):
            print(f"  {i}. {app}")
        return
    
    # Construire le dataset
    try:
        df_dataset = builder.build_complete_dataset(
            building=args.building,
            appliance_type=args.appliance,
            start_date=args.start,
            end_date=args.end,
            threshold=args.threshold,
            window_size=args.window,
            overlap=args.overlap
        )
        
        # Sauvegarder
        builder.save_dataset(df_dataset, args.output)
        
        print(f"\n{'='*70}")
        print("CONSTRUCTION TERMINEE AVEC SUCCES !")
        print(f"{'='*70}\n")
        
    except Exception as e:
        print(f"\nERREUR lors de la construction du dataset :")
        print(f"  {type(e).__name__}: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Si execute sans arguments, utiliser un exemple par defaut
    import sys
    
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("MODE DEMONSTRATION : Construction d'un dataset pour le frigo")
        print("="*70)
        
        # Verifier que ukdale.h5 existe
        if not os.path.exists('ukdale.h5'):
            print("\nERREUR : ukdale.h5 introuvable dans le repertoire courant")
            print("\nUtilisation en ligne de commande :")
            print("  python build_nilm_dataset.py --appliance fridge --building 1")
            print("  python build_nilm_dataset.py --list-appliances --building 1")
            print("\nPour plus d'options : python build_nilm_dataset.py --help")
            exit(1)
        
        # Construire avec parametres par defaut
        builder = NILMDatasetBuilder('ukdale.h5')
        
        # Lister les appareils disponibles
        print("\nAppareils disponibles dans le batiment 1:")
        appliances = builder.get_available_appliances(1)
        for i, app in enumerate(sorted(appliances), 1):
            print(f"  {i}. {app}")
        
        # Utiliser le premier appareil disponible (ou 'fridge' s'il existe)
        target_appliance = 'fridge' if 'fridge' in appliances else appliances[0]
        
        print(f"\nConstruction du dataset pour : {target_appliance}")
        
        # Construire le dataset (sur une periode limitee pour aller vite)
        df_dataset = builder.build_complete_dataset(
            building=1,
            appliance_type=target_appliance,
            start_date='2013-04-01',
            end_date='2013-04-07',  # 1 semaine pour l'exemple
            threshold=10.0,
            window_size=10,
            overlap=0.5
        )
        
        # Sauvegarder
        builder.save_dataset(df_dataset, 'data')
        
        print("\n" + "="*70)
        print("DEMONSTRATION TERMINEE !")
        print("="*70)
        print("\nProchaines etapes :")
        print("  1. Visualiser les donnees : python visualize_data.py")
        print("  2. Entrainer un modele : python train_model.py")
        print("\nPour personnaliser, utilisez les arguments en ligne de commande.")
        print("Tapez : python build_nilm_dataset.py --help")
        
    else:
        main()
