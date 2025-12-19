"""
Script de visualisation pour l'analyse des donnees de desagregation energetique

Ce script permet de visualiser :
- Les signaux bruts de consommation (globale et par appareil)
- Les distributions de features extraites
- Les correlations entre features
- La distribution des classes (ON/OFF)
- Les matrices de confusion apres prediction

Utilisation :
    python visualize_data.py --dataset data/dataset_fridge.csv
    python visualize_data.py --raw --building 1 --appliance fridge

Auteur : Assistant NILM Expert
Date : Novembre 2025
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration de Matplotlib pour de beaux graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class NILMVisualizer:
    """
    Classe pour la visualisation des donnees NILM
    """
    
    def __init__(self, output_dir: str = 'figures'):
        """
        Initialise le visualiseur
        
        Args:
            output_dir: Dossier pour sauvegarder les figures
        """
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def plot_raw_signals(self, mains_signal: pd.Series, 
                        appliance_signal: pd.Series,
                        appliance_name: str,
                        save: bool = True):
        """
        Visualise les signaux bruts de consommation
        
        Args:
            mains_signal: Signal de consommation globale
            appliance_signal: Signal de l'appareil
            appliance_name: Nom de l'appareil
            save: Sauvegarder la figure
        """
        fig, axes = plt.subplots(3, 1, figsize=(15, 10))
        
        # Signal global
        axes[0].plot(mains_signal.index, mains_signal.values, 
                    linewidth=0.5, color='steelblue', alpha=0.8)
        axes[0].set_title('Consommation Electrique Globale (Mains)', 
                         fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Puissance (W)', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        
        # Signal de l'appareil
        axes[1].plot(appliance_signal.index, appliance_signal.values,
                    linewidth=0.5, color='coral', alpha=0.8)
        axes[1].set_title(f'Consommation de l\'Appareil : {appliance_name}',
                         fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Puissance (W)', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        
        # Superposition
        ax2 = axes[2]
        ax2.plot(mains_signal.index, mains_signal.values,
                linewidth=0.5, color='steelblue', alpha=0.6, label='Mains')
        ax2.plot(appliance_signal.index, appliance_signal.values,
                linewidth=0.8, color='coral', alpha=0.8, label=appliance_name)
        ax2.set_title('Superposition des Signaux', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Temps', fontsize=12)
        ax2.set_ylabel('Puissance (W)', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'raw_signals_{appliance_name}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Figure sauvegardee : {filename}")
        
        plt.show()
    
    def plot_feature_distributions(self, df: pd.DataFrame, 
                                   appliance_name: str,
                                   save: bool = True):
        """
        Visualise les distributions des features extraites
        
        Args:
            df: DataFrame avec les features
            appliance_name: Nom de l'appareil
            save: Sauvegarder la figure
        """
        # Selectionner les colonnes de features
        feature_cols = [col for col in df.columns if col.startswith(('stat_', 'temp_', 'freq_'))]
        
        # Selectionner quelques features interessantes
        key_features = [
            'stat_mean', 'stat_std', 'stat_max', 'stat_energy',
            'temp_num_transitions', 'temp_max_transition',
            'freq_dominant_freq', 'freq_spectral_energy'
        ]
        
        available_features = [f for f in key_features if f in feature_cols]
        
        if len(available_features) == 0:
            print("Aucune feature disponible pour la visualisation")
            return
        
        # Creer la grille de subplots
        n_features = len(available_features)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
        
        label_col = f'label_{appliance_name}'
        has_labels = label_col in df.columns
        
        for idx, feature in enumerate(available_features):
            ax = axes[idx]
            
            if has_labels:
                # Separer par classe
                df_off = df[df[label_col] == 0][feature]
                df_on = df[df[label_col] == 1][feature]
                
                ax.hist(df_off, bins=50, alpha=0.6, label='OFF', color='steelblue')
                ax.hist(df_on, bins=50, alpha=0.6, label='ON', color='coral')
                ax.legend()
            else:
                ax.hist(df[feature], bins=50, alpha=0.7, color='steelblue')
            
            ax.set_title(feature.replace('_', ' ').title(), fontsize=11)
            ax.set_xlabel('Valeur', fontsize=10)
            ax.set_ylabel('Frequence', fontsize=10)
            ax.grid(True, alpha=0.3)
        
        # Cacher les axes inutilises
        for idx in range(len(available_features), len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(f'Distributions des Features pour {appliance_name}',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'feature_distributions_{appliance_name}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Figure sauvegardee : {filename}")
        
        plt.show()
    
    def plot_correlation_matrix(self, df: pd.DataFrame,
                               appliance_name: str,
                               save: bool = True):
        """
        Visualise la matrice de correlation entre features
        
        Args:
            df: DataFrame avec les features
            appliance_name: Nom de l'appareil
            save: Sauvegarder la figure
        """
        # Selectionner les colonnes numeriques
        feature_cols = [col for col in df.columns if col.startswith(('stat_', 'temp_', 'freq_'))]
        
        # Limiter a un sous-ensemble si trop de features
        if len(feature_cols) > 20:
            # Prendre les features les plus importantes
            feature_cols = feature_cols[:20]
        
        # Calculer la matrice de correlation
        corr_matrix = df[feature_cols].corr()
        
        # Creer la figure
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Heatmap
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   ax=ax)
        
        ax.set_title(f'Matrice de Correlation des Features - {appliance_name}',
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'correlation_matrix_{appliance_name}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Figure sauvegardee : {filename}")
        
        plt.show()
    
    def plot_class_distribution(self, df: pd.DataFrame,
                               appliance_name: str,
                               save: bool = True):
        """
        Visualise la distribution des classes (ON/OFF)
        
        Args:
            df: DataFrame avec les labels
            appliance_name: Nom de l'appareil
            save: Sauvegarder la figure
        """
        label_col = f'label_{appliance_name}'
        
        if label_col not in df.columns:
            print(f"Colonne de labels '{label_col}' introuvable")
            return
        
        # Compter les classes
        class_counts = df[label_col].value_counts().sort_index()
        
        # Creer la figure
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Diagramme en barres
        ax1 = axes[0]
        colors = ['steelblue', 'coral']
        bars = ax1.bar(['OFF (0)', 'ON (1)'], class_counts.values, color=colors, alpha=0.7)
        ax1.set_title('Distribution des Classes', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Nombre d\'Echantillons', fontsize=12)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Ajouter les valeurs sur les barres
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}\n({height/len(df)*100:.1f}%)',
                    ha='center', va='bottom', fontsize=11)
        
        # Diagramme circulaire
        ax2 = axes[1]
        ax2.pie(class_counts.values, labels=['OFF', 'ON'], colors=colors,
               autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
        ax2.set_title('Proportion des Classes', fontsize=14, fontweight='bold')
        
        plt.suptitle(f'Analyse des Classes pour {appliance_name}',
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'class_distribution_{appliance_name}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Figure sauvegardee : {filename}")
        
        plt.show()
    
    def plot_feature_importance(self, feature_names: list, 
                               importances: np.ndarray,
                               appliance_name: str,
                               top_n: int = 20,
                               save: bool = True):
        """
        Visualise l'importance des features (apres entrainement d'un modele)
        
        Args:
            feature_names: Liste des noms de features
            importances: Valeurs d'importance
            appliance_name: Nom de l'appareil
            top_n: Nombre de features a afficher
            save: Sauvegarder la figure
        """
        # Trier par importance
        indices = np.argsort(importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        # Creer la figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        y_pos = np.arange(len(top_features))
        ax.barh(y_pos, top_importances, color='steelblue', alpha=0.7)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f.replace('_', ' ').title() for f in top_features])
        ax.invert_yaxis()
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Features les Plus Importantes - {appliance_name}',
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if save:
            filename = os.path.join(self.output_dir, f'feature_importance_{appliance_name}.png')
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Figure sauvegardee : {filename}")
        
        plt.show()
    
    def create_comprehensive_report(self, df: pd.DataFrame, 
                                   appliance_name: str,
                                   mains_signal: pd.Series = None,
                                   appliance_signal: pd.Series = None):
        """
        Cree un rapport visuel complet
        
        Args:
            df: DataFrame avec les features et labels
            appliance_name: Nom de l'appareil
            mains_signal: Signal global (optionnel)
            appliance_signal: Signal de l'appareil (optionnel)
        """
        print(f"\n{'='*70}")
        print(f"GENERATION DU RAPPORT VISUEL POUR : {appliance_name}")
        print(f"{'='*70}\n")
        
        # 1. Signaux bruts (si disponibles)
        if mains_signal is not None and appliance_signal is not None:
            print("1. Visualisation des signaux bruts...")
            self.plot_raw_signals(mains_signal, appliance_signal, appliance_name)
        
        # 2. Distribution des classes
        print("2. Distribution des classes...")
        self.plot_class_distribution(df, appliance_name)
        
        # 3. Distributions des features
        print("3. Distributions des features...")
        self.plot_feature_distributions(df, appliance_name)
        
        # 4. Matrice de correlation
        print("4. Matrice de correlation...")
        self.plot_correlation_matrix(df, appliance_name)
        
        print(f"\n{'='*70}")
        print("RAPPORT VISUEL GENERE AVEC SUCCES !")
        print(f"Figures sauvegardees dans : {self.output_dir}")
        print(f"{'='*70}\n")


def main():
    """
    Fonction principale
    """
    parser = argparse.ArgumentParser(
        description='Visualiser les donnees de desagregation energetique'
    )
    
    parser.add_argument('--dataset', type=str, default=None,
                       help='Chemin vers le fichier CSV du dataset')
    parser.add_argument('--output', type=str, default='figures',
                       help='Dossier de sortie pour les figures')
    parser.add_argument('--raw', action='store_true',
                       help='Visualiser les signaux bruts depuis UK-DALE')
    parser.add_argument('--building', type=int, default=1,
                       help='Numero du batiment (pour --raw)')
    parser.add_argument('--appliance', type=str, default='fridge',
                       help='Type d\'appareil (pour --raw)')
    
    args = parser.parse_args()
    
    # Creer le visualiseur
    visualizer = NILMVisualizer(output_dir=args.output)
    
    if args.raw:
        # Mode visualisation des signaux bruts
        print("Mode visualisation des signaux bruts")
        print("Cette fonctionnalite necessite NILMTK et ukdale.h5")
        
        try:
            from nilmtk import DataSet
            
            dataset = DataSet('ukdale.h5')
            elec = dataset.buildings[args.building].elec
            
            # Charger mains
            mains = elec.mains()
            df_mains = next(mains.load(sample_period='6S'))
            mains_signal = df_mains.iloc[:, 0]
            
            # Charger appareil
            appliance = elec[args.appliance]
            df_appliance = next(appliance.load(sample_period='6S'))
            appliance_signal = df_appliance.iloc[:, 0]
            
            # Visualiser
            visualizer.plot_raw_signals(mains_signal, appliance_signal, args.appliance)
            
        except Exception as e:
            print(f"ERREUR : {e}")
            return
    
    elif args.dataset:
        # Mode visualisation d'un dataset existant
        if not os.path.exists(args.dataset):
            print(f"ERREUR : Le fichier {args.dataset} n'existe pas")
            return
        
        print(f"Chargement du dataset : {args.dataset}")
        
        # Determiner le format
        if args.dataset.endswith('.csv'):
            df = pd.read_csv(args.dataset)
        elif args.dataset.endswith('.pkl'):
            df = pd.read_pickle(args.dataset)
        else:
            print("Format non reconnu (utilisez .csv ou .pkl)")
            return
        
        print(f"Dataset charge : {len(df)} echantillons, {len(df.columns)} colonnes")
        
        # Extraire le nom de l'appareil
        if 'appliance' in df.columns:
            appliance_name = df['appliance'].iloc[0]
        else:
            appliance_name = 'unknown'
        
        # Creer le rapport complet
        visualizer.create_comprehensive_report(df, appliance_name)
    
    else:
        print("Veuillez specifier --dataset ou --raw")
        print("Exemples :")
        print("  python visualize_data.py --dataset data/dataset_fridge.csv")
        print("  python visualize_data.py --raw --building 1 --appliance fridge")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) == 1:
        print("\n" + "="*70)
        print("MODE DEMONSTRATION : Visualisation d'un dataset existant")
        print("="*70)
        
        # Chercher un fichier de dataset
        data_dir = 'data'
        if os.path.exists(data_dir):
            dataset_files = [f for f in os.listdir(data_dir) if f.endswith(('.csv', '.pkl'))]
            
            if dataset_files:
                dataset_path = os.path.join(data_dir, dataset_files[0])
                print(f"\nUtilisation du dataset : {dataset_path}")
                
                # Charger et visualiser
                if dataset_path.endswith('.csv'):
                    df = pd.read_csv(dataset_path)
                else:
                    df = pd.read_pickle(dataset_path)
                
                appliance_name = df['appliance'].iloc[0] if 'appliance' in df.columns else 'unknown'
                
                visualizer = NILMVisualizer(output_dir='figures')
                visualizer.create_comprehensive_report(df, appliance_name)
                
                print("\nDEMONSTRATION TERMINEE !")
            else:
                print(f"\nAucun dataset trouve dans {data_dir}/")
                print("Veuillez d'abord construire un dataset avec :")
                print("  python build_nilm_dataset.py")
        else:
            print("\nDossier 'data' introuvable")
            print("Veuillez d'abord construire un dataset avec :")
            print("  python build_nilm_dataset.py")
    else:
        main()
