"""
Module d'extraction de caractéristiques pour la désagrégation énergétique (NILM)

Ce module fournit des fonctions pour :
- Prétraiter les signaux de consommation électrique
- Extraire des features statistiques et temporelles
- Construire des jeux de données supervisés pour l'apprentissage automatique

Auteur : Assistant NILM Expert
Date : Novembre 2025
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Optional
from scipy import signal
from scipy.stats import skew, kurtosis
import warnings
warnings.filterwarnings('ignore')


class SignalPreprocessor:
    """
    Classe pour le prétraitement des signaux de consommation électrique
    """
    
    def __init__(self, sampling_period: str = '6S'):
        """
        Initialise le préprocesseur
        
        Args:
            sampling_period: Période d'échantillonnage cible (ex: '6S' pour 6 secondes)
        """
        self.sampling_period = sampling_period
    
    def resample_signal(self, df: pd.DataFrame, method: str = 'mean') -> pd.DataFrame:
        """
        Rééchantillonne un signal à une fréquence donnée
        
        Args:
            df: DataFrame avec index temporel
            method: Méthode d'agrégation ('mean', 'median', 'sum')
            
        Returns:
            DataFrame rééchantillonné
        """
        if method == 'mean':
            return df.resample(self.sampling_period).mean()
        elif method == 'median':
            return df.resample(self.sampling_period).median()
        elif method == 'sum':
            return df.resample(self.sampling_period).sum()
        else:
            raise ValueError(f"Méthode {method} non reconnue")
    
    def clean_signal(self, df: pd.DataFrame, 
                     remove_negatives: bool = True,
                     interpolate_missing: bool = True,
                     max_gap: str = '1min') -> pd.DataFrame:
        """
        Nettoie un signal en gerant les valeurs aberrantes et manquantes
        
        Args:
            df: DataFrame a nettoyer
            remove_negatives: Remplacer les valeurs negatives par 0
            interpolate_missing: Interpoler les valeurs manquantes
            max_gap: Duree maximale pour l'interpolation
            
        Returns:
            DataFrame nettoye
        """
        df_clean = df.copy()
        
        # Supprimer les valeurs négatives
        if remove_negatives:
            df_clean[df_clean < 0] = 0
        
        # Interpoler les valeurs manquantes
        if interpolate_missing:
            df_clean = df_clean.interpolate(method='time', limit_area='inside')
            # Limiter l'interpolation aux petits gaps
            df_clean = df_clean.fillna(method='ffill', limit=pd.Timedelta(max_gap) // pd.Timedelta(self.sampling_period))
        
        return df_clean
    
    def align_signals(self, mains_df: pd.DataFrame, 
                      appliance_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Aligne temporellement deux signaux (consommation globale et appareil)
        
        Args:
            mains_df: DataFrame du signal global
            appliance_df: DataFrame du signal de l'appareil
            
        Returns:
            Tuple de DataFrames alignés (mains, appliance)
        """
        # Trouver l'intersection temporelle
        common_index = mains_df.index.intersection(appliance_df.index)
        
        if len(common_index) == 0:
            raise ValueError("Aucune période commune entre les deux signaux")
        
        return mains_df.loc[common_index], appliance_df.loc[common_index]


class FeatureExtractor:
    """
    Classe pour l'extraction de caractéristiques à partir des signaux de consommation
    """
    
    def __init__(self, window_size: int = 10, overlap: float = 0.5):
        """
        Initialise l'extracteur de features
        
        Args:
            window_size: Taille de la fenêtre glissante (en nombre d'échantillons)
            overlap: Taux de chevauchement entre fenêtres (0 à 1)
        """
        self.window_size = window_size
        self.overlap = overlap
        self.step = int(window_size * (1 - overlap))
    
    def extract_statistical_features(self, window: np.ndarray) -> Dict[str, float]:
        """
        Extrait des features statistiques d'une fenêtre temporelle
        
        Args:
            window: Tableau numpy contenant les valeurs de la fenêtre
            
        Returns:
            Dictionnaire des features statistiques
        """
        features = {}
        
        # Features de base
        features['mean'] = np.mean(window)
        features['std'] = np.std(window)
        features['min'] = np.min(window)
        features['max'] = np.max(window)
        features['median'] = np.median(window)
        features['range'] = features['max'] - features['min']
        
        # Quartiles
        features['q25'] = np.percentile(window, 25)
        features['q75'] = np.percentile(window, 75)
        features['iqr'] = features['q75'] - features['q25']
        
        # Moments d'ordre supérieur
        features['skewness'] = skew(window)
        features['kurtosis'] = kurtosis(window)
        
        # Énergie
        features['energy'] = np.sum(window)
        features['rms'] = np.sqrt(np.mean(window**2))
        
        return features
    
    def extract_temporal_features(self, window: np.ndarray, 
                                   sampling_period_seconds: float = 6.0) -> Dict[str, float]:
        """
        Extrait des features temporelles (transitions, durées, etc.)
        
        Args:
            window: Tableau numpy contenant les valeurs de la fenêtre
            sampling_period_seconds: Période d'échantillonnage en secondes
            
        Returns:
            Dictionnaire des features temporelles
        """
        features = {}
        
        # Détection des transitions
        diff = np.diff(window)
        features['num_transitions'] = np.sum(np.abs(diff) > np.std(window) * 0.5)
        features['max_transition'] = np.max(np.abs(diff)) if len(diff) > 0 else 0
        features['mean_transition'] = np.mean(np.abs(diff)) if len(diff) > 0 else 0
        
        # Taux de changement
        features['rate_of_change'] = (window[-1] - window[0]) / len(window) if len(window) > 0 else 0
        
        # Durée au-dessus d'un seuil (ex: 50W)
        threshold = np.mean(window) * 0.5
        features['time_above_threshold'] = np.sum(window > threshold) * sampling_period_seconds
        
        # Coefficient de variation
        mean_val = np.mean(window)
        std_val = np.std(window)
        features['coef_variation'] = std_val / mean_val if mean_val > 0 else 0
        
        return features
    
    def extract_frequency_features(self, window: np.ndarray, 
                                    sampling_freq: float = 1/6) -> Dict[str, float]:
        """
        Extrait des features fréquentielles via FFT
        
        Args:
            window: Tableau numpy contenant les valeurs de la fenêtre
            sampling_freq: Fréquence d'échantillonnage en Hz
            
        Returns:
            Dictionnaire des features fréquentielles
        """
        features = {}
        
        # Transformée de Fourier
        fft_vals = np.fft.fft(window)
        fft_freq = np.fft.fftfreq(len(window), 1/sampling_freq)
        
        # Ne garder que les fréquences positives
        pos_mask = fft_freq > 0
        fft_vals = np.abs(fft_vals[pos_mask])
        fft_freq = fft_freq[pos_mask]
        
        if len(fft_vals) > 0:
            features['dominant_freq'] = fft_freq[np.argmax(fft_vals)]
            features['spectral_energy'] = np.sum(fft_vals**2)
            features['spectral_entropy'] = -np.sum((fft_vals**2) * np.log(fft_vals**2 + 1e-10))
        else:
            features['dominant_freq'] = 0
            features['spectral_energy'] = 0
            features['spectral_entropy'] = 0
        
        return features
    
    def extract_all_features(self, window: np.ndarray, 
                            sampling_period_seconds: float = 6.0) -> Dict[str, float]:
        """
        Extrait toutes les features d'une fenêtre
        
        Args:
            window: Tableau numpy contenant les valeurs de la fenêtre
            sampling_period_seconds: Période d'échantillonnage en secondes
            
        Returns:
            Dictionnaire contenant toutes les features
        """
        features = {}
        
        # Features statistiques
        stat_features = self.extract_statistical_features(window)
        features.update({f'stat_{k}': v for k, v in stat_features.items()})
        
        # Features temporelles
        temp_features = self.extract_temporal_features(window, sampling_period_seconds)
        features.update({f'temp_{k}': v for k, v in temp_features.items()})
        
        # Features fréquentielles
        freq_features = self.extract_frequency_features(window, 1/sampling_period_seconds)
        features.update({f'freq_{k}': v for k, v in freq_features.items()})
        
        return features
    
    def create_sliding_windows(self, signal: np.ndarray) -> List[np.ndarray]:
        """
        Crée des fenêtres glissantes sur le signal
        
        Args:
            signal: Signal d'entrée (array 1D)
            
        Returns:
            Liste de fenêtres
        """
        windows = []
        for start in range(0, len(signal) - self.window_size + 1, self.step):
            window = signal[start:start + self.window_size]
            windows.append(window)
        return windows


class SupervisedDatasetBuilder:
    """
    Classe pour construire des jeux de données supervisés pour la désagrégation
    """
    
    def __init__(self, feature_extractor: FeatureExtractor, 
                 preprocessor: SignalPreprocessor):
        """
        Initialise le constructeur de dataset
        
        Args:
            feature_extractor: Instance de FeatureExtractor
            preprocessor: Instance de SignalPreprocessor
        """
        self.feature_extractor = feature_extractor
        self.preprocessor = preprocessor
    
    def create_binary_labels(self, appliance_signal: np.ndarray, 
                            threshold: float = 10.0,
                            method: str = 'threshold') -> np.ndarray:
        """
        Crée des labels binaires (ON/OFF) pour un appareil
        
        Args:
            appliance_signal: Signal de consommation de l'appareil
            threshold: Seuil de détection en Watts
            method: Méthode de labellisation ('threshold', 'adaptive', 'median')
            
        Returns:
            Array de labels binaires (0: OFF, 1: ON)
        """
        if method == 'threshold':
            labels = (appliance_signal > threshold).astype(int)
        elif method == 'adaptive':
            # Seuil adaptatif basé sur la médiane
            adaptive_threshold = np.median(appliance_signal[appliance_signal > 5])
            labels = (appliance_signal > adaptive_threshold * 0.15).astype(int)
        elif method == 'median':
            median_val = np.median(appliance_signal)
            labels = (appliance_signal > median_val).astype(int)
        else:
            raise ValueError(f"Méthode {method} non reconnue")
        
        return labels
    
    def aggregate_window_labels(self, labels: np.ndarray, 
                                windows_indices: List[Tuple[int, int]],
                                method: str = 'majority') -> np.ndarray:
        """
        Agrège les labels sur chaque fenêtre
        
        Args:
            labels: Array de labels temporels
            windows_indices: Liste des indices (start, end) de chaque fenêtre
            method: Méthode d'agrégation ('majority', 'any', 'all', 'mean')
            
        Returns:
            Array de labels pour chaque fenêtre
        """
        window_labels = []
        
        for start, end in windows_indices:
            window_label_slice = labels[start:end]
            
            if method == 'majority':
                # Classe majoritaire
                label = 1 if np.mean(window_label_slice) >= 0.5 else 0
            elif method == 'any':
                # ON si au moins un échantillon est ON
                label = 1 if np.any(window_label_slice) else 0
            elif method == 'all':
                # ON seulement si tous les échantillons sont ON
                label = 1 if np.all(window_label_slice) else 0
            elif method == 'mean':
                # Valeur moyenne (peut être utilisée pour régression)
                label = np.mean(window_label_slice)
            else:
                raise ValueError(f"Méthode {method} non reconnue")
            
            window_labels.append(label)
        
        return np.array(window_labels)
    
    def build_supervised_dataset(self, 
                                 mains_signal: pd.Series,
                                 appliance_signal: pd.Series,
                                 appliance_name: str,
                                 threshold: float = 10.0,
                                 label_method: str = 'threshold',
                                 label_aggregation: str = 'majority') -> pd.DataFrame:
        """
        Construit un jeu de données supervisé complet
        
        Args:
            mains_signal: Signal de consommation globale
            appliance_signal: Signal de consommation de l'appareil cible
            appliance_name: Nom de l'appareil
            threshold: Seuil de détection pour les labels
            label_method: Méthode de création des labels
            label_aggregation: Méthode d'agrégation des labels par fenêtre
            
        Returns:
            DataFrame avec features et labels
        """
        # Aligner les signaux
        mains_aligned, appliance_aligned = self.preprocessor.align_signals(
            mains_signal.to_frame(), 
            appliance_signal.to_frame()
        )
        
        # Convertir en arrays numpy
        mains_array = mains_aligned.values.flatten()
        appliance_array = appliance_aligned.values.flatten()
        
        # Créer les labels binaires
        labels = self.create_binary_labels(appliance_array, threshold, label_method)
        
        # Créer les fenêtres glissantes
        windows = self.feature_extractor.create_sliding_windows(mains_array)
        
        # Calculer les indices des fenêtres pour les labels
        window_size = self.feature_extractor.window_size
        step = self.feature_extractor.step
        windows_indices = [
            (start, start + window_size) 
            for start in range(0, len(mains_array) - window_size + 1, step)
        ]
        
        # Agrèger les labels par fenêtre
        window_labels = self.aggregate_window_labels(labels, windows_indices, label_aggregation)
        
        # Extraire les features pour chaque fenêtre
        features_list = []
        for window in windows:
            features = self.feature_extractor.extract_all_features(window)
            features_list.append(features)
        
        # Créer le DataFrame final
        df_features = pd.DataFrame(features_list)
        df_features[f'label_{appliance_name}'] = window_labels
        
        # Ajouter des métadonnées
        df_features['appliance'] = appliance_name
        
        return df_features
    
    def split_dataset(self, df: pd.DataFrame, 
                     train_ratio: float = 0.7,
                     val_ratio: float = 0.15,
                     test_ratio: float = 0.15,
                     shuffle: bool = True,
                     random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Divise le dataset en ensembles d'entraînement, validation et test
        
        Args:
            df: DataFrame complet
            train_ratio: Proportion pour l'entraînement
            val_ratio: Proportion pour la validation
            test_ratio: Proportion pour le test
            shuffle: Mélanger les données avant de diviser
            random_state: Seed pour la reproductibilité
            
        Returns:
            Tuple (train_df, val_df, test_df)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Les ratios doivent sommer à 1"
        
        if shuffle:
            df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        train_df = df.iloc[:train_end]
        val_df = df.iloc[train_end:val_end]
        test_df = df.iloc[val_end:]
        
        return train_df, val_df, test_df


def print_dataset_summary(df: pd.DataFrame, appliance_name: str):
    """
    Affiche un résumé du dataset créé
    
    Args:
        df: DataFrame du dataset
        appliance_name: Nom de l'appareil
    """
    print(f"\n{'='*60}")
    print(f"RÉSUMÉ DU DATASET POUR : {appliance_name}")
    print(f"{'='*60}")
    
    print(f"\nNombre total d'échantillons : {len(df)}")
    
    label_col = f'label_{appliance_name}'
    if label_col in df.columns:
        label_counts = df[label_col].value_counts()
        print(f"\nDistribution des classes :")
        print(f"  - OFF (0) : {label_counts.get(0, 0)} ({label_counts.get(0, 0)/len(df)*100:.1f}%)")
        print(f"  - ON  (1) : {label_counts.get(1, 0)} ({label_counts.get(1, 0)/len(df)*100:.1f}%)")
        
        # Ratio de déséquilibre
        if label_counts.get(0, 0) > 0 and label_counts.get(1, 0) > 0:
            counts_array = label_counts.values
            imbalance_ratio = counts_array.max() / counts_array.min()
            print(f"  - Ratio de déséquilibre : {imbalance_ratio:.2f}:1")
    
    feature_cols = [col for col in df.columns if col.startswith(('stat_', 'temp_', 'freq_'))]
    print(f"\nNombre de features : {len(feature_cols)}")
    print(f"  - Statistiques : {len([c for c in feature_cols if c.startswith('stat_')])}")
    print(f"  - Temporelles  : {len([c for c in feature_cols if c.startswith('temp_')])}")
    print(f"  - Fréquentielles: {len([c for c in feature_cols if c.startswith('freq_')])}")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    print("Module d'extraction de features pour NILM")
    print("Importez ce module pour utiliser les classes :")
    print("  - SignalPreprocessor")
    print("  - FeatureExtractor")
    print("  - SupervisedDatasetBuilder")
