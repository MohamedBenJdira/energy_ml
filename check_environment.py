"""
Script d'installation et de verification de l'environnement NILM

Ce script verifie que toutes les dependances sont installees
et que l'environnement est correctement configure.

Usage : python check_environment.py
"""

import sys
import os

print("="*70)
print(" VERIFICATION DE L'ENVIRONNEMENT NILM")
print("="*70)

# Verification de la version Python
print(f"\n[1] Python Version")
print(f"    Version actuelle : {sys.version.split()[0]}")
if sys.version_info >= (3, 8):
    print("    ✓ Version compatible (>= 3.8)")
else:
    print("    ✗ Version trop ancienne (requiert >= 3.8)")
    sys.exit(1)

# Verification des packages
print(f"\n[2] Packages Python")
required_packages = {
    'numpy': '1.21.0',
    'pandas': '1.3.0',
    'matplotlib': '3.4.0',
    'sklearn': '1.0.0',
    'scipy': '1.7.0',
    'nilmtk': '0.4.0'
}

all_installed = True

for package_name, min_version in required_packages.items():
    try:
        if package_name == 'sklearn':
            import sklearn
            package = sklearn
            actual_name = 'scikit-learn'
        else:
            package = __import__(package_name)
            actual_name = package_name
        
        version = getattr(package, '__version__', 'unknown')
        print(f"    ✓ {actual_name:20s} : {version}")
    except ImportError:
        print(f"    ✗ {package_name:20s} : NON INSTALLE")
        all_installed = False

if not all_installed:
    print("\n    Pour installer les packages manquants :")
    print("    pip install -r requirements.txt")

# Verification de ukdale.h5
print(f"\n[3] Dataset UK-DALE")
if os.path.exists('ukdale.h5'):
    size_gb = os.path.getsize('ukdale.h5') / (1024**3)
    print(f"    ✓ ukdale.h5 trouve ({size_gb:.2f} GB)")
else:
    print(f"    ✗ ukdale.h5 introuvable dans le repertoire courant")
    print(f"    Repertoire actuel : {os.getcwd()}")

# Verification des modules locaux
print(f"\n[4] Modules du Projet")
local_modules = ['feature_extraction', 'build_nilm_dataset', 'visualize_data']

for module_name in local_modules:
    module_file = f"{module_name}.py"
    if os.path.exists(module_file):
        print(f"    ✓ {module_file}")
    else:
        print(f"    ✗ {module_file} introuvable")

# Test rapide de NILMTK
print(f"\n[5] Test de NILMTK")
try:
    from nilmtk import DataSet
    print("    ✓ NILMTK peut etre importe")
    
    if os.path.exists('ukdale.h5'):
        try:
            print("    Test de chargement du dataset...")
            dataset = DataSet('ukdale.h5')
            buildings = list(dataset.buildings.keys())
            print(f"    ✓ Dataset charge avec succes")
            print(f"    Batiments disponibles : {buildings}")
        except Exception as e:
            print(f"    ✗ Erreur lors du chargement : {e}")
    
except ImportError as e:
    print(f"    ✗ Impossible d'importer NILMTK : {e}")
    print("    Installer avec : pip install nilmtk")

# Verification des dossiers
print(f"\n[6] Structure des Dossiers")
dirs_to_check = ['data', 'figures']

for dir_name in dirs_to_check:
    if os.path.exists(dir_name):
        print(f"    ✓ {dir_name}/ existe")
    else:
        print(f"    ⚠ {dir_name}/ n'existe pas (sera cree automatiquement)")

# Resume
print("\n" + "="*70)
print(" RESUME")
print("="*70)

if all_installed and os.path.exists('ukdale.h5'):
    print("\n✅ Environnement pret !")
    print("\nProchaines etapes :")
    print("  1. Lancer la demo rapide : python demo_quick.py")
    print("  2. Ouvrir le notebook : jupyter notebook NILM_Pipeline_Complete.ipynb")
    print("  3. Consulter le guide : QUICKSTART.md")
else:
    print("\n⚠️ Configuration incomplete")
    if not all_installed:
        print("\n  → Installer les packages manquants :")
        print("     pip install -r requirements.txt")
    if not os.path.exists('ukdale.h5'):
        print("\n  → Placer ukdale.h5 dans le repertoire courant")

print("\n" + "="*70 + "\n")
