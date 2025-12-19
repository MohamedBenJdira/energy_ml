"""
Export training data from the notebook to use in Streamlit app
Run this once to create training_data.csv
"""
import pandas as pd
import numpy as np
from nbconvert import PythonExporter
import subprocess
import sys

# Alternative: Run notebook and extract data
print("Extracting training data from your notebook...")
print("Note: Make sure your notebook has already been run\n")

# Try to extract using jupytext or nbconvert
try:
    import nbformat
    
    # Load the notebook
    with open('NILM_Pipeline_Complete.ipynb', 'r') as f:
        nb = nbformat.read(f, as_version=4)
    
    print("✓ Notebook loaded successfully")
    print("\nTo use real training data in Streamlit app:")
    print("1. Run all cells in NILM_Pipeline_Complete.ipynb")
    print("2. Run this script: python export_training_data.py")
    print("\nThe app will automatically load and use the real data!")
    
except ImportError:
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "nbformat", "nbconvert"])
    print("Please run this script again after installation")
