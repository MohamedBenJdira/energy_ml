"""
Cell to add to your notebook AFTER data preprocessing (after X_train, y_train are created)
Add this as a new code cell to export the training data for Streamlit
"""

import pickle
import os

# After X_train, y_train, and feature_cols are defined in your notebook:
# Save training data for Streamlit app

output_dir = 'streamlit_data'
os.makedirs(output_dir, exist_ok=True)

# Save X_train and y_train
with open(f'{output_dir}/X_train.pkl', 'wb') as f:
    pickle.dump(X_train, f)

with open(f'{output_dir}/y_train.pkl', 'wb') as f:
    pickle.dump(y_train, f)

# Save feature column names
with open(f'{output_dir}/feature_cols.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)

print(f"✓ Training data exported successfully!")
print(f"  - X_train: {X_train.shape}")
print(f"  - y_train: {y_train.shape}")
print(f"  - Features: {len(feature_cols)}")
print(f"  - Saved to: {output_dir}/")
