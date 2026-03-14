import os
import pandas as pd
import numpy as np
from tdc.multi_pred import DTI

def load_davis_dataset(data_dir='data'):
    """
    Loads and processes the Davis dataset using PyTDC.
    """
    os.makedirs(data_dir, exist_ok=True)
    
    print("Loading Davis dataset from PyTDC...")
    data = DTI(name='Davis', path=data_dir)
    df = data.get_data()
    
    # Davis columns in TDC: 'Drug_ID', 'Drug', 'Target_ID', 'Target', 'Y'
    # 'Drug' is SMILES, 'Target' is protein sequence, 'Y' is affinity (Kd in nM)
    
    print(f"Dataset loaded with {len(df)} entries.")
    
    # Binarize affinity
    # In TDC Davis, 'Y' is Kd in nM. 
    # A common threshold is 30nM. 
    # Active if Kd < 30.
    threshold = 30.0
    df['label'] = (df['Y'] <= threshold).astype(int)
    
    # Rename columns for clarity
    df = df.rename(columns={
        'Drug': 'smiles',
        'Target': 'protein_sequence',
        'Y': 'affinity'
    })
    
    print(f"Binarized affinity with threshold {threshold}nM. {df['label'].sum()} active samples.")
    
    return df

if __name__ == "__main__":
    df = load_davis_dataset()
    print(df.head())
    print("Label distribution:")
    print(df['label'].value_counts())
    
    # Save a small subset for quick testing if needed
    df.to_csv('data/davis_processed.csv', index=False)
