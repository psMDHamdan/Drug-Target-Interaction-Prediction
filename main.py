import os
import argparse
import pandas as pd
import numpy as np
from src.data_loader import load_davis_dataset
from src.features import DrugFeaturizer, ProteinFeaturizer
from src.model import DTIModel, plot_roc_curve

def run_pipeline(args):
    # 1. Load Data
    if args.mode == 'train' or args.mode == 'evaluate':
        if os.path.exists('data/davis_processed.csv'):
            print("Loading existing processed dataset...")
            df = pd.read_csv('data/davis_processed.csv')
        else:
            df = load_davis_dataset()
        
        print("Featurizing data...")
        df_feat = DrugFeaturizer()
        pf_feat = ProteinFeaturizer()
        
        # For efficiency in this demo/baseline, we might subset or use a cached version
        # But let's try the full for now if it's manageable
        drug_feats = df_feat.featurize(df['smiles'].tolist())
        protein_feats = pf_feat.featurize(df['protein_sequence'].tolist())
        
        X = np.hstack([drug_feats, protein_feats])
        y = df['label'].values
        
        print(f"Feature matrix shape: {X.shape}")
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        model = DTIModel()
        
        if args.mode == 'train':
            model.train(X_train, y_train)
            model.save(args.model_path)
            
            # Evaluate on test set
            metrics = model.evaluate(X_test, y_test)
            print(f"Test Set Metrics: {metrics}")
            
            # Plot ROC
            y_score = model.predict_proba(X_test)
            plot_roc_curve(y_test, y_score, save_path='results/roc_curve.png')
            
        elif args.mode == 'evaluate':
            model = DTIModel.load(args.model_path)
            metrics = model.evaluate(X_test, y_test)
            print(f"Evaluation Metrics: {metrics}")
            
    elif args.mode == 'predict':
        if not args.smiles or not args.sequence:
            print("Error: SMILES and Protein Sequence are required for prediction.")
            return
        
        model = DTIModel.load(args.model_path)
        df_feat = DrugFeaturizer()
        pf_feat = ProteinFeaturizer()
        
        drug_feat = df_feat.smiles_to_fp(args.smiles)
        prot_feat = pf_feat.sequence_to_aac(args.sequence)
        
        X = np.hstack([drug_feat, prot_feat]).reshape(1, -1)
        prob = model.predict_proba(X)[0]
        prediction = model.predict(X)[0]
        
        print(f"\nPrediction for Drug: {args.smiles}")
        print(f"For Protein Sequence: {args.sequence[:50]}...")
        print(f"Binding Probability: {prob:.4f}")
        print(f"Outcome: {'Binding' if prediction == 1 else 'No Binding'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drug-Target Interaction Prediction Tool")
    parser.add_argument('--mode', type=str, choices=['train', 'evaluate', 'predict'], default='train', help="Mode of operation")
    parser.add_argument('--model_path', type=str, default='models/dti_model.joblib', help="Path to save/load model")
    parser.add_argument('--smiles', type=str, help="Drug SMILES for prediction")
    parser.add_argument('--sequence', type=str, help="Protein amino acid sequence for prediction")
    
    args = parser.parse_args()
    
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    run_pipeline(args)
