import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns

class DTIModel:
    def __init__(self, model_type='rf', **kwargs):
        if model_type == 'rf':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, **kwargs)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
    def train(self, X, y):
        print(f"Training model...")
        self.model.fit(X, y)
        print("Training complete.")

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        y_pred_proba = self.predict_proba(X_test)
        y_pred = self.predict(X_test)
        
        metrics = {
            'auc': roc_auc_score(y_test, y_pred_proba),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0)
        }
        return metrics

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, path):
        instance = cls()
        instance.model = joblib.load(path)
        print(f"Model loaded from {path}")
        return instance

def plot_roc_curve(y_true, y_score, save_path=None):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, y_score)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (area = {roc_auc_score(y_true, y_score):.2f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    if save_path:
        plt.savefig(save_path)
    plt.show()

if __name__ == "__main__":
    # Test with dummy data
    X = np.random.rand(100, 1044) # 1024 + 20
    y = np.random.randint(0, 2, 100)
    
    model = DTIModel()
    model.train(X, y)
    metrics = model.evaluate(X, y)
    print(f"Dummy metrics: {metrics}")
