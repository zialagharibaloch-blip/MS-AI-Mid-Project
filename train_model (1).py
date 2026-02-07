"""
AI-Based Fraud Detection Engine - Training Script
Trains Random Forest and Logistic Regression models on credit card fraud data
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_auc_score, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')

def load_data(filepath='creditcard.csv'):
    """Load and perform basic checks on the dataset"""
    print("="*70)
    print("LOADING DATASET")
    print("="*70)
    
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Dataset loaded successfully: {df.shape[0]:,} rows × {df.shape[1]} columns")
        
        # Basic checks
        print(f"\nMissing values: {df.isnull().sum().sum()}")
        print(f"Duplicate rows: {df.duplicated().sum()}")
        
        # Class distribution
        class_counts = df['Class'].value_counts()
        fraud_ratio = class_counts[1] / class_counts.sum()
        print(f"\nClass Distribution:")
        print(f"  Legitimate: {class_counts[0]:,} ({(1-fraud_ratio)*100:.2f}%)")
        print(f"  Fraudulent: {class_counts[1]:,} ({fraud_ratio*100:.2f}%)")
        print(f"  Imbalance Ratio: 1:{int(class_counts[0]/class_counts[1])}")
        
        return df
    
    except FileNotFoundError:
        print("❌ Error: creditcard.csv not found!")
        print("Please download the dataset from Kaggle:")
        print("https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        return None

def prepare_data(df, test_size=0.2, random_state=42):
    """Split data into train and test sets"""
    print("\n" + "="*70)
    print("PREPARING DATA")
    print("="*70)
    
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]:,} samples ({X_train.shape[0]/len(df)*100:.1f}%)")
    print(f"Test set: {X_test.shape[0]:,} samples ({X_test.shape[0]/len(df)*100:.1f}%)")
    print(f"\nTrain fraud ratio: {y_train.mean():.4f}")
    print(f"Test fraud ratio: {y_test.mean():.4f}")
    
    return X_train, X_test, y_train, y_test

def create_preprocessing_pipeline():
    """Create preprocessing pipeline for features"""
    num_scale_cols = ['Time', 'Amount']
    
    preprocess = ColumnTransformer(
        transformers=[('scale', StandardScaler(), num_scale_cols)],
        remainder='passthrough'
    )
    
    print("\n✓ Preprocessing pipeline created")
    print(f"  Scaling: {num_scale_cols}")
    print(f"  Passthrough: V1-V28 features")
    
    return preprocess

def train_logistic_regression(X_train, y_train, X_test, y_test, preprocess):
    """Train and evaluate Logistic Regression model"""
    print("\n" + "="*70)
    print("TRAINING LOGISTIC REGRESSION")
    print("="*70)
    
    lr_pipeline = Pipeline([
        ('preprocess', preprocess),
        ('model', LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42))
    ])
    
    lr_pipeline.fit(X_train, y_train)
    print("✓ Model trained successfully")
    
    # Predictions
    y_pred = lr_pipeline.predict(X_test)
    y_proba = lr_pipeline.predict_proba(X_test)[:, 1]
    
    # Evaluation
    print("\nPerformance Metrics:")
    print(classification_report(y_test, y_pred, digits=4, target_names=['Legitimate', 'Fraudulent']))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(f"PR-AUC: {average_precision_score(y_test, y_proba):.4f}")
    
    # Cross-validation
    print("\nPerforming 5-Fold Cross-Validation...")
    cv_scores = cross_val_score(
        lr_pipeline, X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='roc_auc', n_jobs=-1
    )
    print(f"CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return lr_pipeline, {
        'roc_auc': roc_auc_score(y_test, y_proba),
        'pr_auc': average_precision_score(y_test, y_proba)
    }

def train_random_forest(X_train, y_train, X_test, y_test, preprocess):
    """Train and evaluate Random Forest model"""
    print("\n" + "="*70)
    print("TRAINING RANDOM FOREST")
    print("="*70)
    
    rf_pipeline = Pipeline([
        ('preprocess', preprocess),
        ('model', RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=4,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        ))
    ])
    
    print("Training model (this may take a few minutes)...")
    rf_pipeline.fit(X_train, y_train)
    print("✓ Model trained successfully")
    
    # Predictions
    y_pred = rf_pipeline.predict(X_test)
    y_proba = rf_pipeline.predict_proba(X_test)[:, 1]
    
    # Evaluation
    print("\nPerformance Metrics:")
    print(classification_report(y_test, y_pred, digits=4, target_names=['Legitimate', 'Fraudulent']))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print(f"PR-AUC: {average_precision_score(y_test, y_proba):.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives: {tn:,}")
    print(f"  False Positives: {fp:,}")
    print(f"  False Negatives: {fn:,}")
    print(f"  True Positives: {tp:,}")
    
    # Cross-validation
    print("\nPerforming 5-Fold Cross-Validation...")
    cv_scores = cross_val_score(
        rf_pipeline, X_train, y_train,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring='roc_auc', n_jobs=-1
    )
    print(f"CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return rf_pipeline, {
        'roc_auc': roc_auc_score(y_test, y_proba),
        'pr_auc': average_precision_score(y_test, y_proba)
    }

def save_best_model(model, metrics, filepath='fraud_pipeline.pkl'):
    """Save the trained model to disk"""
    print("\n" + "="*70)
    print("SAVING MODEL")
    print("="*70)
    
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"✓ Model saved: {filepath}")
    print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC: {metrics['pr_auc']:.4f}")
    
    # Verify
    with open(filepath, 'rb') as f:
        loaded_model = pickle.load(f)
    print("✓ Model verification successful")

def main():
    """Main training pipeline"""
    print("\n" + "="*70)
    print("AI-BASED FRAUD DETECTION ENGINE - TRAINING")
    print("="*70 + "\n")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Create preprocessing
    preprocess = create_preprocessing_pipeline()
    
    # Train models
    lr_model, lr_metrics = train_logistic_regression(X_train, y_train, X_test, y_test, preprocess)
    rf_model, rf_metrics = train_random_forest(X_train, y_train, X_test, y_test, preprocess)
    
    # Model comparison
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    print(f"{'Model':<25} {'ROC-AUC':<10} {'PR-AUC':<10}")
    print("-"*70)
    print(f"{'Logistic Regression':<25} {lr_metrics['roc_auc']:<10.4f} {lr_metrics['pr_auc']:<10.4f}")
    print(f"{'Random Forest':<25} {rf_metrics['roc_auc']:<10.4f} {rf_metrics['pr_auc']:<10.4f}")
    print("="*70)
    
    # Save best model
    if rf_metrics['roc_auc'] > lr_metrics['roc_auc']:
        print("\n✓ Best Model: Random Forest")
        save_best_model(rf_model, rf_metrics)
    else:
        print("\n✓ Best Model: Logistic Regression")
        save_best_model(lr_model, lr_metrics)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print("\nNext Steps:")
    print("1. Run the Streamlit app: streamlit run app_enhanced.py")
    print("2. Upload creditcard.csv to test predictions")
    print("3. Analyze individual or batch transactions")
    print("\n✨ Happy fraud detection! ✨\n")

if __name__ == "__main__":
    main()
