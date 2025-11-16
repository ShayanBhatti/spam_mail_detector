# simple_spam_detector.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def create_simple_detector():
    print("🔄 Loading data...")
    df = pd.read_csv('emails.csv')
    
    # Prepare features and target
    X = df.drop(['Email No.', 'Prediction'], axis=1)
    y = df['Prediction']
    
    print(f"📊 Data: {X.shape[0]} emails, {X.shape[1]} features")
    print(f"🎯 Target: {y.sum()} spam, {len(y)-y.sum()} ham")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train a simple but effective model
    print("🤖 Training model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"✅ Model trained!")
    print(f"📈 Accuracy: {accuracy:.4f}")
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Check prediction balance
    print(f"\n🔍 Prediction distribution in test set:")
    print(f"Spam predictions: {y_pred.sum()}")
    print(f"Ham predictions: {len(y_pred) - y_pred.sum()}")
    
    # Save model
    model_data = {
        'model': model,
        'feature_names': X.columns.tolist(),
        'threshold': 0.6
    }
    
    joblib.dump(model_data, 'simple_spam_model.joblib')
    print("💾 Model saved as 'simple_spam_model.joblib'")
    
    return model

if __name__ == "__main__":
    create_simple_detector()