# model_training_improved.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

class ImprovedSpamDetector:
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.threshold = 0.6  # Higher threshold to reduce false positives
        
    def load_data(self, filename):
        """Load and prepare the dataset"""
        df = pd.read_csv(filename)
        
        print("Dataset Info:")
        print(f"Total emails: {len(df)}")
        print(f"Spam: {df['Prediction'].sum()}, Ham: {len(df) - df['Prediction'].sum()}")
        print(f"Spam ratio: {df['Prediction'].mean():.3f}")
        
        # Separate features and target
        X = df.drop(['Email No.', 'Prediction'], axis=1)
        y = df['Prediction']
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def train_improved_model(self, X, y):
        """Train multiple models and select the best one"""
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        print(f"Training - Spam: {y_train.sum()}, Ham: {len(y_train) - y_train.sum()}")
        print(f"Test - Spam: {y_test.sum()}, Ham: {len(y_test) - y_test.sum()}")
        
        # Try multiple models with different parameters
        models = {
            'Random Forest Balanced': RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced'
            ),
            'Random Forest No Weight': RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight=None
            ),
            'Logistic Regression': LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000,
                C=0.1
            ),
            'Naive Bayes': MultinomialNB()
        }
        
        best_model = None
        best_score = 0
        best_name = ""
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"{name} Accuracy: {accuracy:.4f}")
            
            if accuracy > best_score:
                best_score = accuracy
                best_model = model
                best_name = name
        
        print(f"\n🏆 Best model: {best_name} with accuracy: {best_score:.4f}")
        
        # Test the best model
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        
        print("\n📊 Detailed Performance:")
        print(classification_report(y_test, y_pred))
        
        # Analyze predictions
        self.analyze_predictions(y_test, y_pred, y_pred_proba)
        
        self.model = best_model
        return X_train, X_test, y_train, y_test
    
    def analyze_predictions(self, y_true, y_pred, y_proba):
        """Analyze model predictions to understand bias"""
        print("\n🔍 Prediction Analysis:")
        
        # Check prediction distribution
        pred_counts = pd.Series(y_pred).value_counts()
        print(f"Predictions - Spam: {pred_counts.get(1, 0)}, Ham: {pred_counts.get(0, 0)}")
        
        # Check probability distribution
        print(f"Probability range: {y_proba.min():.3f} - {y_proba.max():.3f}")
        print(f"Mean probability: {y_proba.mean():.3f}")
        
        # Find optimal threshold
        print("\n📈 Threshold Analysis:")
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        for threshold in thresholds:
            y_pred_thresh = (y_proba > threshold).astype(int)
            spam_count = y_pred_thresh.sum()
            accuracy = accuracy_score(y_true, y_pred_thresh)
            print(f"Threshold {threshold}: {spam_count} spam predictions, Accuracy: {accuracy:.4f}")
    
    def save_model(self, filename='improved_spam_model.joblib'):
        """Save the trained model and feature names"""
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'threshold': self.threshold
        }
        joblib.dump(model_data, filename)
        print(f"💾 Improved model saved as {filename}")

def main():
    # Initialize improved spam detector
    detector = ImprovedSpamDetector()
    
    # Load data
    X, y = detector.load_data('emails.csv')
    
    # Train improved model
    detector.train_improved_model(X, y)
    
    # Save model
    detector.save_model()

if __name__ == "__main__":
    main()