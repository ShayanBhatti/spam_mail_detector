# email_processor_simple.py
import re
import joblib
import numpy as np
from collections import Counter

class SimpleEmailProcessor:
    def __init__(self, model_path='simple_spam_model.joblib'):
        # Load the trained model and feature names
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.threshold = model_data.get('threshold', 0.6)
    
    def preprocess_text(self, text):
        """Simple text preprocessing"""
        if not text or not isinstance(text, str):
            return []
        
        # Convert to lowercase and clean
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize
        words = text.split()
        return words
    
    def extract_features(self, email_text):
        """Extract features matching training data"""
        words = self.preprocess_text(email_text)
        
        # Create feature vector
        features = np.zeros(len(self.feature_names))
        
        # Map word counts
        word_counts = Counter(words)
        for i, word in enumerate(self.feature_names):
            if word in word_counts:
                features[i] = word_counts[word]
        
        return features.reshape(1, -1)
    
    def predict(self, email_text, custom_threshold=None):
        """Make prediction with adjustable threshold"""
        try:
            if not email_text or len(email_text.strip()) < 10:
                return {
                    'error': 'Please provide more email content (at least 10 characters).'
                }
            
            # Extract features
            features = self.extract_features(email_text)
            
            # Get probabilities
            probability = self.model.predict_proba(features)[0]
            spam_prob = float(probability[1])
            ham_prob = float(probability[0])
            
            # Use threshold
            threshold = custom_threshold if custom_threshold is not None else self.threshold
            is_spam = spam_prob > threshold
            
            # Calculate confidence
            confidence = max(spam_prob, ham_prob)
            
            result = {
                'is_spam': bool(is_spam),
                'confidence': float(confidence),
                'spam_probability': spam_prob,
                'ham_probability': ham_prob,
                'threshold_used': threshold
            }
            
            return result
        
        except Exception as e:
            return {'error': f"Prediction error: {str(e)}"}