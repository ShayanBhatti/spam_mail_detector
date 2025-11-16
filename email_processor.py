# email_processor_improved.py
import re
import joblib
import numpy as np
from collections import Counter

class ImprovedEmailProcessor:
    def __init__(self, model_path='improved_spam_model.joblib'):
        # Load the trained model and feature names
        model_data = joblib.load(model_path)
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.threshold = model_data.get('threshold', 0.6)  # Adjustable threshold
    
    def preprocess_text(self, text):
        """Enhanced text preprocessing"""
        if not text or not isinstance(text, str):
            return []
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits, keep only words
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize and remove very short words
        words = [word for word in text.split() if len(word) > 2]
        
        return words
    
    def extract_features(self, email_text):
        """Enhanced feature extraction"""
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
        """Enhanced prediction with adjustable threshold"""
        try:
            if not email_text or len(email_text.strip()) < 10:
                return {
                    'error': 'Email text is too short. Please provide more content.'
                }
            
            # Extract features
            features = self.extract_features(email_text)
            
            # Get probabilities
            probability = self.model.predict_proba(features)[0]
            spam_prob = float(probability[1])
            ham_prob = float(probability[0])
            
            # Use custom threshold if provided, else use model threshold
            threshold = custom_threshold if custom_threshold is not None else self.threshold
            
            # Make prediction with threshold
            is_spam = spam_prob > threshold
            
            # Calculate confidence based on distance from threshold
            confidence = abs(spam_prob - threshold) + 0.5  # Normalize to 0.5-1.0 range
            confidence = min(confidence, 1.0)
            
            result = {
                'is_spam': bool(is_spam),
                'confidence': float(confidence),
                'spam_probability': spam_prob,
                'ham_probability': ham_prob,
                'threshold_used': threshold,
                'decision_reason': self.get_decision_reason(is_spam, spam_prob, threshold)
            }
            
            return result
        
        except Exception as e:
            return {'error': f"Prediction error: {str(e)}"}
    
    def get_decision_reason(self, is_spam, spam_prob, threshold):
        """Provide reasoning for the decision"""
        if is_spam:
            return f"Email classified as SPAM (probability: {spam_prob:.3f} > threshold: {threshold})"
        else:
            return f"Email classified as HAM (probability: {spam_prob:.3f} ≤ threshold: {threshold})"