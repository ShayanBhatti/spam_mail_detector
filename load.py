import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import re
from collections import Counter

# Load and explore the dataset
def load_and_analyze_data():
    # Read the CSV file
    df = pd.read_csv('emails.csv')
    
    print("Dataset Shape:", df.shape)
    print("\nColumns:", df.columns.tolist()[:10], "...")  # First 10 columns
    print("\nTarget variable (last column):", df.columns[-1])
    
    # Check the target distribution
    print("\nTarget distribution:")
    print(df[df.columns[-1]].value_counts())
    
    return df

# Load data
df = load_and_analyze_data()