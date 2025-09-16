#!/usr/bin/env python3
"""
ModLog Local Inference System
Test the trained model with various queries to predict functions.
"""

import sqlite3
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import re
import json

class ModLogInference:
    def __init__(self, db_path='modelog.db'):
        self.db_path = db_path
        self.vectorizer = None
        self.classifier = None
        self.function_names = []
        self.trained = False
    
    def load_training_data(self):
        """Load training data from database"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
        SELECT p.text as prompt, f.name as function_name
        FROM mappings m
        JOIN prompts p ON m.prompt_id = p.id
        JOIN functions f ON m.function_id = f.id
        ''')
        
        data = cursor.fetchall()
        conn.close()
        
        texts = [row['prompt'] for row in data]
        labels = [row['function_name'] for row in data]
        
        return texts, labels
    
    def preprocess_text(self, text):
        """Simple text preprocessing"""
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Keep alphanumeric and common punctuation
        text = re.sub(r'[^\w\s\.\?\!\:\-/\\]', ' ', text)
        return text.strip()
    
    def train(self):
        """Train the local model"""
        print("🤖 Loading training data...")
        texts, labels = self.load_training_data()
        
        # Preprocess texts
        processed_texts = [self.preprocess_text(text) for text in texts]
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),  # unigrams and bigrams
            stop_words='english',
            min_df=2  # ignore terms that appear in less than 2 documents
        )
        
        # Fit vectorizer and transform texts
        X = self.vectorizer.fit_transform(processed_texts)
        y = labels
        
        # Get unique function names
        self.function_names = list(set(labels))
        
        # Split data for validation
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train classifier
        print("🔥 Training classifier...")
        self.classifier = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        )
        self.classifier.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Model trained successfully!")
        print(f"📊 Validation Accuracy: {accuracy:.3f}")
        print(f"🎯 Functions: {len(self.function_names)}")
        print(f"📝 Training Examples: {len(texts)}")
        
        self.trained = True
        return accuracy
    
    def predict(self, query, top_k=3):
        """Predict function for a given query"""
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Preprocess query
        processed_query = self.preprocess_text(query)
        
        # Vectorize
        X_query = self.vectorizer.transform([processed_query])
        
        # Get prediction probabilities
        probabilities = self.classifier.predict_proba(X_query)[0]
        
        # Get top k predictions
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            function_name = self.classifier.classes_[idx]
            confidence = probabilities[idx]
            results.append((function_name, confidence))
        
        return results
    
    def test_queries(self, queries):
        """Test the model with various queries"""
        print("🧪 Testing ModLog Inference System")
        print("="*60)
        
        for i, query in enumerate(queries, 1):
            print(f"\\n🔸 Test {i}: \"{query}\"")
            
            predictions = self.predict(query, top_k=3)
            
            print("   📈 Predictions:")
            for j, (func_name, confidence) in enumerate(predictions, 1):
                confidence_bar = "█" * int(confidence * 20)
                print(f"      {j}. {func_name:<18} {confidence:.3f} |{confidence_bar:<20}|")

def main():
    # Initialize inference system
    model = ModLogInference()
    
    # Train the model
    accuracy = model.train()
    
    # Test queries covering various scenarios
    test_queries = [
        # SCP/SCU with parameters
        "Start SCP service on port 104 with AE title WORKSTATION",
        "Begin SCU connection to PACS on port 11112",
        
        # Discovery with paths
        "Start discovery scan on path C:\\DICOM\\Studies",
        "Begin discovery on /opt/dicom/data with pattern *.dcm",
        
        # Indexing
        "Index DICOM files in D:\\Medical\\Archive",
        "Start indexing process for MRI studies",
        
        # Database operations
        "Run select query on patient table",
        "Insert new patient record into database",
        "Add column to imaging_studies table",
        
        # Trust and model settings
        "Set trust level to 0.85",
        "Switch to latest AI model",
        "List all available models",
        
        # Administrative
        "Show database schema",
        "Get migration status for site",
        "Quit the application",
        
        # Simple/ambiguous queries
        "Help me",
        "What can you do?",
        "Start something"
    ]
    
    model.test_queries(test_queries)
    
    # Interactive testing
    print("\\n" + "="*60)
    print("🎮 Interactive Testing (type 'quit' to exit)")
    print("="*60)
    
    while True:
        try:
            user_query = input("\\n🤔 Enter your query: ").strip()
            if user_query.lower() in ['quit', 'exit', 'q']:
                break
            
            if user_query:
                predictions = model.predict(user_query, top_k=3)
                print("   📈 Predictions:")
                for j, (func_name, confidence) in enumerate(predictions, 1):
                    confidence_bar = "█" * int(confidence * 20)
                    print(f"      {j}. {func_name:<18} {confidence:.3f} |{confidence_bar:<20}|")
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\\n👋 Thanks for testing ModLog!")

if __name__ == "__main__":
    main()