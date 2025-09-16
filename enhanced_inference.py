#!/usr/bin/env python3
"""
Enhanced ModelOG Inference System
Improved version with better feature engineering and parameter extraction.
Includes automatic model persistence and command-line interface.
"""

import sqlite3
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import re
import json
import pickle
import os
import shutil
from datetime import datetime
from pathlib import Path
import argparse
from typing import Dict, List, Tuple, Any

class EnhancedModelOGInference:
    def __init__(self, db_path='modelOG.db', model_dir='models'):
        self.db_path = db_path
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.vectorizer_path = self.model_dir / 'tfidf_vectorizer.pkl'
        self.classifier_path = self.model_dir / 'random_forest_classifier.pkl'
        self.backup_dir = Path('backup')
        self.backup_dir.mkdir(exist_ok=True)
        
        self.vectorizer = None
        self.classifier = None
        self.function_names = []
        self.trained = False
        self.parameter_patterns = {
            'ports': r'port\s+(\d+)',
            'ae_titles': r'(?:AE\s+title|ae_title)\s+(\w+)',
            'paths': r'(?:path|directory)\s+([A-Z]:[\\\/][\w\\\/\-\.]+|\/[\w\/\-\.]+)',
            'file_patterns': r'(\*\.\w+|[A-Z]+\*\.\w+)',
            'trust_levels': r'trust\s+level\s+(?:to\s+)?([0-9]\.[0-9]+|\w+)',
            'databases': r'(PACS_DB|DICOM_SERVER|localhost:\d+|\w+_DB)',
            'models': r'(?:model|AI)\s+(\w+)',
            'operations': r'(select|insert|update|delete|add|create)',
            'scp_scu': r'(SCP|SCU|scp|scu)',
            'actions': r'(start|begin|initiate|launch|run|execute|quit|exit|stop)'
        }
        
    def extract_parameters(self, text: str) -> Dict[str, List[str]]:
        """Extract parameters from text using regex patterns"""
        params = {}
        for param_type, pattern in self.parameter_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                params[param_type] = matches
        return params
    
    def create_feature_vector(self, text: str) -> Dict[str, Any]:
        """Create enhanced feature vector from text"""
        features = {}
        
        # Basic text features
        words = text.lower().split()
        features['word_count'] = len(words)
        features['char_count'] = len(text)
        features['avg_word_length'] = np.mean([len(w) for w in words]) if words else 0
        
        # Parameter presence features
        params = self.extract_parameters(text)
        for param_type in self.parameter_patterns.keys():
            features[f'has_{param_type}'] = 1 if param_type in params else 0
            features[f'count_{param_type}'] = len(params.get(param_type, []))
        
        # Keyword presence features
        keywords = {
            'dicom_related': ['dicom', 'pacs', 'imaging', 'medical', 'scan', 'study', 'patient'],
            'database_related': ['database', 'table', 'query', 'select', 'insert', 'schema', 'column'],
            'network_related': ['server', 'port', 'connection', 'socket', 'service'],
            'file_related': ['file', 'directory', 'path', 'index', 'parse'],
            'admin_related': ['help', 'status', 'quit', 'exit', 'list', 'show'],
            'action_related': ['start', 'begin', 'run', 'execute', 'stop', 'set', 'get']
        }
        
        text_lower = text.lower()
        for category, words in keywords.items():
            features[f'{category}_score'] = sum(1 for word in words if word in text_lower)
        
        return features
    
    def load_training_data(self):
        """Load training data from database with enhanced features"""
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
    
    def train(self, force_retrain=False, auto_save=True):
        """Train the enhanced model with automatic persistence"""
        
        # Try loading existing model first
        if not force_retrain and self.load_models():
            print("✅ Using existing trained model (use --force-retrain to rebuild)")
            return 1.0  # Assume good accuracy for loaded model
        
        print("🤖 Loading and processing training data...")
        texts, labels = self.load_training_data()
        
        # Create TF-IDF features
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            ngram_range=(1, 3),  # unigrams, bigrams, and trigrams
            stop_words='english',
            min_df=1,
            analyzer='word',
            lowercase=True
        )
        
        # Fit and transform texts
        tfidf_features = self.vectorizer.fit_transform(texts)
        
        # Create enhanced features
        print("🔧 Engineering additional features...")
        enhanced_features = []
        for text in texts:
            features = self.create_feature_vector(text)
            enhanced_features.append(list(features.values()))
        
        enhanced_features = np.array(enhanced_features)
        
        # Combine TF-IDF and enhanced features
        from scipy.sparse import hstack, csr_matrix
        combined_features = hstack([tfidf_features, csr_matrix(enhanced_features)])
        
        # Get unique function names
        self.function_names = list(set(labels))
        
        # Split data for validation
        X_train, X_test, y_train, y_test = train_test_split(
            combined_features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Train classifier with Random Forest for better performance
        print("🌲 Training Random Forest classifier...")
        self.classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.classifier.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"✅ Enhanced model trained successfully!")
        print(f"📊 Validation Accuracy: {accuracy:.3f}")
        print(f"🎯 Functions: {len(self.function_names)}")
        print(f"📝 Training Examples: {len(texts)}")
        print(f"🔧 Feature Dimensions: {combined_features.shape[1]}")
        
        self.trained = True
        self.feature_names = list(self.create_feature_vector("dummy").keys())
        
        # Auto-save trained model
        if auto_save:
            self.save_models()
        
        return accuracy
    
    def predict_with_params(self, query: str, top_k: int = 3) -> Tuple[List[Tuple[str, float]], Dict]:
        """Enhanced prediction with parameter extraction"""
        if not self.trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Extract parameters
        extracted_params = self.extract_parameters(query)
        
        # Create TF-IDF features
        tfidf_features = self.vectorizer.transform([query])
        
        # Create enhanced features
        enhanced_features = np.array([list(self.create_feature_vector(query).values())])
        
        # Combine features
        from scipy.sparse import hstack, csr_matrix
        combined_features = hstack([tfidf_features, csr_matrix(enhanced_features)])
        
        # Get prediction probabilities
        probabilities = self.classifier.predict_proba(combined_features)[0]
        
        # Get top k predictions
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            function_name = self.classifier.classes_[idx]
            confidence = probabilities[idx]
            results.append((function_name, confidence))
        
        return results, extracted_params
    
    def backup_models(self):
        """Create timestamped backup of existing models"""
        if self.vectorizer_path.exists() or self.classifier_path.exists():
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            backup_subdir = self.backup_dir / f'models_{timestamp}'
            backup_subdir.mkdir(exist_ok=True)
            
            if self.vectorizer_path.exists():
                shutil.copy2(self.vectorizer_path, backup_subdir / 'tfidf_vectorizer.pkl')
            if self.classifier_path.exists():
                shutil.copy2(self.classifier_path, backup_subdir / 'random_forest_classifier.pkl')
            
            print(f"📂 Models backed up to: {backup_subdir}")
    
    def save_models(self):
        """Save trained models to disk"""
        if not self.trained:
            raise ValueError("No trained model to save")
        
        # Backup existing models before saving new ones
        self.backup_models()
        
        # Save vectorizer
        with open(self.vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        # Save classifier
        with open(self.classifier_path, 'wb') as f:
            pickle.dump(self.classifier, f)
        
        # Save metadata
        metadata = {
            'function_names': self.function_names,
            'feature_names': self.feature_names,
            'trained_at': datetime.now().isoformat(),
            'model_type': 'RandomForestClassifier',
            'vectorizer_type': 'TfidfVectorizer'
        }
        
        metadata_path = self.model_dir / 'model_metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"💾 Models saved to: {self.model_dir}")
    
    def load_models(self) -> bool:
        """Load trained models from disk"""
        if not (self.vectorizer_path.exists() and self.classifier_path.exists()):
            return False
        
        try:
            # Load vectorizer
            with open(self.vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Load classifier
            with open(self.classifier_path, 'rb') as f:
                self.classifier = pickle.load(f)
            
            # Load metadata if available
            metadata_path = self.model_dir / 'model_metadata.json'
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                self.function_names = metadata.get('function_names', [])
                self.feature_names = metadata.get('feature_names', [])
            
            self.trained = True
            print(f"📥 Models loaded from: {self.model_dir}")
            return True
            
        except Exception as e:
            print(f"❌ Failed to load models: {e}")
            return False
    
    def clear_models(self):
        """Clear PKL storage (remove saved models)"""
        # Backup before clearing
        self.backup_models()
        
        files_removed = []
        for path in [self.vectorizer_path, self.classifier_path, self.model_dir / 'model_metadata.json']:
            if path.exists():
                path.unlink()
                files_removed.append(path.name)
        
        self.vectorizer = None
        self.classifier = None
        self.function_names = []
        self.trained = False
        
        if files_removed:
            print(f"🗑️  Cleared PKL storage: {', '.join(files_removed)}")
        else:
            print("📭 No PKL files found to clear")
    
    def analyze_prediction(self, query: str):
        """Detailed analysis of a prediction"""
        predictions, params = self.predict_with_params(query, top_k=5)
        
        print(f"🔍 Analysis for: \"{query}\"")
        print("-" * 50)
        
        # Show extracted parameters
        if params:
            print("📝 Extracted Parameters:")
            for param_type, values in params.items():
                print(f"   {param_type}: {values}")
        else:
            print("📝 No specific parameters detected")
        
        # Show predictions
        print("\\n📈 Function Predictions:")
        for i, (func_name, confidence) in enumerate(predictions, 1):
            bar_length = int(confidence * 30)
            confidence_bar = "█" * bar_length
            print(f"   {i}. {func_name:<20} {confidence:.3f} |{confidence_bar:<30}|")
        
        # Show feature analysis for top prediction if confidence is reasonable
        top_func, top_conf = predictions[0]
        if top_conf > 0.1:
            print(f"\\n🎯 Top prediction: {top_func} (confidence: {top_conf:.3f})")
        else:
            print(f"\\n⚠️  Low confidence predictions - query might be ambiguous")

def main():
    """Main function with CLI interface"""
    parser = argparse.ArgumentParser(description='ModelOG Enhanced Inference System')
    parser.add_argument('--db-path', default='modelOG.db', help='Path to database file')
    parser.add_argument('--model-dir', default='models', help='Directory for model storage')
    parser.add_argument('--force-retrain', action='store_true', help='Force retraining even if model exists')
    parser.add_argument('--no-save', action='store_true', help='Skip auto-saving trained model')
    parser.add_argument('--clear-models', action='store_true', help='Clear PKL storage and exit')
    parser.add_argument('--backup-models', action='store_true', help='Backup current models and exit')
    parser.add_argument('--test-only', action='store_true', help='Load model and run tests only')
    parser.add_argument('--interactive', action='store_true', help='Skip tests and go straight to interactive mode')
    
    args = parser.parse_args()
    
    model = EnhancedModelOGInference(db_path=args.db_path, model_dir=args.model_dir)
    
    # Handle utility commands
    if args.clear_models:
        model.clear_models()
        return
    
    if args.backup_models:
        model.backup_models()
        return
    
    # Train or load the model
    if args.test_only:
        if not model.load_models():
            print("❌ No trained model found. Run without --test-only to train first.")
            return
        accuracy = "loaded"
    else:
        accuracy = model.train(
            force_retrain=args.force_retrain, 
            auto_save=not args.no_save
        )
    
    # Skip to interactive mode if requested
    if args.interactive:
        run_interactive_mode(model)
        return
    
    # Test with various queries
    test_cases = [
        # Parameter-rich queries
        "Start SCP service on port 104 with AE title WORKSTATION",
        "Begin discovery scan on path C:\\DICOM\\Archive with pattern *.dcm",
        "Set trust level to 0.85 for the connection",
        "Index DICOM files in /opt/medical/studies matching MR*.dcm",
        
        # Database queries
        "SELECT * FROM patients WHERE age > 50",
        "INSERT INTO studies VALUES (1, 'MRI', 'completed')",
        "Add column patient_id to imaging_table",
        
        # Admin commands
        "Show database schema",
        "Get migration status",
        "List all available models",
        "Switch to latest AI model",
        
        # Simple commands
        "Help me",
        "Quit application",
        "Start indexing",
        "Run discovery"
    ]
    
    print("\\n" + "="*70)
    print("🧪 Enhanced ModelOG Function Prediction Tests")
    print("="*70)
    
    for i, query in enumerate(test_cases, 1):
        print(f"\\n📋 Test {i}")
        model.analyze_prediction(query)
    
    # Interactive mode
    run_interactive_mode(model)

def run_interactive_mode(model):
    """Run interactive testing mode"""
    print("\\n" + "="*70)
    print("🎮 Interactive Testing Mode (type 'quit' to exit)")
    print("="*70)
    
    while True:
        try:
            user_query = input("\\n🤔 Enter your query: ").strip()
            if user_query.lower() in ['quit', 'exit', 'q']:
                break
            
            if user_query:
                model.analyze_prediction(user_query)
        
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\\n👋 Thanks for testing Enhanced ModelOG!")

if __name__ == "__main__":
    main()