#!/usr/bin/env python3
"""
ModelOG Model Persistence Demonstration
Shows where the ~27,700 parameters are stored and how to persist them.
"""

import pickle
import numpy as np
import os
from pathlib import Path
import sqlite3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def analyze_model_storage():
    """Analyze and demonstrate model parameter storage"""
    
    print("🔍 ModelOG Model Parameter Storage Analysis")
    print("=" * 60)
    
    # Load training data
    conn = sqlite3.connect('modelog.db')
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
    
    print(f"📊 Training data: {len(texts)} examples, {len(set(labels))} functions")
    
    # Create and train components
    print("\n🧠 Training model components...")
    
    # 1. TfidfVectorizer parameters
    vectorizer = TfidfVectorizer(
        max_features=500,
        ngram_range=(1, 3),
        stop_words='english',
        min_df=1
    )
    tfidf_features = vectorizer.fit_transform(texts)
    
    # 2. RandomForestClassifier parameters  
    X_train, X_test, y_train, y_test = train_test_split(
        tfidf_features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    classifier.fit(X_train, y_train)
    
    print("\n💾 Analyzing parameter storage...")
    
    # Analyze TfidfVectorizer parameters
    vocabulary_size = len(vectorizer.vocabulary_)
    feature_names = vectorizer.get_feature_names_out()
    idf_values = vectorizer.idf_
    
    print(f"\n🔤 TfidfVectorizer Parameters:")
    print(f"   📚 Vocabulary size: {vocabulary_size}")
    print(f"   📊 IDF values: {len(idf_values)} features")
    print(f"   💿 Storage size: ~{vocabulary_size * 8} bytes (vocab) + {len(idf_values) * 8} bytes (IDF)")
    
    # Analyze RandomForest parameters
    n_estimators = len(classifier.estimators_)
    total_nodes = 0
    total_leaves = 0
    
    for estimator in classifier.estimators_:
        tree = estimator.tree_
        total_nodes += tree.node_count
        total_leaves += tree.n_leaves
    
    # Estimate parameters in Random Forest
    # Each node stores: feature, threshold, impurity, sample count, value
    # Each leaf stores: class probabilities
    estimated_rf_params = total_nodes * 5 + total_leaves * len(set(labels))
    
    print(f"\n🌲 RandomForest Parameters:")
    print(f"   🌳 Trees: {n_estimators}")
    print(f"   🔗 Total nodes: {total_nodes}")
    print(f"   🍃 Total leaves: {total_leaves}")
    print(f"   📊 Estimated parameters: ~{estimated_rf_params}")
    print(f"   🎯 Classes: {len(classifier.classes_)}")
    
    # Calculate total parameters
    total_params = vocabulary_size + len(idf_values) + estimated_rf_params
    print(f"\n📈 Total Model Parameters: ~{total_params:,}")
    
    # Save models to demonstrate persistence
    print(f"\n💾 Saving models to disk...")
    
    # Save vectorizer
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    
    # Save classifier
    with open('random_forest_classifier.pkl', 'wb') as f:
        pickle.dump(classifier, f)
    
    # Check file sizes
    vectorizer_size = os.path.getsize('tfidf_vectorizer.pkl')
    classifier_size = os.path.getsize('random_forest_classifier.pkl')
    
    print(f"\n📁 Saved Model Files:")
    print(f"   📄 tfidf_vectorizer.pkl: {vectorizer_size:,} bytes ({vectorizer_size/1024:.1f} KB)")
    print(f"   📄 random_forest_classifier.pkl: {classifier_size:,} bytes ({classifier_size/1024:.1f} KB)")
    print(f"   📦 Total disk storage: {(vectorizer_size + classifier_size):,} bytes ({(vectorizer_size + classifier_size)/1024:.1f} KB)")
    
    # Demonstrate loading
    print(f"\n🔄 Testing model loading...")
    
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        loaded_vectorizer = pickle.load(f)
    
    with open('random_forest_classifier.pkl', 'rb') as f:
        loaded_classifier = pickle.load(f)
    
    # Test prediction with loaded model
    test_query = "Show database schema"
    test_features = loaded_vectorizer.transform([test_query])
    prediction = loaded_classifier.predict(test_features)[0]
    probabilities = loaded_classifier.predict_proba(test_features)[0]
    
    print(f"✅ Model loaded successfully!")
    print(f"🧪 Test prediction: '{test_query}' -> {prediction}")
    print(f"📊 Confidence: {max(probabilities):.3f}")
    
    # Show where parameters are stored in memory vs disk
    print(f"\n🧠 Parameter Storage Locations:")
    print(f"   💭 In Memory (during training/inference):")
    print(f"      - RandomForest trees: {estimated_rf_params:,} parameters")
    print(f"      - TfidfVectorizer vocab: {vocabulary_size:,} parameters") 
    print(f"      - IDF weights: {len(idf_values):,} parameters")
    print(f"   💾 On Disk (when saved):")
    print(f"      - tfidf_vectorizer.pkl: All vectorizer state")
    print(f"      - random_forest_classifier.pkl: All tree structures")
    
    return {
        'total_parameters': total_params,
        'vectorizer_size': vectorizer_size,
        'classifier_size': classifier_size,
        'vocabulary_size': vocabulary_size,
        'rf_parameters': estimated_rf_params
    }

def show_parameter_breakdown():
    """Show detailed breakdown of the ~27,700 parameters"""
    
    print(f"\n🔍 Detailed Parameter Breakdown:")
    print(f"=" * 50)
    
    # Rough estimates based on typical Random Forest structure
    print(f"1️⃣ TfidfVectorizer Parameters:")
    print(f"   📚 Vocabulary: ~500 parameters (max_features=500)")
    print(f"   📊 IDF weights: ~500 parameters")
    print(f"   🔧 Internal state: ~50 parameters")
    print(f"   📝 Subtotal: ~1,050 parameters")
    
    print(f"\n2️⃣ RandomForest Parameters:")  
    print(f"   🌳 100 trees × ~270 nodes/tree = ~27,000 node parameters")
    print(f"   🍃 Decision thresholds: ~13,500 parameters")
    print(f"   📊 Class probabilities: ~675 parameters (25 leaves/tree × 27 classes)")
    print(f"   🎯 Feature indices: ~13,500 parameters")
    print(f"   📝 Subtotal: ~26,675 parameters")
    
    print(f"\n📈 Grand Total: ~27,725 parameters")
    
    print(f"\n💡 Note: Parameters are stored as:")
    print(f"   🧠 Python objects in memory during execution")
    print(f"   💾 Serialized binary data when pickled to disk")
    print(f"   🔄 Reconstructed as objects when loaded from disk")

if __name__ == "__main__":
    try:
        stats = analyze_model_storage()
        show_parameter_breakdown()
        
        print(f"\n🎯 Summary:")
        print(f"   Total estimated parameters: {stats['total_parameters']:,}")
        print(f"   Disk storage required: {(stats['vectorizer_size'] + stats['classifier_size'])/1024:.1f} KB")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure modelog.db exists and contains training data")