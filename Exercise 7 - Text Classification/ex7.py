import numpy as np
import warnings
warnings.filterwarnings('ignore')

def program_1_basic_classification():
    """Program 1: Basic Text Classification using Naive Bayes"""
    print("\n" + "="*70)
    print(" "*15 + "PROGRAM 1: BASIC TEXT CLASSIFICATION")
    print("="*70)
    
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        
        # Training data
        texts = [
            "I love this movie",
            "This film was excellent",
            "I hate this movie",
            "This film was terrible",
            "Amazing acting and story",
            "Worst movie ever"
        ]
        
        labels = ["positive", "positive", "negative", "negative", "positive", "negative"]
        
        print("\nTraining Data:")
        for i, (text, label) in enumerate(zip(texts, labels), 1):
            print(f"  {i}. [{label:8}] {text}")
        
        # Build the Naive Bayes pipeline
        print("\n" + "-"*70)
        print("Building Naive Bayes pipeline...")
        model = Pipeline([
            ('vectorizer', CountVectorizer()),
            ('classifier', MultinomialNB())
        ])
        
        # Train the model
        model.fit(texts, labels)
        print("✓ Model trained successfully!")
        
        # Test data
        test_sentences = [
            "The movie was amazing",
            "I hated the film",
            "Excellent performance",
            "Terrible and boring"
        ]
        
        # Predict classes
        predictions = model.predict(test_sentences)
        probabilities = model.predict_proba(test_sentences)
        
        print("\n" + "-"*70)
        print("Test Results:")
        for sentence, label, proba in zip(test_sentences, predictions, probabilities):
            pos_prob = proba[model.classes_ == 'positive'][0] if 'positive' in model.classes_ else 0
            neg_prob = proba[model.classes_ == 'negative'][0] if 'negative' in model.classes_ else 0
            print(f"\nText: {sentence}")
            print(f"  Predicted: {label.upper()}")
            print(f"  Confidence: Positive={pos_prob:.2%}, Negative={neg_prob:.2%}")
        
    except ImportError:
        print("\n✗ scikit-learn not installed!")
        print("Install with: pip install scikit-learn")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def program_2_benchmark_classification():
    """Program 2: Probabilistic Classification on Benchmark Dataset"""
    print("\n" + "="*70)
    print(" "*10 + "PROGRAM 2: 20 NEWSGROUPS CLASSIFICATION")
    print("="*70)
    
    try:
        from sklearn.datasets import fetch_20newsgroups
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        
        print("\nLoading 20 Newsgroups dataset...")
        print("(This may take a while on first run...)")
        
        # Load benchmark dataset
        categories = ['rec.sport.baseball', 'sci.space', 'talk.politics.misc']
        train_data = fetch_20newsgroups(subset='train', categories=categories, 
                                       shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))
        test_data = fetch_20newsgroups(subset='test', categories=categories, 
                                      shuffle=True, random_state=42, remove=('headers', 'footers', 'quotes'))
        
        print(f"✓ Dataset loaded!")
        print(f"  Training samples: {len(train_data.data)}")
        print(f"  Test samples: {len(test_data.data)}")
        print(f"  Categories: {train_data.target_names}")
        
        # Build the classification pipeline
        print("\n" + "-"*70)
        print("Building TF-IDF + Naive Bayes pipeline...")
        model = Pipeline([
            ('vectorizer', TfidfVectorizer(stop_words='english', max_features=5000)),
            ('classifier', MultinomialNB())
        ])
        
        # Train the model
        print("Training model...")
        model.fit(train_data.data, train_data.target)
        print("✓ Model trained!")
        
        # Predict on test data
        print("\nEvaluating on test data...")
        predictions = model.predict(test_data.data)
        
        # Evaluate performance
        accuracy = accuracy_score(test_data.target, predictions)
        
        print("\n" + "-"*70)
        print("PERFORMANCE METRICS:")
        print("-"*70)
        print(f"Accuracy: {accuracy:.2%}")
        
        print("\nClassification Report:")
        print(classification_report(test_data.target, predictions,
                                   target_names=train_data.target_names))
        
        # Confusion Matrix
        cm = confusion_matrix(test_data.target, predictions)
        print("\nConfusion Matrix:")
        print(f"{'':20} {' '.join([f'{cat[:15]:>15}' for cat in train_data.target_names])}")
        for i, row in enumerate(cm):
            print(f"{train_data.target_names[i]:20} {' '.join([f'{val:>15}' for val in row])}")
        
        # Test with custom input
        sample_texts = [
            "The spacecraft was launched into orbit",
            "The baseball team won the championship",
            "Government policies are under debate"
        ]
        
        print("\n" + "-"*70)
        print("Custom Predictions:")
        sample_predictions = model.predict(sample_texts)
        sample_proba = model.predict_proba(sample_texts)
        
        for text, label_idx, proba in zip(sample_texts, sample_predictions, sample_proba):
            print(f"\nText: {text}")
            print(f"  Predicted: {train_data.target_names[label_idx]}")
            print(f"  Probabilities:")
            for i, cat in enumerate(train_data.target_names):
                print(f"    {cat:20}: {proba[i]:.2%}")
        
    except ImportError:
        print("\n✗ scikit-learn not installed!")
        print("Install with: pip install scikit-learn")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def problem_imdb_classification():
    """Problem: IMDb Movie Review Classification"""
    print("\n" + "="*70)
    print(" "*12 + "PROBLEM: IMDB MOVIE REVIEW CLASSIFICATION")
    print("="*70)
    
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import train_test_split
        
        print("\nNote: Using sample data for demonstration")
        print("For full IMDb dataset, use: keras.datasets.imdb or download from Kaggle")
        
        # Sample movie reviews (expanded)
        reviews = [
            "This movie was absolutely fantastic I loved every minute",
            "Terrible film waste of time and money",
            "Outstanding performance brilliant acting",
            "Boring and predictable worst movie ever",
            "Amazing storyline kept me on edge",
            "Horrible acting terrible script",
            "Best movie of the year must watch",
            "Awful experience would not recommend",
            "Incredible cinematography beautiful scenes",
            "Poorly executed disappointing results",
            "Exceptional direction masterpiece",
            "Unwatchable garbage complete disaster",
            "Captivating from start to finish",
            "Dull and uninspiring waste of talent",
            "Phenomenal cast perfect chemistry",
            "Atrocious plot holes everywhere",
            "Loved the soundtrack emotional journey",
            "Hated everything about this film",
            "Brilliant dialogue witty and smart",
            "Nonsensical story made no sense"
        ]
        
        labels = [
            1, 0, 1, 0, 1, 0, 1, 0, 1, 0,  # 1=positive, 0=negative
            1, 0, 1, 0, 1, 0, 1, 0, 1, 0
        ]
        
        print(f"\nDataset: {len(reviews)} reviews")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            reviews, labels, test_size=0.3, random_state=42
        )
        
        print(f"  Training samples: {len(X_train)}")
        print(f"  Test samples: {len(X_test)}")
        
        # Train multiple models
        models = {
            "Naive Bayes": MultinomialNB(),
            "Logistic Regression": LogisticRegression(max_iter=200),
            "Linear SVM": LinearSVC(max_iter=200)
        }
        
        print("\n" + "-"*70)
        print("Training and comparing models...")
        
        results = {}
        for name, classifier in models.items():
            pipeline = Pipeline([
                ('vectorizer', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
                ('classifier', classifier)
            ])
            
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            accuracy = accuracy_score(y_test, predictions)
            results[name] = (accuracy, pipeline)
            
            print(f"\n{name}:")
            print(f"  Accuracy: {accuracy:.2%}")
        
        # Use best model
        best_model_name = max(results, key=lambda x: results[x][0])
        best_model = results[best_model_name][1]
        
        print("\n" + "-"*70)
        print(f"Best Model: {best_model_name}")
        print(f"Accuracy: {results[best_model_name][0]:.2%}")
        
        # Test with custom reviews
        test_reviews = [
            "This was an amazing movie with great acting",
            "Waste of time terrible movie",
            "Absolutely loved it best film ever",
            "Boring and uninteresting"
        ]
        
        print("\n" + "-"*70)
        print("Custom Review Predictions:")
        
        for review in test_reviews:
            pred = best_model.predict([review])[0]
            sentiment = "POSITIVE" if pred == 1 else "NEGATIVE"
            print(f"\nReview: {review}")
            print(f"  Sentiment: {sentiment}")
        
    except ImportError:
        print("\n✗ scikit-learn not installed!")
        print("Install with: pip install scikit-learn")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def problem_sms_spam_classification():
    """Problem: SMS Spam Classification"""
    print("\n" + "="*70)
    print(" "*15 + "PROBLEM: SMS SPAM CLASSIFICATION")
    print("="*70)
    
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import train_test_split
        
        print("\nNote: Using sample SMS data for demonstration")
        print("For full dataset, download SMS Spam Collection from UCI ML Repository")
        
        # Sample SMS messages
        messages = [
            "Free entry in 2 a wkly comp to win FA Cup final tkts",
            "Hey how are you doing today",
            "WINNER!! You won $1000 cash prize! Call now!",
            "Can you pick up milk on your way home",
            "Congratulations! You've been selected for a free iPhone",
            "Meeting at 3pm dont forget",
            "URGENT! Your account will be closed. Click here now",
            "Thanks for your help yesterday",
            "Claim your prize now! Text WIN to 12345",
            "See you at dinner tonight",
            "You are eligible for a free loan! Apply now!",
            "Happy birthday! Hope you have a great day",
            "ALERT: Suspicious activity on your account",
            "Want to grab coffee this weekend",
            "Act now! Limited time offer expires today!",
            "Thanks for the birthday wishes",
            "Free ringtones! Send TONE to 87654",
            "Running a bit late be there soon",
            "You won! Claim your lottery winnings now",
            "Can we reschedule our meeting"
        ]
        
        # 1=spam, 0=ham (legitimate)
        labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
        
        print(f"\nDataset: {len(messages)} SMS messages")
        print(f"  Spam: {sum(labels)}")
        print(f"  Ham (legitimate): {len(labels) - sum(labels)}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            messages, labels, test_size=0.3, random_state=42
        )
        
        # Build pipeline
        print("\n" + "-"*70)
        print("Building TF-IDF + Naive Bayes pipeline...")
        
        model = Pipeline([
            ('vectorizer', TfidfVectorizer(stop_words='english', 
                                          ngram_range=(1, 2),
                                          max_features=1000)),
            ('classifier', MultinomialNB())
        ])
        
        # Train
        model.fit(X_train, y_train)
        print("✓ Model trained!")
        
        # Evaluate
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print("\n" + "-"*70)
        print("PERFORMANCE:")
        print(f"  Accuracy: {accuracy:.2%}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, predictions, 
                                   target_names=['Ham (Legitimate)', 'Spam']))
        
        # Test with custom messages
        test_messages = [
            "Congratulations! You won a free vacation!",
            "Hey what time is the meeting tomorrow",
            "URGENT: Your credit card has been blocked",
            "Thanks for helping me move last weekend"
        ]
        
        print("\n" + "-"*70)
        print("Custom SMS Predictions:")
        
        for msg in test_messages:
            pred = model.predict([msg])[0]
            proba = model.predict_proba([msg])[0]
            label = "SPAM" if pred == 1 else "HAM"
            confidence = max(proba)
            
            print(f"\nMessage: {msg}")
            print(f"  Classification: {label}")
            print(f"  Confidence: {confidence:.2%}")
        
        # Feature importance
        print("\n" + "-"*70)
        print("Top Spam Indicators (features):")
        
        vectorizer = model.named_steps['vectorizer']
        classifier = model.named_steps['classifier']
        
        feature_names = vectorizer.get_feature_names_out()
        
        # Get top features for spam class
        if hasattr(classifier, 'feature_log_prob_'):
            spam_idx = 1  # spam class
            top_spam_features = np.argsort(classifier.feature_log_prob_[spam_idx])[-10:]
            
            print("\nTop words associated with SPAM:")
            for idx in top_spam_features[::-1]:
                print(f"  • {feature_names[idx]}")
        
    except ImportError:
        print("\n✗ scikit-learn not installed!")
        print("Install with: pip install scikit-learn numpy")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def compare_classifiers():
    """Compare different text classification algorithms"""
    print("\n" + "="*70)
    print(" "*15 + "TEXT CLASSIFICATION ALGORITHMS")
    print("="*70)
    
    print("""
1. NAIVE BAYES (Multinomial)
   • Based on: Bayes' theorem with independence assumption
   • Pros: Fast, simple, works well with small datasets
   • Cons: Assumes feature independence (often violated)
   • Use case: Text classification, spam detection
   • Complexity: O(n*d) where n=samples, d=features

2. LOGISTIC REGRESSION
   • Based on: Linear model with logistic function
   • Pros: Probabilistic output, interpretable weights
   • Cons: Assumes linear relationship
   • Use case: Binary/multi-class classification
   • Complexity: O(n*d) training, O(d) prediction

3. SUPPORT VECTOR MACHINES (SVM)
   • Based on: Maximum margin hyperplane
   • Pros: Effective in high dimensions, robust
   • Cons: Slow with large datasets, sensitive to scaling
   • Use case: Text categorization, sentiment analysis
   • Complexity: O(n²*d) to O(n³*d) training

4. RANDOM FOREST
   • Based on: Ensemble of decision trees
   • Pros: Handles non-linear relationships, robust
   • Cons: Can overfit, less interpretable
   • Use case: Complex feature relationships
   • Complexity: O(n*log(n)*d*trees)

5. NEURAL NETWORKS (Deep Learning)
   • Based on: Layered neural architecture
   • Pros: Can learn complex patterns, state-of-the-art
   • Cons: Requires large data, computationally expensive
   • Use case: Complex NLP tasks, large datasets
   • Complexity: Depends on architecture

FEATURE EXTRACTION METHODS:
  • Bag of Words (BoW): Simple word count
  • TF-IDF: Term frequency-inverse document frequency
  • Word Embeddings: Dense vector representations
  • BERT embeddings: Contextualized representations
""")

def display_menu():
    """Display menu"""
    print("\n" + "="*70)
    print(" "*20 + "TEXT CLASSIFICATION MENU")
    print("="*70)
    print("1. Program 1: Basic Classification (Naive Bayes)")
    print("2. Program 2: 20 Newsgroups Benchmark")
    print("3. Problem: IMDb Movie Review Classification")
    print("4. Problem: SMS Spam Classification")
    print("5. Compare Classification Algorithms")
    print("0. Exit")
    print("="*70)

def main():
    """Main program"""
    print("\n" + "="*70)
    print(" "*18 + "TEXT CLASSIFICATION SUITE")
    print("="*70)
    
    print("\nThis program demonstrates:")
    print("  • Sentiment analysis (movie reviews)")
    print("  • Topic classification (newsgroups)")
    print("  • Spam detection (SMS)")
    print("  • Multiple ML algorithms")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (0-5): ").strip()
        
        if choice == '1':
            program_1_basic_classification()
        elif choice == '2':
            program_2_benchmark_classification()
        elif choice == '3':
            problem_imdb_classification()
        elif choice == '4':
            problem_sms_spam_classification()
        elif choice == '5':
            compare_classifiers()
        elif choice == '0':
            print("\n" + "="*70)
            print(" "*28 + "Goodbye!")
            print("="*70)
            break
        else:
            print("\n✗ Invalid choice! Please enter 0-5.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
