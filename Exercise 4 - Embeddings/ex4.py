import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Sample corpus for training
AI_CORPUS = [
    "artificial intelligence and machine learning are transforming technology",
    "neural networks are fundamental to deep learning systems",
    "natural language processing enables computers to understand human language",
    "computer vision allows machines to interpret visual information",
    "machine learning algorithms learn patterns from data",
    "deep learning models require large amounts of training data",
    "artificial neural networks mimic biological neural networks",
    "supervised learning uses labeled data for training",
    "unsupervised learning finds patterns in unlabeled data",
    "reinforcement learning agents learn through trial and error"
]

def problem_1_word2vec():
    """Problem 1: Word2Vec Semantic Similarity"""
    print("\n" + "="*70)
    print(" "*15 + "PROBLEM 1: WORD2VEC SEMANTIC SIMILARITY")
    print("="*70)
    
    try:
        from gensim.models import Word2Vec
        from gensim.utils import simple_preprocess
        
        # Preprocess corpus
        processed_corpus = [simple_preprocess(doc) for doc in AI_CORPUS]
        
        print("\nTraining Word2Vec model (Skip-Gram)...")
        print(f"Corpus size: {len(processed_corpus)} documents")
        
        # Train Word2Vec model with Skip-Gram
        model = Word2Vec(
            sentences=processed_corpus,
            vector_size=100,
            window=5,
            min_count=1,
            workers=4,
            sg=1,  # Skip-Gram (sg=1), CBOW (sg=0)
            epochs=100
        )
        
        print("✓ Model trained successfully!")
        
        # Test word
        test_word = "learning"
        if test_word in model.wv:
            vector = model.wv[test_word]
            print(f"\nVector representation of '{test_word}':")
            print(f"  Dimension: {len(vector)}")
            print(f"  First 10 values: {vector[:10]}")
            
            # Find similar words
            similar_words = model.wv.most_similar(test_word, topn=5)
            print(f"\nTop 5 most similar words to '{test_word}':")
            for word, similarity in similar_words:
                print(f"  {word:<15} similarity: {similarity:.4f}")
        else:
            print(f"\n'{test_word}' not in vocabulary")
        
        # Additional analysis
        print("\n" + "-"*70)
        print("Vocabulary Analysis:")
        print(f"  Total unique words: {len(model.wv)}")
        print(f"  Sample words: {list(model.wv.index_to_key)[:10]}")
        
        # Test more words
        test_words = ["machine", "neural", "data", "learning"]
        print("\nSemantic similarity tests:")
        for word in test_words:
            if word in model.wv:
                similar = model.wv.most_similar(word, topn=3)
                print(f"  {word}: {[w for w, _ in similar]}")
        
    except ImportError:
        print("\n✗ Gensim not installed!")
        print("Install with: pip install gensim")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def problem_2_glove():
    """Problem 2: Using Pretrained GloVe Embeddings"""
    print("\n" + "="*70)
    print(" "*15 + "PROBLEM 2: PRETRAINED GLOVE EMBEDDINGS")
    print("="*70)
    
    try:
        import gensim.downloader as api
        from scipy.spatial.distance import cosine
        
        print("\nLoading pretrained GloVe embeddings...")
        print("(This may take a while on first run...)")
        
        # Load pretrained GloVe embeddings
        glove_model = api.load('glove-wiki-gigaword-50')
        
        print("✓ GloVe model loaded successfully!")
        print(f"  Vocabulary size: {len(glove_model)}")
        print(f"  Vector dimension: {glove_model.vector_size}")
        
        # Test words
        test_words = ["learning", "education", "knowledge"]
        
        print("\nWord vectors:")
        for word in test_words:
            if word in glove_model:
                vector = glove_model[word]
                print(f"  {word}: shape={vector.shape}, sample={vector[:5]}")
        
        # Compute pairwise similarities
        print("\nCosine similarity between word pairs:")
        word_pairs = [
            ("learning", "education"),
            ("learning", "knowledge"),
            ("education", "knowledge"),
            ("learning", "computer"),
            ("education", "computer")
        ]
        
        for word1, word2 in word_pairs:
            if word1 in glove_model and word2 in glove_model:
                similarity = glove_model.similarity(word1, word2)
                print(f"  {word1:<12} <-> {word2:<12} : {similarity:.4f}")
        
        # Find similar words
        print("\nMost similar words:")
        for word in test_words:
            if word in glove_model:
                similar = glove_model.most_similar(word, topn=5)
                print(f"\n  {word}:")
                for w, sim in similar:
                    print(f"    {w:<15} : {sim:.4f}")
        
        # Word analogies
        print("\n" + "-"*70)
        print("Word Analogies (king - man + woman ≈ queen):")
        try:
            result = glove_model.most_similar(
                positive=['king', 'woman'],
                negative=['man'],
                topn=3
            )
            for word, score in result:
                print(f"  {word}: {score:.4f}")
        except:
            print("  Analogy test failed")
        
    except ImportError:
        print("\n✗ Gensim not installed!")
        print("Install with: pip install gensim")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def problem_3_fasttext():
    """Problem 3: FastText and Out-of-Vocabulary Words"""
    print("\n" + "="*70)
    print(" "*10 + "PROBLEM 3: FASTTEXT AND OUT-OF-VOCABULARY WORDS")
    print("="*70)
    
    try:
        from gensim.models import FastText
        from gensim.utils import simple_preprocess
        
        # Preprocess corpus
        processed_corpus = [simple_preprocess(doc) for doc in AI_CORPUS]
        
        print("\nTraining FastText model...")
        print(f"Corpus size: {len(processed_corpus)} documents")
        
        # Train FastText model
        fasttext_model = FastText(
            sentences=processed_corpus,
            vector_size=100,
            window=5,
            min_count=1,
            workers=4,
            sg=1,  # Skip-gram
            epochs=100
        )
        
        print("✓ FastText model trained successfully!")
        
        # Test with seen words
        seen_words = ["learning", "neural", "data"]
        print("\n" + "-"*70)
        print("Embeddings for SEEN words:")
        for word in seen_words:
            if word in fasttext_model.wv:
                vector = fasttext_model.wv[word]
                print(f"  {word:<15} : vector shape = {vector.shape}")
                similar = fasttext_model.wv.most_similar(word, topn=3)
                print(f"    Similar: {[w for w, _ in similar]}")
        
        # Test with unseen/OOV words
        unseen_words = ["neuralnetwork", "machinelearning", "deeplearn", "artificialintel"]
        print("\n" + "-"*70)
        print("Embeddings for UNSEEN words (Out-of-Vocabulary):")
        print("FastText can generate vectors for OOV words using character n-grams!")
        
        for word in unseen_words:
            vector = fasttext_model.wv[word]  # FastText can handle OOV!
            print(f"\n  {word:<20} : vector shape = {vector.shape}")
            print(f"    ✓ Vector generated successfully!")
            print(f"    Sample values: {vector[:5]}")
        
        # Compare with Word2Vec
        print("\n" + "-"*70)
        print("Comparison: FastText vs Word2Vec on OOV words")
        print("\nFastText:")
        print("  ✓ Uses character n-grams (subword information)")
        print("  ✓ Can generate vectors for unseen words")
        print("  ✓ Useful for morphologically rich languages")
        print("\nWord2Vec:")
        print("  ✗ Cannot handle OOV words")
        print("  ✗ Only works with words seen during training")
        
        # Demonstrate character n-grams
        print("\n" + "-"*70)
        print("Character n-gram demonstration:")
        test_word = "learning"
        if test_word in fasttext_model.wv:
            print(f"\nWord: '{test_word}'")
            print(f"Character 3-grams: {['<le', 'lea', 'ear', 'arn', 'rni', 'nin', 'ing', 'ng>']}")
            print("FastText uses these n-grams to build word representations")
        
    except ImportError:
        print("\n✗ Gensim not installed!")
        print("Install with: pip install gensim")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def compare_all_embeddings():
    """Compare Word2Vec, GloVe, and FastText"""
    print("\n" + "="*70)
    print(" "*15 + "COMPARISON: WORD2VEC vs GLOVE vs FASTTEXT")
    print("="*70)
    
    print("\n" + "-"*70)
    print("WORD2VEC:")
    print("  • Training: Predictive (Skip-gram or CBOW)")
    print("  • Context: Uses sliding window")
    print("  • OOV: Cannot handle unseen words")
    print("  • Speed: Fast training")
    print("  • Use case: General word embeddings")
    
    print("\n" + "-"*70)
    print("GLOVE (Global Vectors):")
    print("  • Training: Count-based (co-occurrence matrix)")
    print("  • Context: Global corpus statistics")
    print("  • OOV: Cannot handle unseen words")
    print("  • Speed: Slower training, but pretrained available")
    print("  • Use case: Leverages global word statistics")
    
    print("\n" + "-"*70)
    print("FASTTEXT:")
    print("  • Training: Predictive (like Word2Vec)")
    print("  • Context: Uses character n-grams")
    print("  • OOV: ✓ Can handle unseen words!")
    print("  • Speed: Similar to Word2Vec")
    print("  • Use case: Morphologically rich languages, rare words")
    
    print("\n" + "-"*70)
    print("Key Differences:")
    print("  1. OOV Handling: Only FastText can generate vectors for unseen words")
    print("  2. Training Method: Word2Vec/FastText (predictive), GloVe (count-based)")
    print("  3. Context Window: Word2Vec/FastText (local), GloVe (global)")
    print("  4. Subword Info: Only FastText uses character n-grams")

def visualize_embeddings():
    """Visualize word embeddings in 2D"""
    print("\n" + "="*70)
    print(" "*20 + "EMBEDDING VISUALIZATION")
    print("="*70)
    
    try:
        from gensim.models import Word2Vec
        from gensim.utils import simple_preprocess
        from sklearn.decomposition import PCA
        import matplotlib.pyplot as plt
        
        # Train model
        processed_corpus = [simple_preprocess(doc) for doc in AI_CORPUS]
        model = Word2Vec(sentences=processed_corpus, vector_size=100, 
                        window=5, min_count=1, sg=1, epochs=100)
        
        # Get word vectors
        words = list(model.wv.index_to_key)[:20]  # Top 20 words
        vectors = [model.wv[word] for word in words]
        
        # Reduce to 2D using PCA
        pca = PCA(n_components=2)
        vectors_2d = pca.fit_transform(vectors)
        
        # Plot
        plt.figure(figsize=(12, 8))
        plt.scatter(vectors_2d[:, 0], vectors_2d[:, 1], alpha=0.5)
        
        for i, word in enumerate(words):
            plt.annotate(word, xy=(vectors_2d[i, 0], vectors_2d[i, 1]))
        
        plt.title('Word Embeddings Visualization (PCA 2D)', fontsize=14)
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save plot
        filename = 'word_embeddings_visualization.png'
        plt.savefig(filename)
        print(f"\n✓ Visualization saved to: {filename}")
        print("\nClose the plot window to continue...")
        plt.show()
        
    except ImportError as e:
        print(f"\n✗ Missing library: {e}")
        print("Install with: pip install matplotlib scikit-learn")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def display_menu():
    """Display menu"""
    print("\n" + "="*70)
    print(" "*20 + "WORD EMBEDDINGS MENU")
    print("="*70)
    print("1. Problem 1: Word2Vec Semantic Similarity")
    print("2. Problem 2: Pretrained GloVe Embeddings")
    print("3. Problem 3: FastText and OOV Words")
    print("4. Compare All Embeddings (Word2Vec, GloVe, FastText)")
    print("5. Visualize Embeddings (2D plot)")
    print("0. Exit")
    print("="*70)

def main():
    """Main program"""
    print("\n" + "="*70)
    print(" "*18 + "WORD EMBEDDINGS EXPLORATION")
    print(" "*15 + "(Word2Vec, GloVe, FastText)")
    print("="*70)
    
    print("\nSample AI Corpus:")
    for i, doc in enumerate(AI_CORPUS[:3], 1):
        print(f"  {i}. {doc}")
    print(f"  ... and {len(AI_CORPUS) - 3} more documents")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (0-5): ").strip()
        
        if choice == '1':
            problem_1_word2vec()
        elif choice == '2':
            problem_2_glove()
        elif choice == '3':
            problem_3_fasttext()
        elif choice == '4':
            compare_all_embeddings()
        elif choice == '5':
            visualize_embeddings()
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
