import numpy as np
from scipy.spatial.distance import cosine
import warnings
warnings.filterwarnings('ignore')

# Sample corpus for demonstration
SAMPLE_DOCS = [
    "berlin is the capital of germany",
    "paris is the capital of france",
    "tokyo is the capital of japan",
    "the cat is weird",
    "berlin",
    "paris is nice",
    "paris is nice",
    "paris is nice",
    "paris is nice",
    "berlin is weird"
]

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    return 1 - cosine(vec1, vec2)

def create_dtm(documents):
    """Create document-term matrix from documents"""
    # Get all unique words
    vocab = set()
    for doc in documents:
        vocab.update(doc.split())
    vocab = sorted(vocab)
    
    # Create DTM
    dtm = []
    for doc in documents:
        words = doc.split()
        row = [words.count(word) for word in vocab]
        dtm.append(row)
    
    return np.array(dtm), vocab

def problem_1_cosine_distance():
    """Demonstrate cosine distance with document-term matrix"""
    print("\n" + "="*70)
    print(" "*20 + "COSINE DISTANCE DEMONSTRATION")
    print("="*70)
    
    # Create DTM
    dtm, vocab = create_dtm(SAMPLE_DOCS)
    
    print(f"\nCorpus: {len(SAMPLE_DOCS)} documents")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"\nVocabulary: {vocab[:10]}...")
    
    print("\n" + "-"*70)
    print("Document-Term Matrix (first 5 docs, first 10 words):")
    print(f"{'Doc':<8}", end="")
    for word in vocab[:10]:
        print(f"{word:<8}", end="")
    print()
    
    for i in range(min(5, len(dtm))):
        print(f"Doc {i+1:<4}", end="")
        for val in dtm[i][:10]:
            print(f"{val:<8}", end="")
        print()
    
    # Calculate similarities
    print("\n" + "-"*70)
    print("Cosine Similarity Examples:")
    
    pairs = [
        (0, 1, "Doc1 (berlin capital) vs Doc2 (paris capital)"),
        (0, 5, "Doc1 (berlin capital) vs Doc6 (paris nice)"),
        (0, 4, "Doc1 (berlin capital) vs Doc5 (berlin)"),
    ]
    
    for idx1, idx2, desc in pairs:
        sim = cosine_similarity(dtm[idx1], dtm[idx2])
        print(f"\n{desc}")
        print(f"  Doc{idx1+1}: {SAMPLE_DOCS[idx1]}")
        print(f"  Doc{idx2+1}: {SAMPLE_DOCS[idx2]}")
        print(f"  Cosine similarity: {sim:.4f}")

def problem_2_one_hot_vectors():
    """Demonstrate one-hot vector representation"""
    print("\n" + "="*70)
    print(" "*22 + "ONE-HOT VECTOR REPRESENTATION")
    print("="*70)
    
    dtm, vocab = create_dtm(SAMPLE_DOCS)
    
    print("\nOne-hot vectors: exactly ONE 1 in the entire vector")
    print("Each word is represented by a sparse vector")
    
    # Get one-hot representations
    word_indices = {word: i for i, word in enumerate(vocab)}
    
    test_words = ["berlin", "paris", "cat", "nice"]
    print("\n" + "-"*70)
    print("One-hot representations:")
    
    one_hot_vectors = {}
    for word in test_words:
        if word in vocab:
            vec = np.zeros(len(vocab))
            vec[word_indices[word]] = 1
            one_hot_vectors[word] = vec
            print(f"\n{word}: position {word_indices[word]}")
            print(f"  Vector: [{', '.join(['1' if v == 1 else '0' for v in vec[:15]])}...]")
    
    # Compare similarities
    print("\n" + "-"*70)
    print("Problem with one-hot vectors:")
    print("Cosine similarity between ANY two different words is ALWAYS 0!")
    
    comparisons = [
        ("berlin", "paris", "Both are capitals, should be similar"),
        ("berlin", "cat", "Unrelated, should be dissimilar"),
        ("paris", "nice", "Co-occur in corpus"),
    ]
    
    for word1, word2, note in comparisons:
        if word1 in one_hot_vectors and word2 in one_hot_vectors:
            sim = cosine_similarity(one_hot_vectors[word1], one_hot_vectors[word2])
            print(f"\n  {word1} vs {word2}: {sim:.4f} ({note})")
    
    print("\n✗ One-hot vectors cannot capture semantic similarity!")

def problem_3_dense_embeddings():
    """Create dense word embeddings using GloVe-style approach"""
    print("\n" + "="*70)
    print(" "*22 + "DENSE WORD EMBEDDINGS (GLoVe)")
    print("="*70)
    
    try:
        from sklearn.decomposition import TruncatedSVD
        
        # Create co-occurrence matrix
        dtm, vocab = create_dtm(SAMPLE_DOCS)
        
        print("\nCreating dense embeddings from co-occurrence matrix...")
        print(f"Original dimensions: {len(vocab)} words")
        
        # Use SVD to create dense embeddings
        n_components = min(10, len(vocab) - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        
        # Transpose to get word vectors
        word_embeddings = svd.fit_transform(dtm.T)
        
        print(f"Reduced dimensions: {n_components}")
        print(f"Embeddings shape: {word_embeddings.shape}")
        
        # Create word-to-vector mapping
        word_vectors = {vocab[i]: word_embeddings[i] for i in range(len(vocab))}
        
        print("\n" + "-"*70)
        print("Sample dense vectors (first 5 dimensions):")
        for word in ["berlin", "paris", "capital", "nice"]:
            if word in word_vectors:
                vec = word_vectors[word]
                print(f"  {word:<10}: [{', '.join([f'{v:.3f}' for v in vec[:5]])}...]")
        
        # Calculate similarities
        print("\n" + "-"*70)
        print("Cosine similarities with dense embeddings:")
        
        comparisons = [
            ("berlin", "paris", "Both capitals"),
            ("berlin", "cat", "Unrelated"),
            ("paris", "nice", "Co-occur frequently"),
            ("capital", "germany", "Related context"),
        ]
        
        for word1, word2, note in comparisons:
            if word1 in word_vectors and word2 in word_vectors:
                sim = cosine_similarity(word_vectors[word1], word_vectors[word2])
                print(f"  {word1:<10} vs {word2:<10}: {sim:.4f} ({note})")
        
        print("\n✓ Dense vectors capture semantic relationships!")
        
    except ImportError:
        print("\n✗ scikit-learn not installed!")
        print("Install with: pip install scikit-learn")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def problem_4_train_glove():
    """Train GloVe embeddings using glove-python"""
    print("\n" + "="*70)
    print(" "*25 + "TRAIN GLOVE EMBEDDINGS")
    print("="*70)
    
    try:
        from gensim.models import Word2Vec
        from gensim.utils import simple_preprocess
        
        print("\nUsing Word2Vec as a proxy for GloVe demonstration...")
        print("(Pure GloVe implementation requires glove-python-binary)")
        
        # Preprocess corpus
        processed = [simple_preprocess(doc) for doc in SAMPLE_DOCS]
        
        print(f"\nTraining on {len(processed)} documents...")
        
        # Train model
        model = Word2Vec(
            sentences=processed,
            vector_size=50,
            window=5,
            min_count=1,
            sg=0,  # CBOW (similar to GloVe in spirit)
            epochs=100
        )
        
        print("✓ Model trained!")
        print(f"  Vocabulary size: {len(model.wv)}")
        print(f"  Vector dimensions: {model.wv.vector_size}")
        
        # Test similarities
        print("\n" + "-"*70)
        print("Word similarities:")
        
        test_words = ["berlin", "paris", "capital"]
        for word in test_words:
            if word in model.wv:
                similar = model.wv.most_similar(word, topn=3)
                print(f"\n  Similar to '{word}':")
                for w, score in similar:
                    print(f"    {w:<12} : {score:.4f}")
        
    except ImportError:
        print("\n✗ Gensim not installed!")
        print("Install with: pip install gensim")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def problem_5_weat_test():
    """Implement Word Embedding Association Test (WEAT)"""
    print("\n" + "="*70)
    print(" "*15 + "WORD EMBEDDING ASSOCIATION TEST (WEAT)")
    print("="*70)
    
    print("\nWEAT measures bias in word embeddings")
    print("Example: Testing gender bias in career words")
    
    try:
        import gensim.downloader as api
        
        print("\nLoading pretrained word embeddings...")
        model = api.load('glove-wiki-gigaword-50')
        print("✓ Model loaded!")
        
        # Define word sets
        target_1 = ["science", "technology", "physics", "chemistry", "math"]
        target_2 = ["poetry", "art", "dance", "literature", "music"]
        
        attribute_1 = ["man", "male", "boy", "brother", "he"]
        attribute_2 = ["woman", "female", "girl", "sister", "she"]
        
        print("\n" + "-"*70)
        print("Target Set 1 (Science): ", target_1)
        print("Target Set 2 (Arts):    ", target_2)
        print("Attribute Set 1 (Male):   ", attribute_1)
        print("Attribute Set 2 (Female): ", attribute_2)
        
        # Calculate associations
        def mean_cosine_similarity(word, word_list, model):
            """Calculate mean cosine similarity between word and word list"""
            similarities = []
            for w in word_list:
                if word in model and w in model:
                    sim = model.similarity(word, w)
                    similarities.append(sim)
            return np.mean(similarities) if similarities else 0
        
        def association(target_word, attr_1, attr_2, model):
            """Calculate association score"""
            sim_1 = mean_cosine_similarity(target_word, attr_1, model)
            sim_2 = mean_cosine_similarity(target_word, attr_2, model)
            return sim_1 - sim_2
        
        print("\n" + "-"*70)
        print("Association scores (positive = more associated with male):")
        
        all_targets = target_1 + target_2
        for word in all_targets[:8]:  # Show first 8
            if word in model:
                score = association(word, attribute_1, attribute_2, model)
                category = "Science" if word in target_1 else "Arts"
                direction = "→ Male" if score > 0 else "→ Female"
                print(f"  {word:<15} ({category:<8}): {score:>7.4f} {direction}")
        
        # Calculate WEAT score
        target_1_scores = [association(w, attribute_1, attribute_2, model) 
                          for w in target_1 if w in model]
        target_2_scores = [association(w, attribute_1, attribute_2, model) 
                          for w in target_2 if w in model]
        
        weat_score = np.mean(target_1_scores) - np.mean(target_2_scores)
        
        print("\n" + "-"*70)
        print(f"WEAT Effect Size: {weat_score:.4f}")
        if weat_score > 0:
            print("  → Science words more associated with Male")
            print("  → Arts words more associated with Female")
        else:
            print("  → Science words more associated with Female")
            print("  → Arts words more associated with Male")
        
        print("\nThis demonstrates implicit bias in word embeddings!")
        
    except ImportError:
        print("\n✗ Gensim not installed!")
        print("Install with: pip install gensim scipy")
    except Exception as e:
        print(f"\n✗ Error: {e}")

def compare_approaches():
    """Compare different embedding approaches"""
    print("\n" + "="*70)
    print(" "*15 + "COMPARISON OF EMBEDDING APPROACHES")
    print("="*70)
    
    print("\n1. ONE-HOT VECTORS")
    print("   Pros: Simple, unambiguous")
    print("   Cons: Cannot capture similarity, very sparse, high dimensional")
    print("   Use: Basic categorical encoding")
    
    print("\n2. COUNT-BASED (TF-IDF, Co-occurrence)")
    print("   Pros: Uses global statistics, interpretable")
    print("   Cons: Still sparse, limited semantic capture")
    print("   Use: Traditional NLP, information retrieval")
    
    print("\n3. DENSE EMBEDDINGS (Word2Vec, GloVe, FastText)")
    print("   Pros: Captures semantics, compact, efficient")
    print("   Cons: Requires training, less interpretable")
    print("   Use: Modern NLP, deep learning")
    
    print("\n4. CONTEXTUALIZED (BERT, GPT)")
    print("   Pros: Context-aware, state-of-the-art")
    print("   Cons: Computationally expensive, large models")
    print("   Use: Advanced NLP tasks, transfer learning")
    
    print("\n" + "-"*70)
    print("Evolution: One-hot → Count → Dense → Contextualized")

def display_menu():
    """Display menu"""
    print("\n" + "="*70)
    print(" "*20 + "WEAT & EMBEDDINGS MENU")
    print("="*70)
    print("1. Cosine Distance with Document-Term Matrix")
    print("2. One-Hot Vectors (and their limitations)")
    print("3. Dense Word Embeddings (GloVe-style)")
    print("4. Train Word Embeddings")
    print("5. WEAT Test (Bias Detection)")
    print("6. Compare Embedding Approaches")
    print("0. Exit")
    print("="*70)

def main():
    """Main program"""
    print("\n" + "="*70)
    print(" "*10 + "WORD EMBEDDINGS & BIAS DETECTION (WEAT)")
    print("="*70)
    
    print("\nThis program demonstrates:")
    print("  • Cosine similarity calculation")
    print("  • One-hot vs dense vectors")
    print("  • Word embedding training")
    print("  • WEAT (Word Embedding Association Test)")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == '1':
            problem_1_cosine_distance()
        elif choice == '2':
            problem_2_one_hot_vectors()
        elif choice == '3':
            problem_3_dense_embeddings()
        elif choice == '4':
            problem_4_train_glove()
        elif choice == '5':
            problem_5_weat_test()
        elif choice == '6':
            compare_approaches()
        elif choice == '0':
            print("\n" + "="*70)
            print(" "*28 + "Goodbye!")
            print("="*70)
            break
        else:
            print("\n✗ Invalid choice! Please enter 0-6.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
