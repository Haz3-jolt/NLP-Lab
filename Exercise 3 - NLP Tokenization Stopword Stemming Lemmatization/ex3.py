import re
import nltk
from collections import defaultdict, Counter

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except:
    pass

# Sample texts for different exercises
SAMPLE_TEXT = """
Visit our website at https://example.com or email us at contact@example.com. 
My phone number is 123-456-7890. The state-of-the-art technology is well-known. 
Dr. Smith and Mr. Johnson discussed the e.g. examples at 10:30 a.m. in New York City.
The project costs $1,500 and requires 25 hours of work.
"""

LONG_PARAGRAPH = """
Natural Language Processing is a subfield of linguistics computer science and artificial 
intelligence. It is concerned with the interactions between computers and human language. 
NLP has been around since the 1950s. Common NLP tasks include text classification sentiment 
analysis named entity recognition and machine translation. The field has grown rapidly in 
recent years with the development of large language models.
"""

def problem_1_tokenization():
    """1. Word tokenization with numbers, emails, URLs"""
    print("\n" + "="*60)
    print("PROBLEM 1: TOKENIZATION WITH SPECIAL CONTENT")
    print("="*60)
    
    text = "Contact: john.doe@example.com, visit https://example.com, call 9876543210"
    
    # Simple split (fails)
    simple_tokens = text.split()
    print(f"\nOriginal text: {text}")
    print(f"\n1. Simple split(): {simple_tokens}")
    print("   Issues: Punctuation attached, URLs/emails broken")
    
    # Better tokenization with regex
    pattern = r'\b\w+(?:[.-]\w+)*@\w+(?:[.-]\w+)*\.\w+|\bhttps?://\S+|\b\d+\b|\b\w+\b'
    regex_tokens = re.findall(pattern, text)
    print(f"\n2. Regex tokenization: {regex_tokens}")
    print("   ✓ Correctly handles emails, URLs, and numbers")
    
    # NLTK tokenization
    try:
        from nltk.tokenize import word_tokenize
        nltk_tokens = word_tokenize(text)
        print(f"\n3. NLTK tokenization: {nltk_tokens}")
    except:
        print("\n3. NLTK not available")

def problem_2_hyphenated_words():
    """2. Tokenize with hyphenated words"""
    print("\n" + "="*60)
    print("PROBLEM 2: HYPHENATED WORDS TOKENIZATION")
    print("="*60)
    
    text = "The state-of-the-art method is well-known and user-friendly"
    
    # Default regex (breaks hyphens)
    default_pattern = r'\b\w+\b'
    default_tokens = re.findall(default_pattern, text)
    print(f"\nOriginal: {text}")
    print(f"\n1. Default regex: {default_tokens}")
    print("   Issue: Hyphenated words split")
    
    # Modified regex (preserves hyphens)
    hyphen_pattern = r'\b\w+(?:-\w+)*\b'
    hyphen_tokens = re.findall(hyphen_pattern, text)
    print(f"\n2. Modified regex: {hyphen_tokens}")
    print("   ✓ Hyphenated words kept together")

def problem_3_sentence_tokenization():
    """3. Sentence tokenization with abbreviations"""
    print("\n" + "="*60)
    print("PROBLEM 3: SENTENCE TOKENIZATION WITH ABBREVIATIONS")
    print("="*60)
    
    text = "Dr. Smith met Mr. Johnson. They discussed e.g. neural networks. The meeting was at 10 a.m."
    
    print(f"\nOriginal: {text}")
    
    # Simple split (fails)
    simple_split = text.split('. ')
    print(f"\n1. Simple split on '. ': {simple_split}")
    print("   Issue: Splits at abbreviations")
    
    # NLTK sentence tokenizer
    try:
        from nltk.tokenize import sent_tokenize
        nltk_sentences = sent_tokenize(text)
        print(f"\n2. NLTK sent_tokenize: {nltk_sentences}")
        print("   ✓ Handles abbreviations correctly (trained on common patterns)")
    except:
        print("\n2. NLTK not available")

def problem_4_spacy_token_separation():
    """4. Separate tokens by type using spaCy"""
    print("\n" + "="*60)
    print("PROBLEM 4: TOKEN SEPARATION WITH SPACY")
    print("="*60)
    
    text = "The project123 costs $1,500! It requires 25 hours."
    
    print(f"\nOriginal: {text}")
    
    try:
        import spacy
        nlp = spacy.load('en_core_web_sm')
        doc = nlp(text)
        
        alphabetic = [token.text for token in doc if token.is_alpha]
        numeric = [token.text for token in doc if token.is_digit or token.like_num]
        punctuation = [token.text for token in doc if token.is_punct]
        
        print(f"\nAlphabetic tokens: {alphabetic}")
        print(f"Numeric tokens: {numeric}")
        print(f"Punctuation: {punctuation}")
    except Exception as e:
        print(f"\nspaCy error: {e}")
        print("Install with: python -m spacy download en_core_web_sm")

def problem_5_bert_tokenization():
    """5. BERT tokenizer with rare words"""
    print("\n" + "="*60)
    print("PROBLEM 5: BERT TOKENIZATION (SUBWORD)")
    print("="*60)
    
    text = "The biotechnological and nanotechnology advances are groundbreaking"
    
    print(f"\nOriginal: {text}")
    
    try:
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        
        tokens = tokenizer.tokenize(text)
        print(f"\nBERT tokens: {tokens}")
        print("\nSubword tokens (##):")
        for token in tokens:
            if token.startswith('##'):
                print(f"  {token} - continuation of previous word")
    except Exception as e:
        print(f"\nTransformers not available: {e}")
        print("Install with: pip install transformers")

def problem_6_stopword_removal():
    """6. Stopword removal statistics"""
    print("\n" + "="*60)
    print("PROBLEM 6: STOPWORD REMOVAL ANALYSIS")
    print("="*60)
    
    text = LONG_PARAGRAPH
    
    try:
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        
        tokens = word_tokenize(text.lower())
        tokens = [t for t in tokens if t.isalpha()]
        
        stop_words = set(stopwords.words('english'))
        filtered = [t for t in tokens if t not in stop_words]
        
        original_count = len(tokens)
        filtered_count = len(filtered)
        reduction = ((original_count - filtered_count) / original_count) * 100
        
        print(f"\nOriginal tokens: {original_count}")
        print(f"After stopword removal: {filtered_count}")
        print(f"Tokens removed: {original_count - filtered_count}")
        print(f"Reduction: {reduction:.2f}%")
        print(f"\nFirst 15 tokens after removal: {filtered[:15]}")
    except Exception as e:
        print(f"\nError: {e}")

def problem_7_spacy_cleaning():
    """7. spaCy stopword and punctuation removal"""
    print("\n" + "="*60)
    print("PROBLEM 7: SPACY STOPWORD/PUNCTUATION REMOVAL")
    print("="*60)
    
    text = "This is a sample text, with punctuation! It has stopwords and symbols."
    
    print(f"\nOriginal: {text}")
    
    try:
        import spacy
        nlp = spacy.load('en_core_web_sm')
        doc = nlp(text)
        
        cleaned = [token.text for token in doc if not token.is_stop and not token.is_punct and token.text.strip()]
        reconstructed = ' '.join(cleaned)
        
        print(f"\nCleaned sentence: {reconstructed}")
    except Exception as e:
        print(f"\nspaCy error: {e}")

def problem_8_custom_stemmer():
    """8. Rule-based stemmer with minimum length"""
    print("\n" + "="*60)
    print("PROBLEM 8: CUSTOM STEMMER WITH MIN LENGTH")
    print("="*60)
    
    def custom_stem(word, min_length=3):
        """Remove suffix only if result >= min_length"""
        suffixes = ['ing', 'ed', 'ly', 'es', 's', 'er', 'est']
        for suffix in suffixes:
            if word.endswith(suffix):
                stem = word[:-len(suffix)]
                if len(stem) >= min_length:
                    return stem
        return word
    
    test_words = ['running', 'cats', 'is', 'as', 'played', 'beautiful', 'cars']
    
    print("\nWord -> Stem (min_length=3)")
    for word in test_words:
        stemmed = custom_stem(word)
        status = "✓" if stemmed != word else "✗"
        print(f"  {status} {word:12} -> {stemmed}")

def problem_9_porter_vs_snowball():
    """9. Compare Porter and Snowball stemmers"""
    print("\n" + "="*60)
    print("PROBLEM 9: PORTER VS SNOWBALL STEMMER")
    print("="*60)
    
    try:
        from nltk.stem import PorterStemmer, SnowballStemmer
        
        porter = PorterStemmer()
        snowball = SnowballStemmer('english')
        
        words = ['classification', 'classifier', 'classify', 'computing', 
                 'computational', 'organization', 'organized']
        
        print(f"\n{'Word':<18} {'Porter':<15} {'Snowball':<15}")
        print("-" * 50)
        for word in words:
            p = porter.stem(word)
            s = snowball.stem(word)
            diff = " ←" if p != s else ""
            print(f"{word:<18} {p:<15} {s:<15} {diff}")
        
        print("\nObservation: Snowball often produces more aggressive stemming")
    except Exception as e:
        print(f"\nError: {e}")

def problem_10_multilingual_stemming():
    """10. Stemming on mixed-language words"""
    print("\n" + "="*60)
    print("PROBLEM 10: MULTILINGUAL STEMMING LIMITATIONS")
    print("="*60)
    
    try:
        from nltk.stem import PorterStemmer
        
        porter = PorterStemmer()
        
        mixed_words = ['running', 'française', 'computers', 'schön', 
                       'programming', 'español', 'beautiful']
        
        print("\nEnglish stemmer on mixed languages:")
        print(f"{'Word':<15} {'Stemmed':<15} {'Issue'}")
        print("-" * 50)
        for word in mixed_words:
            stemmed = porter.stem(word)
            is_english = word.isascii() and all(c in 'abcdefghijklmnopqrstuvwxyz' for c in word.lower())
            issue = "✓ Works" if is_english else "✗ Non-English"
            print(f"{word:<15} {stemmed:<15} {issue}")
        
        print("\nLimitation: English stemmers fail on non-English words")
    except Exception as e:
        print(f"\nError: {e}")

def problem_12_lemmatization_analysis():
    """12. Lemmatization unchanged word count"""
    print("\n" + "="*60)
    print("PROBLEM 12: LEMMATIZATION ANALYSIS")
    print("="*60)
    
    try:
        from nltk.stem import WordNetLemmatizer
        from nltk.tokenize import word_tokenize
        
        lemmatizer = WordNetLemmatizer()
        text = LONG_PARAGRAPH
        
        tokens = word_tokenize(text.lower())
        tokens = [t for t in tokens if t.isalpha()]
        
        unchanged = 0
        changed = []
        
        for token in tokens:
            lemma = lemmatizer.lemmatize(token)
            if lemma == token:
                unchanged += 1
            else:
                changed.append(f"{token} -> {lemma}")
        
        print(f"\nTotal tokens: {len(tokens)}")
        print(f"Unchanged: {unchanged} ({unchanged/len(tokens)*100:.1f}%)")
        print(f"Changed: {len(changed)}")
        print(f"\nChanged examples: {changed[:10]}")
    except Exception as e:
        print(f"\nError: {e}")

def problem_13_pos_based_lemmatization():
    """13. POS-based vs regular lemmatization"""
    print("\n" + "="*60)
    print("PROBLEM 13: POS-BASED LEMMATIZATION")
    print("="*60)
    
    try:
        from nltk.stem import WordNetLemmatizer
        from nltk import pos_tag, word_tokenize
        from nltk.corpus import wordnet
        
        def get_wordnet_pos(tag):
            """Convert POS tag to WordNet format"""
            if tag.startswith('J'):
                return wordnet.ADJ
            elif tag.startswith('V'):
                return wordnet.VERB
            elif tag.startswith('N'):
                return wordnet.NOUN
            elif tag.startswith('R'):
                return wordnet.ADV
            else:
                return wordnet.NOUN
        
        lemmatizer = WordNetLemmatizer()
        sentence = "The running dogs were better at catching flying birds"
        
        tokens = word_tokenize(sentence)
        pos_tags = pos_tag(tokens)
        
        print(f"\nSentence: {sentence}\n")
        print(f"{'Word':<12} {'POS':<8} {'Without POS':<15} {'With POS':<15}")
        print("-" * 55)
        
        for word, pos in pos_tags:
            if word.isalpha():
                without_pos = lemmatizer.lemmatize(word.lower())
                with_pos = lemmatizer.lemmatize(word.lower(), get_wordnet_pos(pos))
                diff = " ←" if without_pos != with_pos else ""
                print(f"{word:<12} {pos:<8} {without_pos:<15} {with_pos:<15} {diff}")
    except Exception as e:
        print(f"\nError: {e}")

def problem_14_spacy_lemma_grouping():
    """14. Group words by lemmas using spaCy"""
    print("\n" + "="*60)
    print("PROBLEM 14: SPACY LEMMA GROUPING")
    print("="*60)
    
    try:
        import spacy
        nlp = spacy.load('en_core_web_sm')
        
        text = "running runs ran runner goes going went gone playing played plays"
        doc = nlp(text)
        
        lemma_groups = defaultdict(list)
        for token in doc:
            lemma_groups[token.lemma_].append(token.text)
        
        print("\nLemma groups:")
        for lemma, words in sorted(lemma_groups.items()):
            print(f"  {lemma}: {', '.join(set(words))}")
    except Exception as e:
        print(f"\nspaCy error: {e}")

def problem_15_pipeline():
    """15. Complete NLP pipeline"""
    print("\n" + "="*60)
    print("PROBLEM 15: COMPLETE NLP PIPELINE")
    print("="*60)
    
    text = "The researchers are studying advanced AI systems! This is exciting."
    
    print(f"\nOriginal text:\n{text}")
    
    try:
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        
        # Stage 1: Tokenization
        tokens = word_tokenize(text.lower())
        print(f"\nStage 1 - Tokenization:\n{tokens}")
        
        # Stage 2: Stopword removal
        stop_words = set(stopwords.words('english'))
        filtered = [t for t in tokens if t.isalpha() and t not in stop_words]
        print(f"\nStage 2 - Stopword removal:\n{filtered}")
        
        # Stage 3: Lemmatization
        lemmatizer = WordNetLemmatizer()
        lemmatized = [lemmatizer.lemmatize(t) for t in filtered]
        print(f"\nStage 3 - Lemmatization:\n{lemmatized}")
        
    except Exception as e:
        print(f"\nError: {e}")

def display_menu():
    """Display menu"""
    print("\n" + "="*60)
    print(" "*10 + "NLP TOKENIZATION & PROCESSING MENU")
    print("="*60)
    print("1.  Tokenization with emails/URLs/numbers")
    print("2.  Hyphenated words tokenization")
    print("3.  Sentence tokenization with abbreviations")
    print("4.  spaCy token separation (alpha/numeric/punct)")
    print("5.  BERT subword tokenization")
    print("6.  Stopword removal analysis")
    print("7.  spaCy cleaning and reconstruction")
    print("8.  Custom stemmer with min length")
    print("9.  Porter vs Snowball stemmer")
    print("10. Multilingual stemming limitations")
    print("12. Lemmatization unchanged analysis")
    print("13. POS-based lemmatization")
    print("14. spaCy lemma grouping")
    print("15. Complete NLP pipeline")
    print("0.  Exit")
    print("="*60)

def main():
    """Main program"""
    print("\n" + "="*60)
    print(" "*8 + "NLP TOKENIZATION, STEMMING & LEMMATIZATION")
    print("="*60)
    
    while True:
        display_menu()
        choice = input("\nEnter your choice: ").strip()
        
        if choice == '1':
            problem_1_tokenization()
        elif choice == '2':
            problem_2_hyphenated_words()
        elif choice == '3':
            problem_3_sentence_tokenization()
        elif choice == '4':
            problem_4_spacy_token_separation()
        elif choice == '5':
            problem_5_bert_tokenization()
        elif choice == '6':
            problem_6_stopword_removal()
        elif choice == '7':
            problem_7_spacy_cleaning()
        elif choice == '8':
            problem_8_custom_stemmer()
        elif choice == '9':
            problem_9_porter_vs_snowball()
        elif choice == '10':
            problem_10_multilingual_stemming()
        elif choice == '12':
            problem_12_lemmatization_analysis()
        elif choice == '13':
            problem_13_pos_based_lemmatization()
        elif choice == '14':
            problem_14_spacy_lemma_grouping()
        elif choice == '15':
            problem_15_pipeline()
        elif choice == '0':
            print("\n" + "="*60)
            print(" "*23 + "Goodbye!")
            print("="*60)
            break
        else:
            print("\n✗ Invalid choice!")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
