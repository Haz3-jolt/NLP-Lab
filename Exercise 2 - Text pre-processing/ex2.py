import re
import string
from collections import Counter
import nltk

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('maxent_ne_chunker', quiet=True)
    nltk.download('words', quiet=True)
except:
    pass

# Sample paragraph for processing
SAMPLE_TEXT = """
Natural Language Processing is a subfield of linguistics, computer science, and artificial 
intelligence concerned with the interactions between computers and human language. 
It has been around since the 1950s. NLP tasks include text classification, sentiment 
analysis, named entity recognition, and machine translation. In 2023, large language 
models like GPT-3 and GPT-4 have revolutionized the field. Contact us at nlp@example.com 
or visit https://nlp.stanford.edu for more information. The dataset contains 10000 samples 
and 25 features. Phone: 9876543210.
"""

# Common stopwords (without NLTK)
COMMON_STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
    'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'will', 'with'
}

# Simple stemming rules
STEM_RULES = [
    ('sses', 'ss'), ('ies', 'i'), ('ss', 'ss'), ('s', ''),
    ('ational', 'ate'), ('tional', 'tion'), ('enci', 'ence'),
    ('anci', 'ance'), ('izer', 'ize'), ('ation', 'ate'),
    ('ator', 'ate'), ('alism', 'al'), ('iveness', 'ive'),
    ('fulness', 'ful'), ('ousness', 'ous'), ('ing', ''),
    ('ed', ''), ('er', ''), ('ly', '')
]

def remove_stopwords_manual(text):
    """1a. Remove stopwords without NLTK"""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    filtered_words = [word for word in words if word not in COMMON_STOPWORDS]
    return filtered_words

def remove_punctuation(text):
    """1b. Remove all punctuations"""
    return text.translate(str.maketrans('', '', string.punctuation))

def simple_stem(word):
    """Simple stemming implementation"""
    for suffix, replacement in STEM_RULES:
        if word.endswith(suffix) and len(word) - len(suffix) + len(replacement) >= 3:
            return word[:-len(suffix)] + replacement
    return word

def stem_text(text):
    """1c. Perform stemming"""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    stemmed = [simple_stem(word) for word in words]
    return stemmed

def lemmatize_manual(word):
    """Simple lemmatization rules"""
    lemma_dict = {
        'running': 'run', 'ran': 'run', 'runs': 'run',
        'better': 'good', 'best': 'good',
        'computers': 'computer', 'languages': 'language',
        'models': 'model', 'samples': 'sample', 'features': 'feature'
    }
    return lemma_dict.get(word.lower(), word.lower())

def lemmatize_text(text):
    """1d. Perform lemmatization"""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    lemmatized = [lemmatize_manual(word) for word in words]
    return lemmatized

def count_words_unique(text):
    """1e. Count total and unique words"""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    return len(words), len(set(words))

def most_frequent_word(text):
    """1f. Find most frequent word"""
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    word_counts = Counter(words)
    return word_counts.most_common(5)

def analyze_number_context(text):
    """1g. Analyze words before and after numbers"""
    # Find patterns: word-number and number-word
    before_pattern = r'([a-zA-Z]+)\s+(\d+)'
    after_pattern = r'(\d+)\s+([a-zA-Z]+)'
    
    words_before = re.findall(before_pattern, text)
    words_after = re.findall(after_pattern, text)
    
    before_words = [w[0].lower() for w in words_before]
    after_words = [w[1].lower() for w in words_after]
    
    return Counter(before_words), Counter(after_words)

def pos_tagging_ner(text):
    """1h. POS tagging and NER"""
    try:
        from nltk import pos_tag, ne_chunk
        from nltk.tokenize import word_tokenize
        
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        named_entities = ne_chunk(pos_tags)
        
        return pos_tags, named_entities
    except Exception as e:
        return f"Error: {e}", None

def nltk_stopword_removal(text):
    """2. Use NLTK for stopword removal"""
    try:
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        
        stop_words = set(stopwords.words('english'))
        words = word_tokenize(text.lower())
        filtered = [w for w in words if w.isalpha() and w not in stop_words]
        
        if filtered:
            most_common = Counter(filtered).most_common(1)
            return filtered, most_common[0] if most_common else None
        return filtered, None
    except Exception as e:
        return f"Error: {e}", None

def spacy_processing(text):
    """Process with spaCy"""
    try:
        import spacy
        nlp = spacy.load('en_core_web_sm')
        doc = nlp(text.lower())
        
        filtered = [token.text for token in doc if not token.is_stop and token.is_alpha]
        most_common = Counter(filtered).most_common(1)
        return filtered, most_common[0] if most_common else None
    except Exception as e:
        return f"Error: spaCy not installed or model not found. Install with: python -m spacy download en_core_web_sm", None

def levenshtein_distance(s1, s2):
    """3. Calculate Levenshtein distance (edit distance)"""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]

def show_operations(s1, s2):
    """Show the operations needed to transform s1 to s2"""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    
    # Backtrack to find operations
    operations = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and s1[i-1] == s2[j-1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            operations.append(f"Replace '{s1[i-1]}' with '{s2[j-1]}' at position {i}")
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            operations.append(f"Insert '{s2[j-1]}' at position {i+1}")
            j -= 1
        else:
            operations.append(f"Delete '{s1[i-1]}' at position {i}")
            i -= 1
    
    return operations[::-1]

def display_menu():
    """Display menu"""
    print("\n" + "="*60)
    print(" "*15 + "TEXT PRE-PROCESSING MENU")
    print("="*60)
    print("1.  Remove stopwords (manual)")
    print("2.  Remove punctuation")
    print("3.  Perform stemming")
    print("4.  Perform lemmatization")
    print("5.  Count words and unique words")
    print("6.  Most frequent words")
    print("7.  Analyze words around numbers")
    print("8.  POS tagging and NER")
    print("9.  NLTK stopword removal")
    print("10. spaCy processing")
    print("11. Calculate edit distance (HONDA → HYUNDAI)")
    print("12. Show all preprocessing results")
    print("0.  Exit")
    print("="*60)

def main():
    """Main program"""
    print("\n" + "="*60)
    print(" "*10 + "TEXT PRE-PROCESSING WITH NLP")
    print("="*60)
    
    text = SAMPLE_TEXT
    
    print(f"\nSample text loaded ({len(text)} characters)")
    print(f"\nText preview:\n{text[:200]}...\n")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (0-12): ").strip()
        
        if choice == '1':
            print("\n" + "="*60)
            print("STOPWORD REMOVAL (MANUAL)")
            print("="*60)
            filtered = remove_stopwords_manual(text)
            print(f"\nFiltered words: {filtered[:20]}...")
            print(f"Total: {len(filtered)} words")
            
        elif choice == '2':
            print("\n" + "="*60)
            print("PUNCTUATION REMOVAL")
            print("="*60)
            clean_text = remove_punctuation(text)
            print(f"\nCleaned text:\n{clean_text[:200]}...")
            
        elif choice == '3':
            print("\n" + "="*60)
            print("STEMMING")
            print("="*60)
            stemmed = stem_text(text)
            print(f"\nStemmed words: {stemmed[:20]}...")
            print(f"Total: {len(stemmed)} words")
            
        elif choice == '4':
            print("\n" + "="*60)
            print("LEMMATIZATION")
            print("="*60)
            lemmatized = lemmatize_text(text)
            print(f"\nLemmatized words: {lemmatized[:20]}...")
            print(f"Total: {len(lemmatized)} words")
            
        elif choice == '5':
            print("\n" + "="*60)
            print("WORD COUNT")
            print("="*60)
            total, unique = count_words_unique(text)
            print(f"\nTotal words: {total}")
            print(f"Unique words: {unique}")
            
        elif choice == '6':
            print("\n" + "="*60)
            print("MOST FREQUENT WORDS")
            print("="*60)
            freq_words = most_frequent_word(text)
            print("\nTop 5 most frequent words:")
            for word, count in freq_words:
                print(f"  '{word}': {count} times")
            
        elif choice == '7':
            print("\n" + "="*60)
            print("WORDS AROUND NUMBERS")
            print("="*60)
            before, after = analyze_number_context(text)
            print("\nWords BEFORE numbers:")
            for word, count in before.most_common(10):
                print(f"  {word}: {count}")
            print("\nWords AFTER numbers:")
            for word, count in after.most_common(10):
                print(f"  {word}: {count}")
            
        elif choice == '8':
            print("\n" + "="*60)
            print("POS TAGGING AND NER")
            print("="*60)
            pos_tags, ner = pos_tagging_ner(text)
            print("\nPOS Tags (first 15):")
            if isinstance(pos_tags, list):
                for word, tag in pos_tags[:15]:
                    print(f"  {word}: {tag}")
                print("\nNamed Entities:")
                print(ner)
            else:
                print(pos_tags)
            
        elif choice == '9':
            print("\n" + "="*60)
            print("NLTK STOPWORD REMOVAL")
            print("="*60)
            filtered, most_common = nltk_stopword_removal(text)
            if isinstance(filtered, list):
                print(f"\nFiltered words: {filtered[:20]}...")
                print(f"Total: {len(filtered)} words")
                if most_common:
                    print(f"Most frequent word: '{most_common[0]}' ({most_common[1]} times)")
            else:
                print(filtered)
            
        elif choice == '10':
            print("\n" + "="*60)
            print("SPACY PROCESSING")
            print("="*60)
            filtered, most_common = spacy_processing(text)
            if isinstance(filtered, list):
                print(f"\nFiltered words: {filtered[:20]}...")
                print(f"Total: {len(filtered)} words")
                if most_common:
                    print(f"Most frequent word: '{most_common[0]}' ({most_common[1]} times)")
            else:
                print(filtered)
            
        elif choice == '11':
            print("\n" + "="*60)
            print("EDIT DISTANCE (HONDA → HYUNDAI)")
            print("="*60)
            s1, s2 = "HONDA", "HYUNDAI"
            distance = levenshtein_distance(s1, s2)
            operations = show_operations(s1, s2)
            print(f"\nMinimum operations needed: {distance}")
            print("\nOperations:")
            for i, op in enumerate(operations, 1):
                print(f"  {i}. {op}")
            
        elif choice == '12':
            print("\n" + "="*60)
            print("ALL PREPROCESSING RESULTS")
            print("="*60)
            
            print("\n1. Without stopwords:", remove_stopwords_manual(text)[:10], "...")
            print("\n2. Without punctuation:", remove_punctuation(text)[:100], "...")
            print("\n3. Stemmed:", stem_text(text)[:10], "...")
            print("\n4. Lemmatized:", lemmatize_text(text)[:10], "...")
            total, unique = count_words_unique(text)
            print(f"\n5. Total words: {total}, Unique: {unique}")
            print("\n6. Most frequent:", most_frequent_word(text)[:3])
            before, after = analyze_number_context(text)
            print(f"\n7. Words before numbers: {dict(before.most_common(5))}")
            print(f"   Words after numbers: {dict(after.most_common(5))}")
            
        elif choice == '0':
            print("\n" + "="*60)
            print(" "*20 + "Goodbye!")
            print("="*60)
            break
        else:
            print("\n✗ Invalid choice! Please enter 0-12.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
