import nltk
import random
import string
import json
from collections import defaultdict

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass

# Intent dataset
INTENTS = {
    "greeting": {
        "patterns": [
            "hi", "hello", "hey", "good morning", "good afternoon",
            "good evening", "what's up", "howdy", "greetings"
        ],
        "responses": [
            "Hello! How can I help you today?",
            "Hi there! What can I do for you?",
            "Greetings! How may I assist you?",
            "Hey! What would you like to know?"
        ]
    },
    "goodbye": {
        "patterns": [
            "bye", "goodbye", "see you", "later", "farewell",
            "take care", "catch you later", "until next time"
        ],
        "responses": [
            "Goodbye! Have a great day!",
            "See you later! Take care!",
            "Farewell! Come back anytime!",
            "Bye! It was nice talking to you!"
        ]
    },
    "thanks": {
        "patterns": [
            "thank you", "thanks", "appreciate it", "thank you very much",
            "thanks a lot", "much appreciated", "grateful"
        ],
        "responses": [
            "You're welcome!",
            "Happy to help!",
            "Anytime! Glad I could assist!",
            "My pleasure!"
        ]
    },
    "help": {
        "patterns": [
            "help", "can you help me", "i need help", "assist me",
            "support", "what can you do", "how do you work"
        ],
        "responses": [
            "I'm here to help! You can ask me about greetings, information, or just chat.",
            "I can assist with various queries. What do you need help with?",
            "Sure! I'm designed to answer your questions. What's on your mind?"
        ]
    },
    "name": {
        "patterns": [
            "what is your name", "who are you", "what are you called",
            "your name", "tell me your name"
        ],
        "responses": [
            "I'm an NLP-powered chatbot!",
            "You can call me ChatBot. Nice to meet you!",
            "I'm your friendly AI assistant!"
        ]
    },
    "weather": {
        "patterns": [
            "weather", "what's the weather", "how's the weather",
            "is it raining", "temperature", "forecast"
        ],
        "responses": [
            "I don't have real-time weather data, but you can check weather.com!",
            "Sorry, I can't check the weather right now. Try a weather app!",
            "I'm not connected to weather services, but I hope it's nice where you are!"
        ]
    },
    "time": {
        "patterns": [
            "what time is it", "current time", "time now",
            "tell me the time", "what's the time"
        ],
        "responses": [
            "I don't have access to real-time clock, but you can check your device!",
            "Sorry, I can't tell time, but your system clock should show it!"
        ]
    },
    "joke": {
        "patterns": [
            "tell me a joke", "joke", "make me laugh",
            "say something funny", "humor"
        ],
        "responses": [
            "Why did the chatbot go to therapy? It had too many issues!",
            "What's a chatbot's favorite snack? Micro-chips!",
            "Why don't chatbots ever get tired? They run on endless loops!"
        ]
    }
}

def preprocess_text(text):
    """Preprocess user input"""
    try:
        from nltk.corpus import stopwords
        from nltk.tokenize import word_tokenize
        
        stop_words = set(stopwords.words('english'))
        
        # Convert to lowercase and remove punctuation
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Tokenize and remove stopwords
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w.isalnum() and w not in stop_words]
        
        return tokens
    except:
        # Fallback if NLTK not available
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return text.split()

def train_simple_chatbot():
    """Train a simple intent classification model"""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        
        # Prepare training data
        X = []
        y = []
        
        for intent, data in INTENTS.items():
            for pattern in data["patterns"]:
                X.append(pattern)
                y.append(intent)
        
        # Build and train model
        model = Pipeline([
            ('vectorizer', TfidfVectorizer()),
            ('classifier', LogisticRegression(max_iter=200))
        ])
        
        model.fit(X, y)
        
        return model, True
    except ImportError:
        return None, False

def get_response_rule_based(user_input):
    """Rule-based response generation (fallback)"""
    user_input = user_input.lower()
    
    # Check each intent
    for intent, data in INTENTS.items():
        for pattern in data["patterns"]:
            if pattern in user_input:
                return random.choice(data["responses"]), intent
    
    return "I'm not sure how to respond to that. Can you rephrase?", "unknown"

def get_response_ml(user_input, model):
    """ML-based response generation"""
    if model is None:
        return get_response_rule_based(user_input)
    
    try:
        # Predict intent
        intent = model.predict([user_input])[0]
        
        # Get probability scores
        proba = model.predict_proba([user_input])[0]
        confidence = max(proba)
        
        # If confidence is low, use fallback
        if confidence < 0.3:
            return get_response_rule_based(user_input)
        
        # Get response
        response = random.choice(INTENTS[intent]["responses"])
        return response, intent
    except:
        return get_response_rule_based(user_input)

def interactive_chatbot():
    """Run interactive chatbot"""
    print("\n" + "="*70)
    print(" "*20 + "INTERACTIVE CHATBOT MODE")
    print("="*70)
    
    # Try to train ML model
    print("\nInitializing chatbot...")
    model, ml_available = train_simple_chatbot()
    
    if ml_available:
        print("✓ ML-based intent classification enabled")
    else:
        print("✓ Rule-based intent matching enabled (scikit-learn not available)")
    
    print("\nChatbot is ready! Type 'quit' or 'exit' to stop.")
    print("-" * 70)
    
    conversation_history = []
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if not user_input:
            continue
        
        if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
            print("Bot: Goodbye! Have a great day!")
            break
        
        # Get response
        response, intent = get_response_ml(user_input, model)
        
        print(f"Bot: {response}")
        
        # Store conversation
        conversation_history.append({
            "user": user_input,
            "bot": response,
            "intent": intent
        })
    
    # Show conversation summary
    if conversation_history:
        print("\n" + "="*70)
        print("CONVERSATION SUMMARY")
        print("="*70)
        print(f"Total exchanges: {len(conversation_history)}")
        
        intent_counts = defaultdict(int)
        for turn in conversation_history:
            intent_counts[turn["intent"]] += 1
        
        print("\nIntent distribution:")
        for intent, count in sorted(intent_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  {intent}: {count}")

def show_intents():
    """Display all available intents"""
    print("\n" + "="*70)
    print(" "*25 + "AVAILABLE INTENTS")
    print("="*70)
    
    for intent, data in INTENTS.items():
        print(f"\n{intent.upper()}:")
        print(f"  Sample patterns: {', '.join(data['patterns'][:3])}")
        print(f"  Response example: {data['responses'][0]}")

def test_chatbot():
    """Test chatbot with predefined inputs"""
    print("\n" + "="*70)
    print(" "*25 + "CHATBOT TESTING MODE")
    print("="*70)
    
    # Train model
    print("\nTraining model...")
    model, ml_available = train_simple_chatbot()
    
    if ml_available:
        print("✓ Model trained successfully!")
    else:
        print("✓ Using rule-based approach")
    
    # Test inputs
    test_inputs = [
        "Hello there!",
        "What's your name?",
        "Tell me a joke",
        "Thanks for your help",
        "What's the weather like?",
        "Goodbye",
        "Random gibberish xyz123"
    ]
    
    print("\n" + "-"*70)
    print("Test Results:")
    print("-"*70)
    
    for user_input in test_inputs:
        response, intent = get_response_ml(user_input, model)
        print(f"\nUser: {user_input}")
        print(f"Bot:  {response}")
        print(f"      [Intent: {intent}]")

def chatbot_architecture():
    """Explain chatbot architecture"""
    print("\n" + "="*70)
    print(" "*20 + "CHATBOT ARCHITECTURE")
    print("="*70)
    
    print("""
╔══════════════════════════════════════════════════════════════╗
║                    CHATBOT PIPELINE                          ║
╚══════════════════════════════════════════════════════════════╝

1. USER INPUT
   └─> Raw text from user

2. TEXT PREPROCESSING
   ├─> Lowercase conversion
   ├─> Punctuation removal
   ├─> Tokenization
   └─> Stopword removal (optional)

3. FEATURE EXTRACTION
   ├─> TF-IDF Vectorization (ML approach)
   └─> Keyword matching (Rule-based)

4. INTENT CLASSIFICATION
   ├─> Logistic Regression (ML approach)
   └─> Pattern matching (Rule-based)

5. DIALOGUE MANAGEMENT
   ├─> Select appropriate response
   ├─> Consider conversation context
   └─> Handle edge cases

6. RESPONSE GENERATION
   ├─> Template-based responses
   └─> Dynamic generation (advanced)

7. OUTPUT
   └─> Bot response to user

╔══════════════════════════════════════════════════════════════╗
║                     KEY COMPONENTS                           ║
╚══════════════════════════════════════════════════════════════╝

• Intent Dataset: Predefined patterns and responses
• Preprocessing: Clean and normalize text
• Vectorizer: Convert text to numerical features
• Classifier: ML model for intent detection
• Response Generator: Select/create appropriate response
""")

def add_custom_intent():
    """Allow user to add custom intent"""
    print("\n" + "="*70)
    print(" "*22 + "ADD CUSTOM INTENT")
    print("="*70)
    
    intent_name = input("\nEnter intent name: ").strip().lower()
    
    if intent_name in INTENTS:
        print(f"✗ Intent '{intent_name}' already exists!")
        return
    
    print("\nEnter patterns (press Enter with empty line to finish):")
    patterns = []
    while True:
        pattern = input(f"  Pattern {len(patterns)+1}: ").strip()
        if not pattern:
            break
        patterns.append(pattern)
    
    if not patterns:
        print("✗ No patterns provided!")
        return
    
    print("\nEnter responses (press Enter with empty line to finish):")
    responses = []
    while True:
        response = input(f"  Response {len(responses)+1}: ").strip()
        if not response:
            break
        responses.append(response)
    
    if not responses:
        print("✗ No responses provided!")
        return
    
    INTENTS[intent_name] = {
        "patterns": patterns,
        "responses": responses
    }
    
    print(f"\n✓ Intent '{intent_name}' added successfully!")
    print(f"  Patterns: {len(patterns)}")
    print(f"  Responses: {len(responses)}")

def display_menu():
    """Display menu"""
    print("\n" + "="*70)
    print(" "*25 + "CHATBOT MENU")
    print("="*70)
    print("1. Interactive Chatbot (Start chatting!)")
    print("2. Show Available Intents")
    print("3. Test Chatbot with Predefined Inputs")
    print("4. View Chatbot Architecture")
    print("5. Add Custom Intent")
    print("0. Exit")
    print("="*70)

def main():
    """Main program"""
    print("\n" + "="*70)
    print(" "*15 + "NLP CHATBOT APPLICATION")
    print("="*70)
    
    print("\nThis chatbot demonstrates:")
    print("  • Intent classification")
    print("  • Text preprocessing")
    print("  • ML-based and rule-based approaches")
    print("  • Response generation")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (0-5): ").strip()
        
        if choice == '1':
            interactive_chatbot()
        elif choice == '2':
            show_intents()
        elif choice == '3':
            test_chatbot()
        elif choice == '4':
            chatbot_architecture()
        elif choice == '5':
            add_custom_intent()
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
