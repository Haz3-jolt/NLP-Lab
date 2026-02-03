import re
from collections import Counter

def read_text_file():
    """Read text from text.txt file"""
    try:
        with open('text.txt', 'r') as f:
            return f.read()
    except FileNotFoundError:
        print("text.txt file not found!")
        return ""

def count_words_and_unique(text):
    """1. Count total words and unique words in a paragraph"""
    print("\n" + "="*50)
    print("1. WORD COUNT AND UNIQUE WORDS")
    print("="*50)
    
    # Extract all words (alphanumeric)
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    total_words = len(words)
    unique_words = len(set(words))
    
    print(f"\nTotal words: {total_words}")
    print(f"Unique words: {unique_words}")
    print(f"\nUnique word list: {sorted(set(words))[:10]}..." if len(set(words)) > 10 else f"\nUnique word list: {sorted(set(words))}")

def most_frequent_words(text):
    """2. Find words with most frequency"""
    print("\n" + "="*50)
    print("2. MOST FREQUENT WORDS")
    print("="*50)
    
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    word_counts = Counter(words)
    most_common = word_counts.most_common(10)
    
    print("\nTop 10 most frequent words:")
    for word, count in most_common:
        print(f"  '{word}': {count} times")

def extract_digits(text):
    """3. Extract all digits from a string"""
    print("\n" + "="*50)
    print("3. EXTRACT ALL DIGITS")
    print("="*50)
    
    digits = re.findall(r'\d', text)
    print(f"\nAll digits found: {digits}")
    print(f"Total digits: {len(digits)}")
    
    # Also extract complete numbers
    numbers = re.findall(r'\d+\.?\d*', text)
    print(f"\nComplete numbers found: {numbers}")

def extract_words_starting_with_letter(text):
    """4. Extract all words starting with specific letter"""
    print("\n" + "="*50)
    print("4. EXTRACT WORDS STARTING WITH SPECIFIC LETTER")
    print("="*50)
    
    letter = input("\nEnter the starting letter: ").lower()
    
    if not letter or not letter.isalpha() or len(letter) != 1:
        print("Invalid input! Please enter a single letter.")
        return
    
    pattern = rf'\b{letter}[a-zA-Z]*\b'
    words = re.findall(pattern, text, re.IGNORECASE)
    
    print(f"\nWords starting with '{letter}':")
    for word in sorted(set(words), key=str.lower):
        print(f"  {word}")
    print(f"\nTotal: {len(words)} words found")

def extract_emails(text):
    """5. Extract all email addresses from the string"""
    print("\n" + "="*50)
    print("5. EXTRACT EMAIL ADDRESSES")
    print("="*50)
    
    # Comprehensive email regex pattern
    email_pattern = r'\b[a-zA-Z0-9._%-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b'
    emails = re.findall(email_pattern, text)
    
    print(f"\nEmail addresses found:")
    if emails:
        for email in emails:
            print(f"  {email}")
        print(f"\nTotal: {len(emails)} emails found")
    else:
        print("  No valid email addresses found")

def extract_phone_numbers(text):
    """6. Extract all phone numbers"""
    print("\n" + "="*50)
    print("6. EXTRACT PHONE NUMBERS")
    print("="*50)
    
    # Pattern for various phone formats
    patterns = [
        r'\b\d{10}\b',  # 10 digit numbers
        r'\(\d{3}\)\s*\d{3}-\d{4}',  # (123) 456-7890
        r'\d{3}-\d{3}-\d{4}',  # 123-456-7890
        r'\+\d{1,3}\s?\d{10}',  # +91 9876543210
    ]
    
    phone_numbers = []
    for pattern in patterns:
        matches = re.findall(pattern, text)
        phone_numbers.extend(matches)
    
    print(f"\nPhone numbers found:")
    if phone_numbers:
        for phone in phone_numbers:
            print(f"  {phone}")
        print(f"\nTotal: {len(phone_numbers)} phone numbers found")
    else:
        print("  No phone numbers found")

def extract_capital_words(text):
    """7. Extract all words starting with capital letter"""
    print("\n" + "="*50)
    print("7. EXTRACT WORDS STARTING WITH CAPITAL LETTER")
    print("="*50)
    
    capital_words = re.findall(r'\b[A-Z][a-zA-Z]*\b', text)
    
    print(f"\nWords starting with capital letter:")
    if capital_words:
        for word in capital_words:
            print(f"  {word}")
        print(f"\nTotal: {len(capital_words)} capitalized words found")
    else:
        print("  No capitalized words found")

def validate_phone_number():
    """8. Validate phone number with 10 digits"""
    print("\n" + "="*50)
    print("8. VALIDATE PHONE NUMBER (10 DIGITS)")
    print("="*50)
    
    phone = input("\nEnter phone number to validate: ")
    
    # Pattern for exactly 10 digits
    pattern = r'^\d{10}$'
    
    if re.match(pattern, phone):
        print(f"✓ '{phone}' is a VALID 10-digit phone number")
    else:
        print(f"✗ '{phone}' is INVALID. Phone number must contain exactly 10 digits.")

def validate_date():
    """9. Validate dd-mm-yyyy date format"""
    print("\n" + "="*50)
    print("9. VALIDATE DATE (DD-MM-YYYY)")
    print("="*50)
    
    date = input("\nEnter date to validate (DD-MM-YYYY): ")
    
    # Pattern for dd-mm-yyyy (basic validation)
    pattern = r'^(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-(\d{4})$'
    
    if re.match(pattern, date):
        print(f"✓ '{date}' is a VALID date in DD-MM-YYYY format")
    else:
        print(f"✗ '{date}' is INVALID. Date must be in DD-MM-YYYY format.")
        print("  Example: 15-03-2025")

def split_multiple_delimiters(text):
    """10. Split a string using multiple delimiters"""
    print("\n" + "="*50)
    print("10. SPLIT STRING WITH MULTIPLE DELIMITERS")
    print("="*50)
    
    test_string = "apple,banana;cherry:date|elderberry grape-honeydew"
    print(f"\nTest string: {test_string}")
    
    # Split by multiple delimiters: comma, semicolon, colon, pipe, space, hyphen
    parts = re.split(r'[,;:\|\s\-]+', test_string)
    
    print(f"\nSplit result:")
    for i, part in enumerate(parts, 1):
        if part:  # Skip empty strings
            print(f"  {i}. {part}")
    
    # Also demonstrate with the text file
    print(f"\n\nSplitting first line of text.txt by spaces and punctuation:")
    first_line = text.split('\n')[0] if text else ""
    parts = re.split(r'[\s,.;:!?]+', first_line)
    print(f"Result: {[p for p in parts if p]}")

def validate_password():
    """11. Validate password with specific criteria"""
    print("\n" + "="*50)
    print("11. VALIDATE PASSWORD")
    print("="*50)
    print("\nPassword requirements:")
    print("  - At least 8 characters")
    print("  - Maximum 15 characters")
    print("  - At least 1 uppercase letter")
    print("  - At least 1 lowercase letter")
    print("  - At least 1 digit")
    
    password = input("\nEnter password to validate: ")
    
    # Check all conditions
    length_valid = 8 <= len(password) <= 15
    has_uppercase = bool(re.search(r'[A-Z]', password))
    has_lowercase = bool(re.search(r'[a-z]', password))
    has_digit = bool(re.search(r'\d', password))
    
    print("\nValidation results:")
    print(f"  {'✓' if length_valid else '✗'} Length (8-15 chars): {len(password)} chars")
    print(f"  {'✓' if has_uppercase else '✗'} Has uppercase letter")
    print(f"  {'✓' if has_lowercase else '✗'} Has lowercase letter")
    print(f"  {'✓' if has_digit else '✗'} Has digit")
    
    if all([length_valid, has_uppercase, has_lowercase, has_digit]):
        print(f"\n✓ Password '{password}' is VALID!")
    else:
        print(f"\n✗ Password '{password}' is INVALID!")

def display_menu():
    """Display the main menu"""
    print("\n" + "="*60)
    print(" "*15 + "TEXT PROCESSING MENU")
    print("="*60)
    print("1.  Count total words and unique words")
    print("2.  Find words with most frequency")
    print("3.  Extract all digits from string")
    print("4.  Extract words starting with specific letter")
    print("5.  Extract all email addresses")
    print("6.  Extract all phone numbers")
    print("7.  Extract words starting with capital letter")
    print("8.  Validate phone number (10 digits)")
    print("9.  Validate date (DD-MM-YYYY)")
    print("10. Split string using multiple delimiters")
    print("11. Validate password")
    print("0.  Exit")
    print("="*60)

def main():
    """Main program loop"""
    text = read_text_file()
    
    if not text:
        print("Warning: text.txt is empty or not found!")
        text = "Sample text for testing. Contact: test@example.com, Phone: 1234567890"
    
    print("\n" + "="*60)
    print(" "*10 + "REGULAR EXPRESSION EXTRACTION PROGRAM")
    print("="*60)
    print(f"\nText loaded from text.txt ({len(text)} characters)")
    
    while True:
        display_menu()
        choice = input("\nEnter your choice (0-11): ").strip()
        
        if choice == '1':
            count_words_and_unique(text)
        elif choice == '2':
            most_frequent_words(text)
        elif choice == '3':
            extract_digits(text)
        elif choice == '4':
            extract_words_starting_with_letter(text)
        elif choice == '5':
            extract_emails(text)
        elif choice == '6':
            extract_phone_numbers(text)
        elif choice == '7':
            extract_capital_words(text)
        elif choice == '8':
            validate_phone_number()
        elif choice == '9':
            validate_date()
        elif choice == '10':
            split_multiple_delimiters(text)
        elif choice == '11':
            validate_password()
        elif choice == '0':
            print("\n" + "="*60)
            print(" "*20 + "Thank you!")
            print("="*60)
            break
        else:
            print("\n✗ Invalid choice! Please enter a number between 0 and 11.")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    main()
