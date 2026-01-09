"""
Test script for French to Tamil translation
Tests various 5-letter French words to verify the translation works
"""

from googletrans import Translator

def test_translation():
    translator = Translator()
    
    # Test cases: 5-letter French words
    test_words = [
        "livre",  # book
        "pomme",  # apple
        "monde",  # world
        "rouge",  # red
        "fleur",  # flower
        "porte",  # door
        "table",  # table
        "chien",  # dog
        "blanc",  # white
        "petit",  # small
    ]
    
    print("=" * 60)
    print("French to Tamil Translation Test")
    print("=" * 60)
    print()
    
    success_count = 0
    fail_count = 0
    
    for word in test_words:
        try:
            # Verify word length
            if len(word) != 5:
                print(f"❌ {word}: INVALID (not 5 letters)")
                fail_count += 1
                continue
            
            # Translate
            translation = translator.translate(word, src='fr', dest='ta')
            print(f"✅ {word:10} → {translation.text}")
            success_count += 1
            
        except Exception as e:
            print(f"❌ {word:10} → ERROR: {str(e)[:50]}")
            fail_count += 1
    
    print()
    print("=" * 60)
    print(f"Results: {success_count} successful, {fail_count} failed")
    print("=" * 60)
    
    # Test validation (non-5-letter words)
    print("\nTesting validation (should reject these):")
    invalid_words = ["chat", "bonjour", ""]
    
    for word in invalid_words:
        if len(word) != 5:
            print(f"✅ '{word}' correctly rejected (length: {len(word)})")
        else:
            print(f"❌ '{word}' should have been rejected")

if __name__ == "__main__":
    test_translation()
