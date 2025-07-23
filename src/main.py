import sys
import os
import json

# Add the src directory to the path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from core.sentiment_analyzer import SentimentAnalyzer
from core.language_detector import LanguageDetector
from config.settings import CONFIG

def main():
    # Initialize the sentiment analyzer and language detector
    sentiment_analyzer = SentimentAnalyzer()
    language_detector = LanguageDetector()

    # Create sample data if file doesn't exist
    sample_data_path = 'sample_chat_data.json'
    if not os.path.exists(sample_data_path):
        create_sample_data(sample_data_path)

    # Load chat messages
    try:
        with open(sample_data_path, 'r', encoding='utf-8') as f:
            chat_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {sample_data_path}")
        return

    print("=== Chat Sentiment Analysis Results ===\n")
    
    for i, message in enumerate(chat_data, 1):
        user_message = message['content']
        
        # Detect language
        language = language_detector.detect_language(user_message)
        
        # Analyze sentiment
        sentiment_result = sentiment_analyzer.analyze(user_message)
        
        # Output results
        print(f"Message {i}: {user_message}")
        print(f"Detected Language: {language}")
        print(f"Sentiment Analysis Result: {sentiment_result}")
        print("-" * 50)

def create_sample_data(filename):
    """Create sample chat data for testing"""
    sample_messages = [
        {"content": "I love this product! It's amazing."},
        {"content": "This service is terrible and disappointing."},
        {"content": "Can you help me with my order status?"},
        {"content": "هذا المنتج رائع جداً وأنا سعيد به"},
        {"content": "هواي زين هذا الشغل، كلش عجبني"}
    ]
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(sample_messages, f, ensure_ascii=False, indent=2)
    
    print(f"Created sample data file: {filename}")

if __name__ == "__main__":
    main()