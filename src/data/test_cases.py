import sys
import os
import unittest

# Add the src directory to the path
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, current_dir)

from core.sentiment_analyzer import SentimentAnalyzer
from core.language_detector import LanguageDetector

# Test message data that the test files are expecting
messages_en_positive = [
    {"role": "user", "content": "I love this product! It's amazing."},
    {"role": "user", "content": "This is fantastic! Great job!"},
    {"role": "user", "content": "Thank you so much, this is wonderful!"},
    {"role": "user", "content": "Excellent service, very happy!"}
]

messages_en_negative = [
    {"role": "user", "content": "This service is terrible and disappointing."},
    {"role": "user", "content": "I hate this product, it's awful."},
    {"role": "user", "content": "Very frustrated with the poor quality."},
    {"role": "user", "content": "This is the worst experience ever."}
]

messages_ar_positive = [
    {"role": "user", "content": "هذا المنتج رائع جداً وأنا سعيد به"},
    {"role": "user", "content": "خدمة ممتازة، شكراً لكم"},
    {"role": "user", "content": "أحب هذا المنتج كثيراً"},
    {"role": "user", "content": "تجربة رائعة ومميزة"}
]

messages_ar_negative = [
    {"role": "user", "content": "هذا المنتج سيء جداً"},
    {"role": "user", "content": "خدمة مخيبة للآمال"},
    {"role": "user", "content": "أكره هذا المنتج"},
    {"role": "user", "content": "تجربة مزعجة ومحبطة"}
]

messages_iq_positive = [
    {"role": "user", "content": "هواي زين هذا الشغل، كلش عجبني"},
    {"role": "user", "content": "تسلم، شغل تمام"},
    {"role": "user", "content": "كلش حلو هذا المنتج"},
    {"role": "user", "content": "هواي مبسوط بالخدمة"}
]

messages_iq_negative = [
    {"role": "user", "content": "هذا الشغل ماكو منه فايدة"},
    {"role": "user", "content": "كلش مزعج هذا الموضوع"},
    {"role": "user", "content": "ما عجبني هواي"},
    {"role": "user", "content": "شغل مو زين خالص"}
]

class TestSentimentAnalysis(unittest.TestCase):

    def setUp(self):
        self.analyzer = SentimentAnalyzer()
        self.language_detector = LanguageDetector()

    def test_positive_sentiment(self):
        messages = [
            {"role": "user", "content": "I love this product! It's amazing."},
            {"role": "assistant", "content": "I'm glad to hear that! How can I assist you further?"}
        ]
        result = self.analyzer.analyze(messages[0]['content'])
        self.assertEqual(result['polarity']['label'], 'Positive')

    def test_negative_sentiment(self):
        messages = [
            {"role": "user", "content": "I'm really disappointed with the service."},
            {"role": "assistant", "content": "I'm sorry to hear that. What went wrong?"}
        ]
        result = self.analyzer.analyze(messages[0]['content'])
        self.assertEqual(result['polarity']['label'], 'Negative')

    def test_neutral_sentiment(self):
        messages = [
            {"role": "user", "content": "Can you tell me the status of my order?"},
            {"role": "assistant", "content": "Sure, let me check that for you."}
        ]
        result = self.analyzer.analyze(messages[0]['content'])
        self.assertEqual(result['polarity']['label'], 'Neutral')

    def test_language_detection_english(self):
        text = "Hello, how can I help you today?"
        language = self.language_detector.detect(text)
        self.assertEqual(language, 'english')

    def test_language_detection_arabic(self):
        text = "مرحباً، كيف يمكنني مساعدتك اليوم؟"
        language = self.language_detector.detect(text)
        self.assertEqual(language, 'arabic')

    def test_language_detection_iraqi(self):
        text = "هلا، شلونك؟"
        language = self.language_detector.detect(text)
        self.assertEqual(language, 'iraqi')

if __name__ == '__main__':
    unittest.main()