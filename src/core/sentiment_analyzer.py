import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.rule_based import analyze_sentiment as rule_based_analyze
from models.zero_shot import classify_with_zero_shot
from config.settings import SENTIMENT_CONFIG
from core.language_detector import detect_language

class SentimentAnalyzer:
    def __init__(self):
        self.config = SENTIMENT_CONFIG
    
    def analyze(self, text):
        """Analyze sentiment of a single text message"""
        try:
            # Detect language first
            language = detect_language(text)
            
            # Use zero-shot classification as primary method
            zero_shot_result = classify_with_zero_shot(text)
            
            # Get rule-based result as backup/validation
            rule_result = rule_based_analyze(text)
            
            # For Arabic and Iraqi dialects, give more weight to rule-based if it detects strong sentiment
            if language in ['arabic', 'iraqi'] and rule_result["score"] >= 2:
                # Strong rule-based detection for Arabic/Iraqi - use it with proper scoring
                normalized_score = min(0.6 + (rule_result["score"] * 0.1), 0.95)  # Score between 0.6-0.95
                return {
                    "polarity": {
                        "label": rule_result["label"],
                        "score": normalized_score
                    }
                }
            else:
                # Use zero-shot result
                return zero_shot_result
                
        except Exception as e:
            # Fallback to rule-based analysis
            print(f"Zero-shot analysis failed, using rule-based fallback: {e}")
            rule_result = rule_based_analyze(text)
            # Better scoring for fallback
            normalized_score = min(0.6 + (rule_result["score"] * 0.1), 0.95) if rule_result["score"] > 0 else 0.5
            return {
                "polarity": {
                    "label": rule_result["label"],
                    "score": normalized_score
                }
            }

def analyze_sentiment(messages, models):
    """Analyze sentiment of chat messages using specified models."""
    results = []
    for message in messages:
        combined_score = 0
        for model in models:
            score = model.predict(message)
            combined_score += score
        average_score = combined_score / len(models)
        results.append({"message": message, "sentiment_score": average_score})
    return results

def integrate_models():
    """Integrate different sentiment analysis models."""
    from models.rule_based import analyze_sentiment as rule_model
    from models.zero_shot import classify_with_zero_shot as zero_shot_model

    # Note: This is a simplified integration
    # In a real implementation, you'd wrap these in proper model classes
    return [rule_model, zero_shot_model]

if __name__ == "__main__":
    # Example usage
    sample_messages = [
        "I'm really happy with the service!",
        "This is the worst experience I've ever had."
    ]
    analyzer = SentimentAnalyzer()
    for message in sample_messages:
        result = analyzer.analyze(message)
        print(f"Message: {message}")
        print(f"Sentiment: {result}")