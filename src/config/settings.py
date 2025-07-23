# filepath: c:\Users\Ahmed\Desktop\llm_Chat_Sentiment_analysis\llm_Chat_Sentiment_analysis\src\config\settings.py

# Configuration settings for the chat sentiment analysis application

SENTIMENT_CONFIG = {
    "semantic_threshold": 0.55,
    "confidence_threshold": 0.65,
    "use_zero_shot_fallback": True,
    "adaptive_learning": True,
    "negation_window_size": 5,
    "problem_detection_sensitivity": 0.6
}

# Main configuration object
CONFIG = {
    "sentiment": SENTIMENT_CONFIG,
    "data_path": "data/",
    "model_path": "models/",
    "log_level": "INFO"
}
