from transformers import pipeline

def get_zero_shot_classifier():
    return pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        device="cpu"
    )

def classify_with_zero_shot(text):
    """Use zero-shot classification for sentiment detection."""
    classifier = get_zero_shot_classifier()
    
    # Sentiment classification
    sentiment_result = classifier(
        text,
        candidate_labels=["positive", "negative", "neutral"],
    )
    
    label_map = {"positive": "Positive", "negative": "Negative", "neutral": "Neutral"}
    sentiment_label = label_map[sentiment_result['labels'][0]]
    sentiment_score = sentiment_result['scores'][0]
    
    return {
        "polarity": {"label": sentiment_label, "score": sentiment_score}
    }