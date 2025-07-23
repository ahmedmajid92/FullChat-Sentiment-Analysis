from data.word_lists import positive_words, negative_words

def analyze_sentiment(text):
    """Analyze sentiment based on predefined rules and keywords."""
    # Enhanced keywords for better multilingual support
    positive_keywords = [
        # English
        "good", "great", "fantastic", "happy", "love", "excellent", "thank you", "appreciate",
        "amazing", "wonderful", "satisfied", "pleased", "glad",
        # Arabic
        "ممتاز", "رائع", "سعيد", "محبوب", "شكراً", "مشكور", "مسرور", "مفرح", "مبتهج", "مقبول",
        # Iraqi dialect
        "هواي", "كلش", "زين", "حلو", "تمام", "تسلم", "بارك الله بيك", "مبسوط", "عجبني"
    ]
    
    negative_keywords = [
        # English
        "bad", "terrible", "hate", "angry", "frustrated", "disappointed", "not working", "issue",
        "awful", "worst", "horrible", "disgusting", "annoying",
        # Arabic
        "سيء", "رهيب", "مزعج", "كاره", "غاضب", "محبط", "مخيب", "شكوى", "مشكلة", "صعوبة",
        # Iraqi dialect
        "ماكو", "مو زين", "مزعج", "ما عجبني", "خالص"
    ]

    # Count positive and negative keywords
    text_lower = text.lower()
    pos_score = 0
    neg_score = 0
    
    for word in positive_keywords:
        if word in text or word in text_lower:
            pos_score += 2  # Increased weight for keyword matches
    
    for word in negative_keywords:
        if word in text or word in text_lower:
            neg_score += 2  # Increased weight for keyword matches
    
    # Handle specific Iraqi negative phrases with higher weight
    iraqi_negative_phrases = ["ماكو منه فايدة", "مو زين", "ما عجبني"]
    for phrase in iraqi_negative_phrases:
        if phrase in text:
            neg_score += 4  # Higher weight for phrases
    
    # Handle specific Arabic positive phrases
    arabic_positive_phrases = ["رائع جداً", "سعيد به"]
    for phrase in arabic_positive_phrases:
        if phrase in text:
            pos_score += 4  # Higher weight for phrases
    
    # Handle specific Iraqi positive phrases
    iraqi_positive_phrases = ["هواي زين", "كلش عجبني", "شغل تمام"]
    for phrase in iraqi_positive_phrases:
        if phrase in text:
            pos_score += 4  # Higher weight for phrases
    
    # Determine sentiment with minimum score threshold
    if pos_score > neg_score and pos_score >= 2:
        return {"label": "Positive", "score": max(pos_score, 3)}  # Minimum score of 3
    elif neg_score > pos_score and neg_score >= 2:
        return {"label": "Negative", "score": max(neg_score, 3)}  # Minimum score of 3
    else:
        return {"label": "Neutral", "score": 1}

def extract_keywords(text):
    """Extract keywords from the text for further analysis."""
    words = text.split()
    return list(set(words))  # Return unique words

def analyze_context(text):
    """Analyze the context of the conversation based on keywords."""
    contexts = {
        "billing": ["billing", "payment", "invoice"],
        "support": ["support", "help", "assist"],
        "technical": ["error", "bug", "issue"],
        "shipping": ["shipping", "delivery", "tracking"]
    }

    detected_contexts = {}
    for context_name, keywords in contexts.items():
        score = sum(1 for keyword in keywords if keyword in text.lower())
        if score > 0:
            detected_contexts[context_name] = score

    return detected_contexts

def handle_negation(text):
    """Handle negation in sentiment analysis."""
    negation_words = ["not", "no", "never", "nothing", "nowhere", "nobody", "none", "ما", "لا", "مو"]
    words = text.split()
    
    for i, word in enumerate(words):
        if word.lower() in negation_words and i < len(words) - 1:
            # Simple negation handling - flip sentiment if negation is detected
            return True
    return False

def analyze_chat(messages):
    """Analyze sentiment for a list of chat messages."""
    results = []
    for message in messages:
        sentiment = analyze_sentiment(message)
        results.append({
            "message": message,
            "sentiment": sentiment
        })
    return results