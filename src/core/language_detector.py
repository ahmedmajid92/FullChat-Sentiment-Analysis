class LanguageDetector:
    def __init__(self):
        pass
    
    def detect_language(self, text):
        """Detect the language of the input text."""
        return detect_language(text)
    
    def detect(self, text):
        """Alternative method name for compatibility"""
        return self.detect_language(text)

def detect_language(text):
    """Detect the language of the input text."""
    if not text or not text.strip():
        return "english"
    
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    english_chars = sum(1 for c in text if 'a' <= c.lower() <= 'z')
    
    if arabic_chars > english_chars * 2:
        # Check for Iraqi dialect markers
        iraqi_markers = ["هواي", "شلون", "كلش", "ماكو", "هسه", "شنو", "بس"]
        if any(marker in text for marker in iraqi_markers):
            return "iraqi"
        return "arabic"
    else:
        return "english"