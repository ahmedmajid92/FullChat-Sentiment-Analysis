def tokenize(text):
    """Tokenizes the input text into words."""
    import re
    return re.findall(r'\b\w+\b', text.lower())

def normalize(text):
    """Normalizes the input text by removing unwanted characters."""
    import re
    return re.sub(r'[^a-zA-Z0-9\s]', '', text)

def clean_text(text):
    """Cleans the input text by normalizing and tokenizing it."""
    normalized_text = normalize(text)
    tokens = tokenize(normalized_text)
    return tokens

def preprocess_messages(messages):
    """Preprocesses a list of chat messages."""
    preprocessed = []
    for message in messages:
        cleaned = clean_text(message['content'])
        preprocessed.append({
            'role': message['role'],
            'content': cleaned
        })
    return preprocessed