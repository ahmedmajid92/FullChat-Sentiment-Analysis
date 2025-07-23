from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class EmbeddingBasedSentimentAnalyzer:
    def __init__(self, positive_words, negative_words, embedding_model):
        self.positive_words = positive_words
        self.negative_words = negative_words
        self.embedding_model = embedding_model
        self.positive_embeddings = self.embedding_model.encode(positive_words)
        self.negative_embeddings = self.embedding_model.encode(negative_words)

    def analyze_sentiment(self, text):
        text_embedding = self.embedding_model.encode([text])[0]
        positive_similarity = cosine_similarity([text_embedding], self.positive_embeddings)[0]
        negative_similarity = cosine_similarity([text_embedding], self.negative_embeddings)[0]

        pos_score = np.mean(positive_similarity)
        neg_score = np.mean(negative_similarity)

        if pos_score > neg_score:
            return {"label": "Positive", "score": pos_score}
        elif neg_score > pos_score:
            return {"label": "Negative", "score": neg_score}
        else:
            return {"label": "Neutral", "score": 0.5}

    def update_embeddings(self, new_positive_words, new_negative_words):
        self.positive_words.extend(new_positive_words)
        self.negative_words.extend(new_negative_words)
        self.positive_embeddings = self.embedding_model.encode(self.positive_words)
        self.negative_embeddings = self.embedding_model.encode(self.negative_words)