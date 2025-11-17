import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class NewsRecommender:
    def __init__(self, texts, embedder):
        self.texts = texts
        self.embedder = embedder

        # TF-IDF
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)

        # Sentence Embeddings
        self.emb_matrix = embedder.encode(texts)

    def recommend(self, query):
        # TF-IDF similarity
        tfidf_query = self.vectorizer.transform([query])
        tfidf_sim = cosine_similarity(tfidf_query, self.tfidf_matrix).flatten()

        # Embedding similarity
        emb_query = self.embedder.encode([query])
        emb_sim = cosine_similarity(emb_query, self.emb_matrix).flatten()

        # Hybrid score
        hybrid_score = 0.5 * tfidf_sim + 0.5 * emb_sim

        best_idx = hybrid_score.argmax()
        return int(best_idx)