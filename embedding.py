import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbedder:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.fitted = False

    def fit(self, texts):
        if not texts:
            raise ValueError("At least one text is required")
        self.vectorizer.fit(texts)
        self.fitted = True
        return self

    def transform(self, texts):
        if not self.fitted:
            raise ValueError("The embedder has not been fitted")
        if not texts:
            return np.empty((0, 0), dtype=float)
        return self.vectorizer.transform(texts).toarray()

    def transform_one(self, text):
        return self.transform([text])[0]
