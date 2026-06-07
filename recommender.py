import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class Recommender:
    def __init__(self, data_path):
        # Load dataset
        self.df = pd.read_csv(data_path)

        # Combine text features
        self.df["features"] = (
            self.df["name"] + " " +
            self.df["category"] + " " +
            self.df["description"]
        )

        # Convert text → vectors
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(self.df["features"])

        # Compute similarity matrix
        self.similarity = cosine_similarity(self.matrix)

    def recommend(self, product_name, top_n=5):
        if product_name not in self.df["name"].values:
            return []

        # Find index of product
        idx = self.df[self.df["name"] == product_name].index[0]

        # Get similarity scores
        scores = list(enumerate(self.similarity[idx]))

        # Sort by highest similarity (skip itself)
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

        results = []
        for i, score in scores:
            results.append({
                "name": self.df.iloc[i]["name"],
                "category": self.df.iloc[i]["category"],
                "score": round(score, 2)
            })

        return results