
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer


def word_frequency(tokens):
    frequency = Counter(tokens)
    return frequency.most_common()


def calculate_tfidf(documents):
    if not documents or not any(doc.strip() for doc in documents):
        return [], []

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(documents)

    words = vectorizer.get_feature_names_out()

    return words.tolist(), tfidf_matrix.toarray().tolist()
