
import re
import nltk
import spacy
import pyarabic.araby as araby
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Initialize NLP tools# Download required NLTK datasets
nltk.download("stopwords", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Initialize NLP tools
english_stopwords = set(stopwords.words("english"))
arabic_stopwords = set(stopwords.words("arabic"))

stemmer = PorterStemmer()
nlp = spacy.load("en_core_web_sm")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_tokenization(text):
    return word_tokenize(text)


def remove_stopwords(tokens):
    return [
        word for word in tokens
        if word.lower() not in english_stopwords
    ]


def stemming(tokens):
    return [stemmer.stem(word) for word in tokens]


def lemmatization(text):
    doc = nlp(text)
    return [token.lemma_ for token in doc]


def pos_tagging(text):
    doc = nlp(text)

    return [
        {
            "Word": token.text,
            "POS": token.pos_,
            "Tag": token.tag_
        }
        for token in doc
    ]


def normalize_arabic(text):
    text = araby.strip_tashkeel(text)
    text = araby.normalize_alef(text)
    return text


def remove_arabic_stopwords(text):
    words = word_tokenize(text)

    return [
        word for word in words
        if word not in arabic_stopwords
    ]


def arabic_preprocessing(text):
    normalized = normalize_arabic(text)
    filtered = remove_arabic_stopwords(normalized)

    return filtered
