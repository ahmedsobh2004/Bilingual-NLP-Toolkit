
import streamlit as st
import pandas as pd

from preprocessing import (
    clean_text,
    word_tokenization,
    remove_stopwords,
    stemming,
    lemmatization,
    pos_tagging,
    normalize_arabic,
    remove_arabic_stopwords,
    arabic_preprocessing
)

from analysis import word_frequency, calculate_tfidf


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Bilingual NLP Toolkit",
    page_icon="🧠",
    layout="wide"
)

# ---------------- CUSTOM STYLE ----------------

st.markdown("""
<style>
    .main-title {
        font-size: 38px;
        font-weight: bold;
        color: #4F8BF9;
    }
    .subtitle {
        color: gray;
        font-size: 16px;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown(
    '<p class="main-title">🧠 Bilingual NLP Toolkit</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">An interactive toolkit for English and Arabic Natural Language Processing.</p>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- SIDEBAR ----------------

st.sidebar.title("⚙️ Settings")

language = st.sidebar.selectbox(
    "Choose Language",
    ["English", "Arabic"]
)

st.sidebar.divider()

st.sidebar.markdown("### 🛠️ Technologies")
st.sidebar.write("Python")
st.sidebar.write("NLTK")
st.sidebar.write("spaCy")
st.sidebar.write("PyArabic")
st.sidebar.write("Scikit-learn")
st.sidebar.write("Streamlit")

st.sidebar.divider()
st.sidebar.caption("Developed by Ahmed Sobh")


# ---------------- INPUT ----------------

st.subheader("📝 Enter Your Text")

if language == "English":
    placeholder = "Example: Natural Language Processing is an interesting field..."
    operations = [
        "Text Cleaning",
        "Tokenization",
        "Stop Words Removal",
        "Stemming",
        "Lemmatization",
        "Word Frequency",
        "TF-IDF",
        "POS Tagging"
    ]
else:
    placeholder = "مثال: معالجة اللغات الطبيعية مجال مهم في الذكاء الاصطناعي..."
    operations = [
        "Arabic Normalization",
        "Tokenization",
        "Stop Words Removal",
        "Arabic Preprocessing",
        "Word Frequency",
        "TF-IDF"
    ]


input_method = st.radio(
    "Choose Input Method",
    ["Write Text", "Upload TXT File"],
    horizontal=True
)

if input_method == "Write Text":
    text_input = st.text_area(
        "Enter your text here:",
        height=180,
        placeholder=placeholder
    )

else:
    uploaded_file = st.file_uploader(
        "Upload a TXT file",
        type=["txt"]
    )

    if uploaded_file is not None:
        try:
            text_input = uploaded_file.getvalue().decode("utf-8-sig")
            st.success(f"File uploaded: {uploaded_file.name}")
            st.caption(f"File size: {uploaded_file.size / 1024:.2f} KB")
            st.text_area(
                "File Content Preview",
                value=text_input,
                height=180,
                disabled=True
            )
        except UnicodeDecodeError:
            st.error("Unable to read this file encoding.")
            text_input = ""
    else:
        text_input = ""


operation = st.selectbox(
    "Choose NLP Operation",
    operations
)

run_button = st.button(
    "🚀 Analyze Text",
    type="primary",
    use_container_width=True
)

# ---------------- TEXT STATISTICS ----------------

def get_text_statistics(text):
    words = text.split()
    sentences = [
        s for s in text.replace("!", ".").replace("?", ".").split(".")
        if s.strip()
    ]

    return {
        "Words": len(words),
        "Sentences": len(sentences),
        "Characters": len(text),
        "Characters (No Spaces)": len(text.replace(" ", "").replace("\n", "")),
        "Average Word Length": round(
            sum(len(word) for word in words) / len(words), 2
        ) if words else 0
    }


if text_input.strip():
    stats = get_text_statistics(text_input)

    st.subheader("📊 Text Statistics")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Words", stats["Words"])
    col2.metric("Sentences", stats["Sentences"])
    col3.metric("Characters", stats["Characters"])
    col4.metric("No Spaces", stats["Characters (No Spaces)"])
    col5.metric("Avg Word Length", stats["Average Word Length"])

    st.divider()


# ---------------- ANALYSIS ----------------

if run_button:

    if not text_input.strip():
        st.warning("Please enter some text first.")

    else:
        st.divider()
        st.subheader("📊 Analysis Results")

        try:

            # ========== ENGLISH ==========

            if language == "English":

                cleaned = clean_text(text_input)
                tokens = word_tokenization(cleaned)

                if operation == "Text Cleaning":

                    st.success("Text Cleaning Completed")
                    st.write(cleaned)

                elif operation == "Tokenization":

                    st.metric("Total Words", len(tokens))
                    st.write(tokens)

                elif operation == "Stop Words Removal":

                    filtered = remove_stopwords(tokens)

                    st.metric("Words After Filtering", len(filtered))
                    st.write(filtered)

                elif operation == "Stemming":

                    filtered = remove_stopwords(tokens)
                    stemmed = stemming(filtered)

                    st.write("### Stemmed Words")
                    st.write(stemmed)

                elif operation == "Lemmatization":

                    lemmas = lemmatization(text_input)

                    st.write("### Lemmatized Words")
                    st.write(lemmas)

                elif operation == "Word Frequency":

                    filtered = remove_stopwords(tokens)
                    frequencies = word_frequency(filtered)

                    if frequencies:
                        df = pd.DataFrame(
                            frequencies,
                            columns=["Word", "Frequency"]
                        )

                        st.dataframe(df, use_container_width=True)

                        st.bar_chart(
                            df.set_index("Word").head(15)
                        )
                    else:
                        st.info("No words available for analysis.")

                elif operation == "TF-IDF":

                    documents = [
                        line.strip()
                        for line in text_input.splitlines()
                        if line.strip()
                    ]

                    if not documents:
                        documents = [text_input]

                    words, matrix = calculate_tfidf(documents)

                    if words and matrix:
                        df = pd.DataFrame(
                            matrix,
                            columns=words,
                            index=[
                                f"Document {i + 1}"
                                for i in range(len(matrix))
                            ]
                        )

                        st.dataframe(df, use_container_width=True)
                        st.bar_chart(df.T)
                    else:
                        st.warning(
                            "Not enough valid words to calculate TF-IDF."
                        )

                elif operation == "POS Tagging":

                    tags = pos_tagging(text_input)

                    df = pd.DataFrame(tags)

                    st.dataframe(df, use_container_width=True)

            # ========== ARABIC ==========

            else:

                normalized = normalize_arabic(text_input)
                tokens = word_tokenization(normalized)

                if operation == "Arabic Normalization":

                    st.success("Arabic Normalization Completed")
                    st.write(normalized)

                elif operation == "Tokenization":

                    st.metric("Total Words", len(tokens))
                    st.write(tokens)

                elif operation == "Stop Words Removal":

                    filtered = remove_arabic_stopwords(normalized)

                    st.metric("Words After Filtering", len(filtered))
                    st.write(filtered)

                elif operation == "Arabic Preprocessing":

                    processed = arabic_preprocessing(text_input)

                    st.success("Arabic Preprocessing Completed")
                    st.write(processed)

                elif operation == "Word Frequency":

                    filtered = arabic_preprocessing(text_input)
                    frequencies = word_frequency(filtered)

                    if frequencies:
                        df = pd.DataFrame(
                            frequencies,
                            columns=["Word", "Frequency"]
                        )

                        st.dataframe(df, use_container_width=True)
                        st.bar_chart(df.set_index("Word").head(15))
                    else:
                        st.info("No words available for analysis.")

                elif operation == "TF-IDF":

                    documents = [
                        line.strip()
                        for line in text_input.splitlines()
                        if line.strip()
                    ]

                    if not documents:
                        documents = [text_input]

                    processed_documents = [
                        " ".join(arabic_preprocessing(doc))
                        for doc in documents
                    ]

                    words, matrix = calculate_tfidf(
                        processed_documents
                    )

                    if words and matrix:
                        df = pd.DataFrame(
                            matrix,
                            columns=words,
                            index=[
                                f"Document {i + 1}"
                                for i in range(len(matrix))
                            ]
                        )

                        st.dataframe(df, use_container_width=True)
                        st.bar_chart(df.T)
                    else:
                        st.warning(
                            "Not enough valid words to calculate TF-IDF."
                        )

        except Exception as error:
            st.error(f"Something went wrong: {error}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Bilingual NLP Toolkit | English & Arabic | dev : ahmed sobh ❤️"
)
