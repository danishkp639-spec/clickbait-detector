import streamlit as st
import pandas as pd
import string

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Clickbait Detector",
    page_icon="📰",
    layout="centered"
)

# -----------------------------
# TITLE
# -----------------------------
st.title("📰 Clickbait Detection System")
st.markdown("### Detect whether a headline is clickbait or not")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return pd.DataFrame({
        'text': [
            "You won't believe what happened next",
            "Top 10 secrets doctors don't tell you",
            "Government announces new policy",
            "Stock market reaches all-time high",
            "This trick will change your life forever",
            "Scientists discover new species"
        ],
        'label': [1, 1, 0, 0, 1, 0]  # 1 = Clickbait, 0 = Not
    })

data = load_data()

# -----------------------------
# PREPROCESS
# -----------------------------
stop_words = set(ENGLISH_STOP_WORDS)

def preprocess(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data['text'] = data['text'].apply(preprocess)

# -----------------------------
# TRAIN MODEL
# -----------------------------
@st.cache_resource
def train_model(data):
    X = data['text']
    y = data['label']

    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=200)
    model.fit(X_vec, y)

    return model, vectorizer

model, vectorizer = train_model(data)

# -----------------------------
# USER INPUT
# -----------------------------
user_input = st.text_area(
    "✍️ Enter a news headline:",
    placeholder="Example: You won't believe what happened next..."
)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔍 Analyze Headline"):
    
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a headline")
    else:
        processed = preprocess(user_input)
        vec = vectorizer.transform([processed])

        prediction = model.predict(vec)[0]
        probability = model.predict_proba(vec)[0]

        st.divider()

        if prediction == 1:
            st.error(f"🔴 Clickbait\n\nConfidence: {round(probability[1]*100, 2)}%")
        else:
            st.success(f"🟢 Not Clickbait\n\nConfidence: {round(probability[0]*100, 2)}%")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("📌 About")
st.sidebar.info(
    "This app detects clickbait headlines using NLP.\n\n"
    "Model: Logistic Regression\n"
    "Technique: TF-IDF"
)

st.sidebar.markdown("### 💡 Example Inputs")
st.sidebar.write("- You won't believe this trick!")
st.sidebar.write("- Government releases new policy")