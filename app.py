# ----------------------------------------------------------
# FAKE NEWS DETECTION – STREAMLIT APP
# Models: Logistic Regression and Naive Bayes
#Author: Trivenee Badgujar
# ----------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

# Increase global font sizes (textarea + markdown + labels)
st.markdown("""
    <style>
    textarea {
        font-size: 30px !important;
    }
    p, label, .stMarkdown {
        font-size: 30px !important;
    }
    </style>
""", unsafe_allow_html=True)


# Load dataset
df = pd.read_csv("fake_and_real_news_dataset.csv")
df = df[['text', 'label']]
df['label'] = df['label'].map({'REAL': 1, 'FAKE': 0})

# -----------------------------------------
# TEXT CLEANING
# -----------------------------------------
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

# -----------------------------------------
# TRAIN TEST SPLIT + TF-IDF
# -----------------------------------------
X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# -----------------------------------------
# TRAIN MODELS
# -----------------------------------------
lr_model = LogisticRegression(max_iter=2000)
lr_model.fit(X_train_tfidf, y_train)

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

# -----------------------------------------
# STREAMLIT UI
# -----------------------------------------
st.title("📰 Fake News Detection System")
st.write("Enter any news headline or article, and the model will tell you whether it is **REAL or FAKE**.")

user_input = st.text_area("Enter News Text Here:", height=200)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(user_input)
        vector = tfidf.transform([cleaned])

        lr_pred = lr_model.predict(vector)[0]
        nb_pred = nb_model.predict(vector)[0]

        # Convert numeric prediction to REAL/FAKE
        lr_result = "REAL" if lr_pred == 1 else "FAKE"
        nb_result = "REAL" if nb_pred == 1 else "FAKE"

        st.subheader("🔍 Prediction Results")
        st.write(f"**Logistic Regression Model:**  🟢 {lr_result}" if lr_result=="REAL" else f"**Logistic Regression Model:** 🔴 {lr_result}")
        st.write(f"**Naive Bayes Model:**  🟢 {nb_result}" if nb_result=="REAL" else f"**Naive Bayes Model:** 🔴 {nb_result}")

        st.success("Prediction completed successfully!")

# -----------------------------------------
# Sidebar Section (Point-wise + Author)
# -----------------------------------------
# Clean & Professional Sidebar
st.sidebar.markdown("""
<style>
.sidebar-title {
    font-size: 22px;
    font-weight: 700;
    padding-bottom: 8px;
}
.sidebar-subtitle {
    font-size: 18px;
    font-weight: 600;
    margin-top: 10px;
}
.sidebar-text {
    font-size: 16px;
    line-height: 1.5;
}
.sidebar-list {
    font-size: 16px;
    margin-left: 15px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------
# About Project (NEAT + SAME SIZE)
# -------------------------------------
st.sidebar.markdown("<div class='sidebar-title'>About Project</div>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div class='sidebar-subtitle'>📰 Fake News Detection System</div>

<div class='sidebar-text'>This project includes:</div>

<ol class='sidebar-list'>
    <li>NLP-based text preprocessing</li>
    <li>TF-IDF feature extraction</li>
    <li>Logistic Regression model</li>
    <li>Naive Bayes classifier</li>
    <li>REAL/FAKE news prediction</li>
</ol>

<hr>
""", unsafe_allow_html=True)

# -------------------------------------
# About Author (NEAT + SAME SIZE)
# -------------------------------------
st.sidebar.markdown("<div class='sidebar-title'>👤 About Author</div>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div class='sidebar-text'>
<b>Name:</b> Trivenee Badgujar <br>
<b>Field:</b> Computer Engineering <br>
<b>Skills:</b> Python, ML, NLP, Data Science, React, HTML-CSS <br>
<b>Interests:</b> AI/ML, Frontend, Projects, Innovation  
</div>

<hr>
""", unsafe_allow_html=True)
