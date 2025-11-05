# ==========================================
# FAQ Chatbot using NLP (by Ankita's Project)
# ==========================================

import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# -------------------------------
# Step 1: FAQ Data
# -------------------------------
faqs = {
    "What are your working hours?": "We are open from 9 AM to 6 PM, Monday to Saturday.",
    "How can I reset my password?": "Click on 'Forgot Password' on the login page and follow the instructions.",
    "Where is your office located?": "Our office is located in Bengaluru, India.",
    "How can I contact support?": "You can reach our support team via email at support@example.com.",
    "What payment methods do you accept?": "We accept UPI, credit cards, and net banking.",
    "Do you offer refunds?": "Yes, refunds are available within 7 days of purchase according to our refund policy."
}

# -------------------------------
# Step 2: Text Preprocessing
# -------------------------------
def preprocess(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    return ' '.join(tokens)

faq_questions = list(faqs.keys())
processed_questions = [preprocess(q) for q in faq_questions]

# -------------------------------
# Step 3: Vectorization
# -------------------------------
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# -------------------------------
# Step 4: Similarity Matching
# -------------------------------
def get_best_response(user_query):
    user_query_processed = preprocess(user_query)
    user_vector = vectorizer.transform([user_query_processed])
    similarity = cosine_similarity(user_vector, faq_vectors)
    best_match_index = similarity.argmax()
    best_match_score = similarity[0][best_match_index]

    if best_match_score < 0.3:
        return "Sorry, I couldn't find an exact match. Could you please rephrase your question?"
    return faqs[faq_questions[best_match_index]]

# -------------------------------
# Step 5: Streamlit Chat UI
# -------------------------------
st.set_page_config(page_title="FAQ Chatbot", page_icon="💬", layout="centered")
st.title("💬 FAQ Chatbot")
st.markdown("Ask me anything about our services!")

user_input = st.text_input("Your Question:")
if st.button("Get Answer"):
    if user_input.strip() == "":
        st.warning("Please enter a question first!")
    else:
        response = get_best_response(user_input)
        st.success(f"**Chatbot:** {response}")

st.markdown("---")
st.caption("🤖 Built using Python, NLTK, and Scikit-learn")
