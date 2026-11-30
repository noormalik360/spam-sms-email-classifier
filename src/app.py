
import streamlit as st
import joblib
import os

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "spam_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Guard | Noor Fatima",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 3. CUSTOM CSS AND DESIGN
# ==========================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #172554,
        #312e81
    );
    color: white;
}

/* Main container */

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Header */

.brand {
    text-align: center;
    color: #67e8f9;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 4px;
}

.hero-title {
    text-align: center;
    color: white;
    font-size: 36px;
    font-weight: 800;
    margin-top: 10px;
}

.hero-subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Section heading */

.section-heading {
    color: #67e8f9;
    font-size: 23px;
    font-weight: bold;
}

/* Input field */

.stTextArea textarea {
    background-color: #ffffff !important;
    color: #172554 !important;
    border: 2px solid #818cf8 !important;
    border-radius: 12px !important;
    font-size: 15px !important;
}

label {
    color: #e2e8f0 !important;
}

/* Main button */

div.stButton > button {
    background: linear-gradient(
        90deg,
        #4f46e5,
        #9333ea
    );
    color: white;
    border: none;
    border-radius: 12px;
    height: 52px;
    font-size: 16px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #6366f1,
        #a855f7
    );
    color: white;
    border: none;
}

/* Spam result */

.spam-result {
    background: linear-gradient(
        135deg,
        #7f1d1d,
        #991b1b
    );
    border: 2px solid #ef4444;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
    margin: 15px 0;
    color: white;
}

/* Ham result */

.ham-result {
    background: linear-gradient(
        135deg,
        #14532d,
        #166534
    );
    border: 2px solid #22c55e;
    border-radius: 16px;
    padding: 25px;
    text-align: center;
    margin: 15px 0;
    color: white;
}

/* Result heading */

.result-title {
    font-size: 27px;
    font-weight: 800;
    color: white;
}

.result-description {
    color: #f1f5f9;
    font-size: 14px;
    margin-top: 10px;
}

/* Information cards */

.info-card {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 14px;
    padding: 20px;
    text-align: center;
}

.info-card h3 {
    color: #67e8f9;
    font-size: 18px;
}

.info-card p {
    color: #cbd5e1;
    font-size: 13px;
}

/* Footer styling */

.footer-label {
    color: #67e8f9;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: bold;
}

.footer-name {
    color: white;
    font-size: 27px;
    font-weight: 800;
}

.footer-role {
    color: #c4b5fd;
    font-size: 15px;
    font-weight: 600;
}

/* Dividers */

hr {
    border-color: rgba(255,255,255,0.15);
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


try:

    model, vectorizer = load_model()

except Exception as error:

    st.error("Unable to load the trained model.")
    st.code(str(error))
    st.stop()


# ==========================================
# 5. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="brand">AI GUARD | MACHINE LEARNING</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-title">Spam SMS & Email Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-subtitle">'
    'Intelligent Message Detection Powered by Artificial Intelligence'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 6. MESSAGE INPUT
# ==========================================

st.markdown(
    '<div class="section-heading">Analyze Your Message</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter your SMS or email message below to identify "
    "whether it is Spam or a legitimate message."
)

message = st.text_area(
    "Your Message",
    placeholder="Type or paste your message here...",
    height=170,
    key="message_input"
)


# ==========================================
# 7. PREDICTION SYSTEM
# ==========================================

if st.button("Analyze Message", use_container_width=True):

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        try:

            # TF-IDF transformation

            transformed_message = vectorizer.transform([message])

            # Model prediction

            prediction = model.predict(transformed_message)[0]

            # Prediction probabilities

            probabilities = model.predict_proba(
                transformed_message
            )[0]

            confidence = max(probabilities) * 100

            st.divider()

            st.subheader("Analysis Result")

            # SPAM RESULT

            if prediction == 1:

                st.markdown("""
                <div class="spam-result">
                    <div style="font-size: 48px;">⚠️</div>
                    <div class="result-title">
                        SPAM DETECTED
                    </div>
                    <div class="result-description">
                        This message has been classified as spam.
                        Be careful before clicking links or responding.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # HAM RESULT

            else:

                st.markdown("""
                <div class="ham-result">
                    <div style="font-size: 48px;">✓</div>
                    <div class="result-title">
                        LEGITIMATE MESSAGE
                    </div>
                    <div class="result-description">
                        This message has been classified as Ham.
                        It appears to be a legitimate message.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Confidence score

            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

            st.progress(confidence / 100)

        except Exception as error:

            st.error("Prediction failed.")
            st.code(str(error))


# ==========================================
# 8. ABOUT THE APPLICATION
# ==========================================

st.divider()

st.markdown(
    '<div class="section-heading">About This Application</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="info-card">
        <h3>Machine Learning</h3>
        <p>Multinomial Naive Bayes Classification</p>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="info-card">
        <h3>Text Processing</h3>
        <p>TF-IDF Vectorization</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# 9. PROFESSIONAL DEVELOPER FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer-label">PROJECT DEVELOPER</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="footer-name">Noor Fatima</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="footer-role">Founder & Developer</div>',
    unsafe_allow_html=True
)

st.caption(
    "Artificial Intelligence & Machine Learning"
)

st.caption(
    "Built with Python, Scikit-learn and Streamlit"
)

st.divider()

st.caption(
    "© 2026 Noor Fatima. All Rights Reserved."
)
