import streamlit as st
import os
import sys

# Add src to python path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from predict import load_objects, predict_news

def main():
    st.set_page_config(page_title="AI Fake News Detector", page_icon="📰", layout="centered")
    
    # Add some custom CSS for styling
    st.markdown("""
        <style>
        .stTextArea textarea {
            font-size: 16px;
        }
        .fake-result {
            color: #d9534f;
            font-size: 24px;
            font-weight: bold;
            padding: 10px;
            border: 2px solid #d9534f;
            border-radius: 5px;
            text-align: center;
        }
        .real-result {
            color: #5cb85c;
            font-size: 24px;
            font-weight: bold;
            padding: 10px;
            border: 2px solid #5cb85c;
            border-radius: 5px;
            text-align: center;
        }
        </style>
    """, unsafe_allow_html=True)
    
    st.title("📰 AI Fake News Detector")
    st.markdown("Enter the text of a news article below to predict whether it is **FAKE** or **REAL**.")
    
    model, vectorizer = load_objects()
    
    if model is None or vectorizer is None:
        st.warning("Model and Vectorizer not found!")
        st.info("You need to train the model first. Place `news.csv` in `data/` and run `python src/train_model.py`.")
        return
        
    # User Input
    news_input = st.text_area("News Article Content", height=200, placeholder="Paste news article content here...")
    
    # Prediction Button
    if st.button("Predict"):
        if not news_input.strip():
            st.error("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing text..."):
                prediction, probability = predict_news(news_input, model, vectorizer)
                
                st.markdown("### Prediction Result")
                
                # Format output
                if str(prediction).upper() == "FAKE":
                    st.markdown('<div class="fake-result">🚨 FAKE NEWS</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="real-result">✅ REAL NEWS</div>', unsafe_allow_html=True)
                    
                st.info(f"**Confidence (Probability):** {probability * 100:.2f}%")
                
if __name__ == "__main__":
    main()
