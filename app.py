import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Set up the page layout
st.set_page_config(page_title="AI Sentiment Analyzer", page_icon="🎭", layout="centered")

# Use st.cache_resource so it only downloads/loads the heavy model ONCE
@st.cache_resource
def load_model():
    MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model

# Display loading state
with st.spinner("Loading AI Model into Memory (takes a second)..."):
    tokenizer, model = load_model()

LABELS = {0: "Negative 😞", 1: "Positive 😊"}

# ---- USER INTERFACE ----
st.title("🎭 AI Sentiment Analyzer")
st.markdown("Type a sentence below and let the AI predict if it's **Positive** or **Negative**.")

# Input box
user_text = st.text_area("Your text:", placeholder="The customer service was excellent today!", height=120)

# Main action button
if st.button("Predict Sentiment 🧠", use_container_width=True):
    if not user_text.strip():
        st.warning("Please type a sentence first!")
    else:
        # Step 4-6 from our explainer, but done behind the scenes!
        encoded = tokenizer(user_text, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**encoded)
            
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        confidence, pred = torch.max(probs, dim=1)
        
        label = LABELS[pred.item()]
        conf_pct = confidence.item() * 100
        
        # Display the output beautifully
        st.markdown("---")
        if pred.item() == 1:
            st.success(f"### Prediction: {label}")
        else:
            st.error(f"### Prediction: {label}")
            
        st.info(f"**Confidence Level:** {conf_pct:.2f}%")
