"""
=============================================================
 TEXT SENTIMENT CLASSIFIER (Normal Emotion Generator)
 Using PyTorch & Hugging Face Transformers
=============================================================

 Goal: Just predict the sentiment (Positive / Negative) of a 
       given text. Clean and simple!
=============================================================
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the Pre-trained Model
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

# The model's label mapping
LABELS = {0: "Negative 😞", 1: "Positive 😊"}
print("Model loaded successfully!\n")

def predict_sentiment(text):
    """Predict sentiment for a single text. Returns (label, confidence%)."""
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**encoded)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)
    return LABELS[pred.item()], confidence.item() * 100

def predict_batch(texts):
    """Predict sentiment for a batch of texts at once."""
    encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**encoded)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    confidences, preds = torch.max(probs, dim=1)
    
    results = []
    for text, pred, conf in zip(texts, preds, confidences):
        results.append((text, LABELS[pred.item()], conf.item() * 100))
    return results

if __name__ == "__main__":
    # ── Demo 1: Batch prediction ──
    print("=" * 60)
    print("  BATCH PREDICTION — Multiple Sentences")
    print("=" * 60)

    sample_texts = [
        "This movie is amazing",
        "Worst experience ever, very disappointed.",
        "The weather is okay today.",
        "Absolutely brilliant performance!",
    ]

    results = predict_batch(sample_texts)
    print(f"{'Text':<45} {'Sentiment':<15} {'Confidence'}")
    print(f"{'─' * 45} {'─' * 15} {'─' * 10}")
    for text, label, conf in results:
        print(f"{text:<45} {label:<15} {conf:.1f}%")
    print()

    # ── Demo 2: Interactive mode ──
    print("=" * 60)
    print("  INTERACTIVE MODE")
    print("  Type a sentence to analyze its sentiment.")
    print("  Type 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n📝 Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break

        label, conf = predict_sentiment(user_input)
        print(f"→ {label}  (Confidence: {conf:.1f}%)")
