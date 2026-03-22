"""
=============================================================
 SENTIMENT EXPLAINER: HOW TEXT BECOMES NUMBERS
=============================================================

 Goal: Walk through each stage of the text → prediction 
       pipeline, printing the intermediate representations 
       so you can SEE how the model processes text.
=============================================================
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the Pre-trained Model
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

print("Loading model for explainer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

# The model's label mapping
LABELS = {0: "Negative 😞", 1: "Positive 😊"}
print("Model loaded successfully!\n")

def show_text_to_numbers(text):
    print("=" * 60)
    print("  STEP-BY-STEP: TEXT → NUMBERS → PREDICTION")
    print("=" * 60)

    # ── Step 1: Raw Text ──
    print(f"\n📝 STEP 1 — Raw Text:")
    print(f"\"{text}\"\n")

    # ── Step 2: Tokenization ──
    tokens = tokenizer.tokenize(text)
    print(f"🔤 STEP 2 — Tokenization (text → tokens):")
    print(f"The tokenizer splits text into subword pieces.")
    print(f"Tokens: {tokens}\n")

    # ── Step 3: Token IDs ──
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    print(f"🔢 STEP 3 — Token IDs (tokens → numbers):")
    print(f"Each token maps to a unique integer in the vocabulary.")
    print(f"Token IDs: {token_ids}")
    print(f"Mapping:")
    for token, tid in zip(tokens, token_ids):
        print(f"  '{token}' → {tid}")
    print()

    # ── Step 4: Full Encoding ──
    encoded = tokenizer(text, return_tensors="pt")
    print(f"📦 STEP 4 — Full Encoding (adding special tokens):")
    print(f"[CLS] is added at start, [SEP] at end.")
    print(f"Input IDs:      {encoded['input_ids'].tolist()[0]}")
    print(f"Attention Mask: {encoded['attention_mask'].tolist()[0]}")
    all_tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])
    print(f"Decoded Tokens: {all_tokens}\n")

    # ── Step 5: Model Inference ──
    with torch.no_grad():
        outputs = model(**encoded)
        logits = outputs.logits

    print(f"🧠 STEP 5 — Model Inference (numbers → logits):")
    print(f"The model processes token IDs through its layers.")
    print(f"Raw Logits: {logits.tolist()[0]}")
    print(f"  Index 0 (Negative): {logits[0][0].item():.4f}")
    print(f"  Index 1 (Positive): {logits[0][1].item():.4f}\n")

    # ── Step 6: Prediction ──
    probabilities = torch.nn.functional.softmax(logits, dim=1)
    confidence, predicted_class = torch.max(probabilities, dim=1)
    
    label = LABELS[predicted_class.item()]
    conf_pct = confidence.item() * 100

    print(f"🎯 STEP 6 — Final Prediction:")
    print(f"Probabilities: {probabilities.tolist()[0]}")
    print(f"  Negative: {probabilities[0][0].item() * 100:.1f}%")
    print(f"  Positive: {probabilities[0][1].item() * 100:.1f}%\n")
    print(f"╔══════════════════════════════════════╗")
    print(f"║  Prediction: {label:<23} ║")
    print(f"║  Confidence: {conf_pct:.1f}%{' ' * (19 - len(str(round(conf_pct, 1))))}║")
    print(f"╚══════════════════════════════════════╝\n")

if __name__ == "__main__":
    # You can change this sentence to anything you want!
    show_text_to_numbers("This movie is amazing")
