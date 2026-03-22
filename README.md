# Text Sentiment Classifier Mini Project 🎭

A beginner-friendly Natural Language Processing (NLP) mini-project built with **PyTorch** and **Hugging Face Transformers**. This project demonstrates how to classify text sentiment (Positive 😊 or Negative 😞) using a pre-trained `DistilBERT` model.

The primary goal of this project is to understand **how text becomes numbers** (Tokenization → Token IDs → Embeddings → Logits → Prediction) before being processed by a neural network.

---

## 📂 Project Structure

- **`sentiment_classifier.py`** — A cleanly written emotion generator that takes sentences and instantly outputs their predicted sentiment and confidence levels. Includes both batch processing and an interactive terminal mode.
- **`sentiment_explainer.py`** — An educational script that walks through the *exact mathematical process* of text-to-numbers line by line. It prints out the Tokens, Token IDs, Special Tokens (`[CLS]`, `[SEP]`), Attention Masks, Raw Logits, and Softmax Probabilities.
- **`HOW_IT_WORKS.md`** — A detailed markdown guide explaining the high-level concepts of Transformers, tokenization, and embeddings with visual flow diagrams.

---

## 🛠️ Installation

1. Clone the repository and navigate into the directory:
   ```bash
   git clone https://github.com/manikandan7774/sentiment-classifier-pytorch.git
   cd sentiment-classifier-pytorch
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage

### 1. Normal Emotion Generator
To just predict the sentiment of text (includes interactive mode):
```bash
python sentiment_classifier.py
```

### 2. The Step-by-Step Explainer
To see exactly how the model processes text under the hood:
```bash
python sentiment_explainer.py
```
> *This script will break down the sentence into IDs and arrays so you can see the matrix math happening in real-time!*

---

## 🧠 Technologies Used
- **Python 3**
- **PyTorch** (for tensor operations)
- **Hugging Face Transformers**
- Model: `distilbert-base-uncased-finetuned-sst-2-english`
