# 🧠 How the Sentiment Classifier Works

## The Big Picture

```
"This movie is amazing" → [ TOKENIZER ] → [ MODEL ] → Positive 😊
```

The model can't read text — it only understands **numbers**. So we need a pipeline to convert text into numbers, run them through the model, and interpret the output.

---

## The Text → Numbers Pipeline

### Step 1: Tokenization (Text → Tokens)

The **tokenizer** splits text into smaller pieces called **tokens**. These aren't always full words — complex words get broken into subwords:

```
"This movie is amazing"  →  ["this", "movie", "is", "amazing"]

"unbelievable"           →  ["un", "##believ", "##able"]
```

> The `##` prefix means "this is a continuation of the previous word."

**Why subwords?** A vocabulary of 30,000 subwords can represent *any* word, even ones never seen during training.

---

### Step 2: Token IDs (Tokens → Numbers)

Each token is mapped to a **unique integer** using a vocabulary dictionary:

```
"this"    → 2023
"movie"   → 3185
"is"      → 2003
"amazing" → 6429
```

The tokenizer also adds **special tokens**:
- `[CLS]` (ID 101) — Placed at the start. The model uses this token's output for classification.
- `[SEP]` (ID 102) — Marks the end of the sentence.

```
Final IDs: [101, 2023, 3185, 2003, 6429, 102]
             ↑                              ↑
           [CLS]                          [SEP]
```

---

### Step 3: Embeddings (IDs → Vectors)

Each token ID is converted into a **768-dimensional vector** (a list of 768 numbers). This is the model's internal representation of that token's meaning:

```
2023 ("this")    → [0.12, -0.34, 0.56, ..., 0.78]   (768 numbers)
3185 ("movie")   → [0.45, 0.23, -0.67, ..., 0.11]   (768 numbers)
```

> These embedding vectors capture semantic meaning — similar words have similar vectors.

---

### Step 4: Transformer Layers (Understanding Context)

The embedding vectors pass through **6 transformer layers** (in DistilBERT). Each layer:

1. **Attention** — Each token looks at every other token to understand context. "amazing" in "This movie is amazing" means something different than "amazing" in "amazing disaster."
2. **Feed-forward** — Processes the attended information.

```
Layer 1: Basic word understanding
Layer 2: Phrase-level understanding
Layer 3: Sentence-level patterns
...
Layer 6: High-level sentiment features
```

---

### Step 5: Classification Head (Vectors → Logits)

The `[CLS]` token's final vector (which now encodes the meaning of the *entire sentence*) is passed through a **classification head** — a simple linear layer:

```
[CLS] vector (768 numbers) → Linear Layer → 2 logits

Logits: [-3.47, 3.89]
          ↑        ↑
       Negative  Positive
```

**Logits** are raw, unnormalized scores. Higher = more likely.

---

### Step 6: Softmax (Logits → Probabilities)

**Softmax** converts logits into probabilities that sum to 1:

```
Logits:        [-3.47,  3.89]
Probabilities: [0.06,   0.94]  → 6% Negative, 94% Positive
```

The formula:

```
probability_i = e^(logit_i) / sum(e^(logit_j) for all j)
```

---

### Step 7: Prediction

Pick the class with the highest probability:

```
Prediction: Positive 😊 (Confidence: 94%)
```

---

## Complete Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    SENTIMENT CLASSIFIER                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   "This movie is amazing"                    ← Raw Text     │
│           │                                                  │
│           ▼                                                  │
│   ["this", "movie", "is", "amazing"]         ← Tokens       │
│           │                                                  │
│           ▼                                                  │
│   [101, 2023, 3185, 2003, 6429, 102]         ← Token IDs    │
│           │                                                  │
│           ▼                                                  │
│   [[0.12, -0.34, ...], [0.45, ...], ...]     ← Embeddings   │
│           │                                                  │
│           ▼                                                  │
│   ┌─── Transformer Layers (x6) ───┐                         │
│   │  Attention → Feed-Forward      │                         │
│   └────────────────────────────────┘         ← Context       │
│           │                                                  │
│           ▼                                                  │
│   [-3.47, 3.89]                              ← Logits       │
│           │                                                  │
│           ▼                                                  │
│   [0.06, 0.94]                               ← Probabilities│
│           │                                                  │
│           ▼                                                  │
│   Positive 😊 (94%)                          ← Prediction   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## Key Concepts Summary

| Concept | What It Does | Analogy |
|---------|-------------|---------|
| **Tokenizer** | Splits text into subword tokens | Breaking a sentence into puzzle pieces |
| **Token IDs** | Maps tokens to integers | Looking up words in a numbered dictionary |
| **Embeddings** | Converts IDs to meaning vectors | Placing words in a "meaning space" |
| **Attention** | Tokens look at each other for context | Reading the whole sentence to understand each word |
| **Logits** | Raw prediction scores | Unnormalized exam scores |
| **Softmax** | Converts logits to probabilities | Grading on a curve (scores sum to 100%) |

---

## The Model We Use

**DistilBERT** (`distilbert-base-uncased-finetuned-sst-2-english`)

- **Base**: BERT (Bidirectional Encoder Representations from Transformers)
- **Distilled**: 40% smaller, 60% faster, retains 97% of BERT's performance
- **Fine-tuned on**: SST-2 (Stanford Sentiment Treebank — movie reviews)
- **Vocabulary size**: ~30,522 tokens
- **Hidden size**: 768 dimensions
- **Layers**: 6 transformer blocks
- **Parameters**: ~67 million
