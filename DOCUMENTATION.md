# RecFormer - Technical Documentation

> **Text Is All You Need: Learning Language Representations for Sequential Recommendation** (KDD 2023)

This document explains **what** RecFormer is, **how** it works at every level (architecture, data flow, training, inference), and **why** each design decision was made.

---

## Table of Contents

1. [What is RecFormer?](#1-what-is-recformer)
2. [Why RecFormer?](#2-why-recformer)
3. [Architecture Deep Dive](#3-architecture-deep-dive)
4. [Data Representation](#4-data-representation)
5. [Tokenization](#5-tokenization)
6. [Pretraining](#6-pretraining)
7. [Finetuning](#7-finetuning)
8. [Inference](#8-inference)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Visualization Notebook](#10-visualization-notebook)
11. [Project Structure](#11-project-structure)

---

## 1. What is RecFormer?

RecFormer is a **sequential recommendation** model that represents items as natural language (title, brand, category) and uses a **Longformer-based Transformer** to learn user preferences from interaction sequences.

**Core idea**: Instead of learning item IDs as embeddings (like SASRec, BERT4Rec), RecFormer treats each item as a sequence of text tokens from its attributes. This enables:
- Transfer learning across domains (items share vocabulary)
- Cold-start item handling (new items have text even without interactions)
- Richer item representations (semantic meaning from text)

## 2. Why RecFormer?

### Problem with ID-based Models

Traditional sequential recommendation models (SASRec, BERT4Rec, GRU4Rec) represent items as learnable embedding vectors indexed by item ID. This has fundamental limitations:

| Limitation | Why it matters |
|---|---|
| **No transfer** | Item embeddings are dataset-specific; a model trained on "Books" cannot be applied to "Electronics" |
| **Cold start** | New items with no interactions have random/untrained embeddings |
| **No semantics** | Item ID 42 carries no inherent meaning; the model must learn everything from interaction patterns |

### Why Language-based Representation?

- **Text is universal**: Every item has a title, brand, and category regardless of domain
- **Pretrained knowledge**: Leveraging a pretrained language model (Longformer) provides semantic understanding for free
- **Cross-domain transfer**: The same vocabulary/model can encode items across different product categories
- **Zero-shot capability**: A new item's text attributes can be encoded immediately without any training

### Why Longformer (not BERT)?

A user's interaction sequence can contain 50 items, each with ~20 tokens = 1000+ tokens total. Standard BERT has O(n^2) attention complexity and a 512-token limit. **Longformer** provides:
- **Efficient local attention** with O(n) complexity via sliding window
- **Global attention** on the `[CLS]` token to aggregate sequence-level information
- **4096-token capacity** to handle long interaction histories

---

## 3. Architecture Deep Dive

### 3.1 Model Components

RecFormer is built on three model classes defined in `recformer/models.py`:

#### RecformerModel (Base Encoder)

The core encoder that takes tokenized item sequences and produces hidden representations.

```
Input Tokens → RecformerEmbeddings → LongformerEncoder → RecformerPooler → Output
```

**Components:**
- `RecformerEmbeddings`: Combines 4 types of embeddings (see Section 3.2)
- `LongformerEncoder`: 12-layer Transformer with sliding-window attention (window=64)
- `RecformerPooler`: Extracts the `[CLS]` token representation as the sequence-level output

#### RecformerForPretraining (Pretraining Head)

Used during pretraining with two objectives:
- **Contrastive Learning (CL)**: Learns that a user's history and their next item should have similar representations
- **Masked Language Modeling (MLM)**: Predicts masked tokens to learn item text understanding

#### RecformerForSeqRec (Finetuning/Inference Head)

Used during finetuning and inference:
- Encodes user sequence → `pooler_output` (768-dim user representation)
- Computes cosine similarity against all item embeddings
- Applies temperature scaling (default `temp=0.05`) for sharper score distributions

### 3.2 Embedding Layer

The `RecformerEmbeddings` layer (`recformer/models.py:80-136`) sums four embedding types:

```
final_embedding = word_emb + position_emb + token_type_emb + item_position_emb
```

| Embedding | Source | Why |
|---|---|---|
| **Word Embedding** | Longformer pretrained vocabulary (50,265 tokens) | Semantic meaning of each token |
| **Position Embedding** | Absolute position in the flattened token sequence | Token ordering within the full sequence |
| **Token Type Embedding** | 4 types: `<s>`=0, key=1, value=2, `<pad>`=3 | Distinguish attribute keys from values |
| **Item Position Embedding** | Which item (0-50) the token belongs to | Group tokens by item and encode item ordering |

**Why item position embeddings?** Standard position embeddings only capture token-level order. Item position embeddings add a second hierarchy: which item each token belongs to. This tells the model "these tokens all describe the 3rd item the user interacted with."

### 3.3 Attention Mechanism

The Longformer attention has two patterns:

1. **Local (sliding window) attention** - window size 64 per layer. Each token attends to 64 neighboring tokens. This is efficient O(n) and captures local context within an item's attributes.

2. **Global attention** - Only the `[CLS]` token (position 0) has global attention. It attends to ALL tokens in the sequence. This is how the model aggregates information from the entire interaction history into a single representation.

**Why this design?** Within a single item's tokens, local attention is sufficient (a title token doesn't need to see tokens from 40 items ago). But the `[CLS]` token must see everything to form a holistic user representation.

### 3.4 Similarity Scoring

`RecformerForSeqRec.similarity_score` (`recformer/models.py:538-544`):

```python
cosine_similarity(user_repr, item_embedding) / temperature
```

- **Cosine similarity** normalizes both vectors, so scores reflect direction (not magnitude)
- **Temperature** (0.05) makes the distribution peakier — small differences in cosine similarity become large differences in score, enabling more confident top-K selection

---

## 4. Data Representation

### 4.1 Data Files

Each dataset folder (e.g., `finetune_data/Scientific/`) contains:

| File | Format | Description |
|---|---|---|
| `train.json` | `{user_id: [item_id, ...]}` | Training sequences (all but last 2 interactions) |
| `val.json` | `{user_id: [item_id]}` | Validation target (second-to-last interaction) |
| `test.json` | `{user_id: [item_id]}` | Test target (last interaction) |
| `smap.json` | `{asin: internal_id}` | Maps Amazon product IDs to integer IDs |
| `meta_data.json` | `{asin: {title, brand, category}}` | Item text attributes |

### 4.2 Data Split Strategy

For each user with interactions [i1, i2, ..., iN]:
- **Train**: [i1, i2, ..., i(N-2)]
- **Validation**: [i(N-1)]
- **Test**: [iN]

**Why leave-one-out?** This is the standard evaluation protocol for sequential recommendation. It simulates the real-world task: given all past interactions, predict the very next item.

### 4.3 Item Attributes

Each item has up to 3 text attributes (configured by `max_attr_num=3`):
- **title**: Product name
- **brand**: Manufacturer
- **category**: Product category path

**Why only 3 attributes?** More attributes increase sequence length per item, which means fewer items fit within the 1024-token limit. Three attributes (title, brand, category) provide sufficient semantic signal while keeping token counts manageable.

---

## 5. Tokenization

The `RecformerTokenizer` (`recformer/tokenization.py`) extends Longformer's BPE tokenizer with item-aware encoding.

### 5.1 Item Encoding

`encode_item(item)` processes a single item's attributes:

```
Item: {title: "Lab Safety Goggles", brand: "3M", category: "Scientific"}
     ↓
Tokens:  [Lab, Safety, Goggles, 3, M, Scientific]
Types:   [  1,      1,       1, 1, 1,         2 ]  (1=key, 2=value — simplified)
```

Each attribute's key tokens get type_id=1, value tokens get type_id=2, truncated to `max_attr_length=32` tokens per attribute.

### 5.2 Sequence Encoding

`encode(items)` processes a user's full interaction sequence:

1. **Reverse** the item order: most recent item first. **Why?** The `[CLS]` token is at position 0 (start). Placing the most recent item closest to `[CLS]` gives it the strongest attention signal, which makes sense because recent items are typically most predictive of the next item.

2. **Prepend** `[CLS]` token (BOS) at position 0

3. **Flatten** all items into a single token sequence with item position IDs:
```
[CLS] | item_N tokens (pos=1) | item_{N-1} tokens (pos=2) | ... | item_1 tokens (pos=K)
```

4. **Truncate** to `max_token_num=1024` tokens

5. **Set global attention** on `[CLS]` only

### 5.3 Batch Padding

`padding(item_batch)` pads all sequences in a batch to the same length:
- `input_ids` → pad with `pad_token_id`
- `item_position_ids` → pad with `max_item_embeddings - 1` (last position slot)
- `token_type_ids` → pad with 3 (pad type)
- `attention_mask` → pad with 0 (no attention on padding)
- `global_attention_mask` → pad with 0

---

## 6. Pretraining

### 6.1 Objectives

Pretraining uses two loss functions jointly:

#### Contrastive Learning (CL)

Given a user's sequence [i1, ..., iN]:
- **Anchor (a)**: Subsequence [i1, ..., i(k-1)] — the history
- **Positive (b)**: Item [ik] — the target item

Both are encoded by RecformerModel to get `z_a` and `z_b`. The loss is InfoNCE:

```
loss = CrossEntropy(cos_sim(z_a, z_b) / temp, labels)
```

Where `labels` are diagonal (each anchor matches its own positive). In distributed training, negatives come from other samples in the batch across all GPUs.

**Why contrastive?** It teaches the model that a user's history should be close to their next item in embedding space. The in-batch negatives provide efficient hard negative sampling.

#### Masked Language Modeling (MLM)

Random tokens in the sequence are masked (80% `[MASK]`, 10% random, 10% unchanged), and the model predicts the original tokens. Uses whole-word masking.

**Why MLM?** It forces the model to understand item text semantics. Without MLM, the model could learn to match items purely by surface-level patterns without understanding what "safety goggles" or "microscope" actually mean.

Total loss: `loss = CL_loss + 0.1 * MLM_loss`

### 6.2 Training Data Sampling

`PretrainDataCollatorWithPadding.sample_pairs` (`collator.py:54-68`):
- For each user sequence of length N
- Pick a random split point k ∈ [⌊(N-1)/2⌋, N-1]
- History = items[:k], Target = items[k]

**Why random split?** Data augmentation — each user generates multiple training pairs across epochs, teaching the model to predict from varying history lengths.

---

## 7. Finetuning

### 7.1 Two-Stage Training

The finetuning process in `finetune.py` uses a two-stage approach:

#### Stage 1: With Item Embedding Re-encoding

```python
for epoch in range(num_epochs):
    item_embeddings = encode_all_items(model.longformer, ...)  # re-encode every epoch
    model.init_item_embedding(item_embeddings)
    train_one_epoch(...)
    # Early stopping on val NDCG@10 (patience=5)
```

**Why re-encode?** As the Longformer weights update during training, the item embeddings (which were computed by the Longformer) become stale. Re-encoding ensures item embeddings reflect the current model state.

#### Stage 2: Frozen Item Embeddings

```python
model.load_state_dict(best_stage1_ckpt)
for epoch in range(num_epochs):
    # NO re-encoding — uses frozen embeddings from best stage 1
    train_one_epoch(...)
    # Early stopping (patience=3)
```

**Why freeze?** Stage 2 fine-tunes the model to make better predictions against stable item embeddings. This stabilizes training and often yields small additional improvements.

### 7.2 Training Objective

`RecformerForSeqRec.forward` with labels (`recformer/models.py:546-597`):

**Full softmax** (`finetune_negative_sample_size=-1`):
```
logits = cosine_sim(user_repr, ALL_item_embeddings) / temp  # shape: (batch, num_items)
loss = CrossEntropy(logits, target_item_ids)
```

**Sampled softmax** (`finetune_negative_sample_size=1000`):
- Sample 1000 random negative items + 1 positive target
- Compute cosine similarity only against these 1001 candidates
- More memory-efficient for datasets with many items

**Why full softmax when possible?** Full softmax provides exact gradients — the model learns to rank the correct item above ALL other items, not just random negatives. This is more expensive but produces better results.

### 7.3 Data Collation

`FinetuneDataCollatorWithPadding` (`collator.py:246-313`):
- For each user sequence [i1, ..., iN]:
  - Pick random k ∈ [0, N-1]
  - Input: [i1, ..., i(k-1)]
  - Label: ik

This is the same split strategy as pretraining but without contrastive pairing.

### 7.4 Optimization

`optimization.py`:
- **Optimizer**: AdamW with weight decay only on non-bias, non-LayerNorm parameters
- **Scheduler**: Linear warmup (100 steps) then linear decay to 0
- **Mixed precision** (optional): FP16 with gradient scaling for faster training on GPU
- **Gradient accumulation**: Default 8 steps to simulate larger effective batch sizes

---

## 8. Inference

### 8.1 Pipeline

The full inference pipeline (`inference.py`) follows these steps:

```
┌─────────────────┐
│  Load Data      │  train.json, val.json, test.json, meta_data.json, smap.json
└────────┬────────┘
         ↓
┌─────────────────┐
│ Tokenize Items  │  Each item's text attributes → (input_ids, token_type_ids)
└────────┬────────┘
         ↓
┌─────────────────┐
│ Load Model      │  RecformerForSeqRec + finetuned checkpoint
└────────┬────────┘
         ↓
┌─────────────────┐
│ Encode Items    │  All items → Longformer → item_embeddings (N × 768)
└────────┬────────┘
         ↓
┌─────────────────┐
│ Predict         │  User sequence → Longformer → user_repr (768-dim)
│                 │  cosine_sim(user_repr, item_embeddings) → scores (N-dim)
│                 │  top_k(scores) → recommendations
└─────────────────┘
```

### 8.2 Evaluation Mode

For each user in the test set:
1. Input: train sequence (+ val for test mode)
2. Ground truth: test item
3. Model outputs: similarity scores for ALL items
4. Compute rank of ground truth item
5. Calculate NDCG@K, Recall@K, MRR, AUC

### 8.3 Prediction Mode

For a specific user:
1. Build full interaction history (train + val)
2. Encode through the model
3. Return top-K items with scores and metadata

### 8.4 Key Implementation Details

**Item embedding caching**: Tokenized items are cached to disk (`preprocess/tokenized_items_*`) so tokenization only runs once. Item embeddings can also be cached.

**Batch encoding**: Items are encoded in batches of `batch_size` through the Longformer to build the item embedding matrix efficiently.

**Score computation**: Uses cosine similarity divided by temperature (0.05), which means raw scores range roughly from -20 to +20 (since cosine similarity ∈ [-1, 1]).

---

## 9. Evaluation Metrics

All metrics are computed in the `Ranker` class (`utils.py:76-108`):

### NDCG@K (Normalized Discounted Cumulative Gain)

```
NDCG@K = 1/log2(rank+2)  if rank < K, else 0
```

**What**: Measures ranking quality with position discount — items ranked higher get more credit.
**Why**: A model that ranks the correct item at position 1 is much better than one that ranks it at position 9, even though both are "hits" at K=10.

### Recall@K (Hit Rate)

```
Recall@K = 1  if rank < K, else 0
```

**What**: Binary indicator — did the ground truth appear in the top-K?
**Why**: Simple and interpretable. "What fraction of users would see the correct item in their top-K recommendations?"

### MRR (Mean Reciprocal Rank)

```
MRR = 1 / (rank + 1)
```

**What**: Inverse of the rank. Higher = better. Unlike NDCG@K, not truncated at K.
**Why**: Captures the full ranking quality without a cutoff. A rank of 1 → MRR=0.5, rank of 2 → MRR=0.33.

### AUC (Area Under ROC Curve)

```
AUC = 1 - rank / valid_length
```

**What**: Fraction of items ranked below the ground truth.
**Why**: A global ranking quality measure. Random ranking → AUC≈0.5; perfect ranking → AUC≈1.0.

### How Rank is Computed

```python
predicts = scores[labels]          # score of the ground truth item
rank = (predicts < scores).sum()   # count items scored higher than ground truth
```

This counts how many items have a higher score than the ground truth. Rank 0 = ground truth has the highest score.

---

## 10. Visualization Notebook

The `visualization.ipynb` notebook provides interactive exploration of the model:

| Section | What it shows | Why it matters |
|---|---|---|
| **Dataset Statistics** | Sequence length distribution, item popularity long-tail | Understand data characteristics that affect model performance |
| **Pipeline Diagram** | Visual flow from input to prediction | Clarify the inference process |
| **Single-User Inference** | User history → top-10 predictions with scores | See exactly what the model produces |
| **Score Distribution** | Histogram of all item scores + top-20 bar chart | Understand how discriminative the model is |
| **Metric Bar Charts** | NDCG@K, Recall@K, MRR, AUC | Quantitative performance overview |
| **Metric Distributions** | Per-batch metric histograms | Variance in performance across users |
| **t-SNE Embeddings** | 2D projection of item embedding space | Verify items cluster semantically |
| **Multi-User Analysis** | GT rank distribution, seq length vs NDCG | Does more history help? Where does the model struggle? |

---

## 11. Project Structure

```
RecFormer/
├── recformer/                     # Core model package
│   ├── __init__.py                # Re-exports all model components
│   ├── models.py                  # RecformerConfig, RecformerModel, RecformerForPretraining,
│   │                              #   RecformerForSeqRec, RecformerEmbeddings, RecformerPooler
│   ├── tokenization.py            # RecformerTokenizer (extends LongformerTokenizer)
│   └── litmodels.py               # PyTorch Lightning wrappers (for distributed pretraining)
│
├── finetune.py                    # Finetuning script (two-stage training)
├── inference.py                   # Inference script (eval + predict modes)
├── collator.py                    # Data collators (Pretrain, Finetune, Eval)
├── dataloader.py                  # Dataset classes (RecformerTrainDataset, RecformerEvalDataset)
├── optimization.py                # AdamW optimizer + linear warmup scheduler
├── utils.py                       # AverageMeter, Ranker, read_json
├── visualization.ipynb            # Interactive visualization notebook
│
├── finetune_data/                 # Finetuning datasets
│   ├── Scientific/                # Example dataset
│   │   ├── train.json             #   User → item sequence
│   │   ├── val.json               #   User → validation target
│   │   ├── test.json              #   User → test target
│   │   ├── smap.json              #   ASIN → internal ID mapping
│   │   └── meta_data.json         #   ASIN → {title, brand, category}
│   └── process.py                 # Raw data preprocessing script
│
├── pretrain_ckpt/                 # Pretrained checkpoints
│   └── seqrec_pretrain_ckpt.bin   # Pretrained RecformerForSeqRec weights
│
├── checkpoints/                   # Finetuned checkpoints (output)
│   └── Scientific/
│       └── best_model.bin
│
├── README.md                      # Setup and usage instructions
└── DOCUMENTATION.md               # This file — detailed technical documentation
```

### Key Data Flow

```
meta_data.json ──→ RecformerTokenizer.encode_item() ──→ tokenized_items (cached)
                                                              │
train.json ──→ RecformerTrainDataset ──→ FinetuneDataCollator ──→ model.forward()
                                              │                       │
                                        tokenized_items          loss.backward()
                                                                      │
                                                              optimizer.step()
                                                                      │
                                                              best_model.bin
                                                                      │
test.json ──→ RecformerEvalDataset ──→ EvalDataCollator ──→ model.forward()
                                            │                     │
                                      tokenized_items         scores
                                                                  │
                                                          Ranker → metrics
```
