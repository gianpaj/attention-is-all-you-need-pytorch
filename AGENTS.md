# AGENTS.md — Attention Is All You Need (PyTorch)

This is a PyTorch implementation of the Transformer model from ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (Vaswani et al., NeurIPS 2017) — the paper that introduced the Transformer architecture and reshaped modern AI.

## Project Overview

A faithful, educational implementation of the original Transformer for sequence-to-sequence machine translation. The default task is German-to-English translation on the Multi30k dataset. ~1,300 lines of core code.

## Repository Structure

```
├── train.py                 # Training loop, loss, data loading (368 lines)
├── translate.py             # Inference with beam search (110 lines)
├── preprocess.py            # Data preprocessing & tokenization (337 lines)
├── train_multi30k_de_en.sh  # Example training script
├── apply_bpe.py             # Byte pair encoding application
├── learn_bpe.py             # BPE vocabulary learning
├── requirements.txt         # Dependencies (PyTorch 1.3.1, spacy 2.3.5)
│
└── transformer/             # Core model package
    ├── __init__.py           # Package exports
    ├── Constants.py          # PAD/UNK/BOS/EOS token indices
    ├── Models.py             # Transformer, Encoder, Decoder, PositionalEncoding
    ├── Modules.py            # ScaledDotProductAttention
    ├── SubLayers.py          # MultiHeadAttention, PositionwiseFeedForward
    ├── Layers.py             # EncoderLayer, DecoderLayer
    ├── Optim.py              # ScheduledOptim (Noam LR schedule)
    └── Translator.py         # Beam search decoder
```

## Architecture Mapping (Paper → Code)

| Paper Concept | File | Class/Function |
|---|---|---|
| Full Transformer | `Models.py` | `Transformer` |
| Encoder stack (N=6 layers) | `Models.py` | `Encoder` |
| Decoder stack (N=6 layers) | `Models.py` | `Decoder` |
| Encoder layer (self-attn + FFN) | `Layers.py` | `EncoderLayer` |
| Decoder layer (masked self-attn + cross-attn + FFN) | `Layers.py` | `DecoderLayer` |
| Scaled Dot-Product Attention | `Modules.py` | `ScaledDotProductAttention` |
| Multi-Head Attention | `SubLayers.py` | `MultiHeadAttention` |
| Position-wise FFN | `SubLayers.py` | `PositionwiseFeedForward` |
| Sinusoidal Positional Encoding | `Models.py` | `PositionalEncoding` |
| Noam LR schedule | `Optim.py` | `ScheduledOptim` |
| Beam search decoding | `Translator.py` | `Translator` |
| Padding mask | `Models.py` | `get_pad_mask()` |
| Causal (subsequent) mask | `Models.py` | `get_subsequent_mask()` |
| Label smoothing (eps=0.1) | `train.py` | `cal_loss()` |

## Key Hyperparameters (Base Model Defaults)

| Parameter | Value | CLI Flag |
|---|---|---|
| d_model (model dim) | 512 | `-d_model` |
| d_ff (FFN inner dim) | 2048 | `-d_inner_hid` |
| Attention heads | 8 | `-n_head` |
| d_k, d_v (per-head dim) | 64 | `-d_k`, `-d_v` |
| Encoder/decoder layers | 6 | `-n_layers` |
| Dropout | 0.1 | `-dropout` |
| Warmup steps | 4000 | `-n_warmup_steps` |
| LR multiplier | 2.0 | `-lr_mul` |
| Adam betas | (0.9, 0.98) | hardcoded |
| Adam epsilon | 1e-9 | hardcoded |
| Label smoothing | 0.1 | `-label_smoothing` flag |

## Data Flow

```
1. preprocess.py
   Raw text → spacy tokenization (or BPE) → vocab + serialized data file

2. train.py
   Serialized data → BucketIterator → batches of (src, trg) token sequences
   → Transformer forward pass → cross-entropy loss (+ label smoothing)
   → Adam + Noam LR schedule → checkpoint

3. translate.py
   Checkpoint + vocab → Translator → beam search → output translations
```

## How to Run

```bash
# Preprocess (Multi30k German→English, spacy tokenization)
python preprocess.py -lang_src de -lang_trg en -share_vocab -save_data m30k_deen.pkl

# Train
python train.py \
  -data_pkl m30k_deen.pkl \
  -embs_share_weight \
  -proj_share_weight \
  -label_smoothing \
  -output_dir output \
  -b 256 -warmup 128000 -epoch 400

# Translate
python translate.py \
  -data_pkl m30k_deen.pkl \
  -model output/model.chkpt \
  -output predictions.txt
```

## Core Equations Implemented

**Scaled Dot-Product Attention** (`Modules.py`):
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**Multi-Head Attention** (`SubLayers.py`):
```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

**Position-wise FFN** (`SubLayers.py`):
```
FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
```

**Positional Encoding** (`Models.py`):
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Noam LR Schedule** (`Optim.py`):
```
lr = lr_mul × d_model^(-0.5) × min(step^(-0.5), step × warmup^(-1.5))
```

## Implementation Notes

- **Post-LayerNorm**: LayerNorm is applied after the residual addition (`x = LayerNorm(x + sublayer(x))`), matching the original paper. Some later implementations use Pre-LN for better training stability.
- **Weight sharing**: Configurable — source/target embeddings can share weights (`-embs_share_weight`), and target embedding can share with the output projection (`-proj_share_weight`). The `scale_emb_or_prj` flag controls where the √d_model scaling is applied when weights are shared.
- **Masking**: Padding mask (`get_pad_mask`) zeros out attention to PAD tokens. Causal mask (`get_subsequent_mask`) prevents the decoder from attending to future positions.
- **Initialization**: Xavier uniform for all parameters with dim > 1.
- **Beam search**: Length normalization with α=0.7 to avoid favoring short sequences.
- **Attention dropout**: Applied to softmax attention weights (separate from residual dropout).

## Dependencies

- Python 3.6+
- PyTorch 1.3.1+
- torchtext (data loading, BucketIterator)
- spacy 2.3.5 (tokenization — requires `de_core_news_sm` and `en_core_web_sm` models)
- dill (serialization)
- tqdm (progress bars)
- tensorboard (optional, for training visualization)

## About the Paper

"Attention Is All You Need" introduced the Transformer — an architecture that replaces recurrence and convolution entirely with self-attention. Key motivations:

1. **Parallelization**: RNNs process tokens sequentially; Transformers process all positions in parallel.
2. **Long-range dependencies**: Self-attention connects any two positions in O(1) operations (vs O(n) for RNNs).
3. **Simplicity**: Pure attention + feed-forward layers, no recurrence or convolution.

The paper achieved state-of-the-art on WMT 2014 English-German (28.4 BLEU) and English-French (41.0 BLEU) at a fraction of the training cost of prior models. It has 100,000+ citations and is the foundation of all modern large language models (GPT, BERT, Claude, etc.), vision transformers (ViT), and more.
