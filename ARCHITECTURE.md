---
title: "Transformer — Architecture Overview"
service: attention-is-all-you-need-pytorch
author: Yu-Hsiang Huang
paper: "Attention Is All You Need (Vaswani et al., 2017)"
last_reviewed: 2026-02-07
status: stable
---

# Architecture Overview

## Key Points

- The system implements a full encoder-decoder Transformer for sequence-to-sequence machine translation, split across seven modules under `transformer/` [S11].
- Scaled dot-product attention is the atomic unit; multi-head attention wraps it with learned projections; encoder/decoder layers compose attention with feed-forward networks [S2, S3, S4].
- Training uses Adam with the "Noam" learning-rate schedule (linear warmup then inverse-square-root decay) and optional label smoothing (eps=0.1) [S5, S8:L46].
- Inference runs beam search with length-normalization penalty alpha=0.7; batch size is 1 per call (single-sentence) [S6:L19, S6:L89].
- Default hyperparameters match the paper's base model: d_model=512, 8 heads, 6 layers, d_ff=2048, dropout=0.1 [S1:L133-L134].

## Quick Facts

| Field          | Value                                                  |
|----------------|--------------------------------------------------------|
| **Owner**      | Yu-Hsiang Huang (`__author__` across all modules) [S1:L8] |
| **Tier**       | Research / educational reference implementation        |
| **SLA**        | UNKNOWN — TODO: no production SLA defined              |
| **On-call**    | UNKNOWN — TODO: no on-call rotation defined            |
| **Data Class** | Public (Multi30k, WMT news-commentary corpora) [S10:L24-L46] |

---

## Dependency Diagram

```
                          +--------------+
                          | preprocess.py|   (offline, one-time)
                          |  spacy / BPE |
                          +------+-------+
                                 |
                            serialized data
                                 |
                                 v
+-----------+            +-------+-------+           +-------------+
| Constants |<-----------+   train.py    +---------->| output_dir/ |
|   [S7]    |            | (train loop)  |           |  model.chkpt|
+-----------+            +---+---+---+---+           |  train.log  |
                             |   |   |               |  valid.log  |
              +--------------+   |   +--------+      |  tensorboard|
              |                  |            |      +------+------+
              v                  v            v             |
     +--------+-----+   +-------+---+  +-----+----+       |
     | Optim.py     |   | Models.py |  | torch.   |       |
     | ScheduledOpt |   |           |  | optim.   |       |
     |   [S5]       |   |           |  | Adam     |       |
     +--------------+   +-----+-----+  +----------+       |
                              |                            |
              +---------------+---------------+            |
              |               |               |            |
              v               v               v            |
     +--------+--+   +-------+----+  +--------+---+       |
     | Encoder   |   | Decoder    |  | Positional |       |
     | [S1:L48]  |   | [S1:L87]   |  | Encoding   |       |
     +-----+-----+   +--+----+---+  | [S1:L23]   |       |
           |             |    |      +-------------+       |
           v             v    v                            |
     +-----+-----+ +----+----+---+                        |
     |EncoderLayer| |DecoderLayer |                        |
     | [S4:L10]   | | [S4:L25]    |                        |
     +-----+------+ +--+------+--+                        |
           |            |      |                           |
     +-----+------+----+------+----+                      |
     |             |                |                      |
     v             v                v                      |
+----+------+ +----+----------+ +---+-----+               |
|MultiHead  | |MultiHead      | |Pos-wise |               |
|Attention  | |Attention      | |FFN      |               |
|[S3:L9]    | |(cross)[S3:L9] | |[S3:L62] |               |
+-----+-----+ +-----+--------+ +---------+               |
      |              |                                     |
      v              v                                     |
+-----+--------------+----+                                |
| ScaledDotProduct        |                                |
| Attention [S2:L7]       |                                |
+-------------------------+                                |
                                                           |
                          +--------------------------------+
                          |
                          v
                   +------+------+
                   |translate.py |   (inference)
                   |  [S9]       |
                   +------+------+
                          |
                          v
                   +------+------+
                   |Translator   |
                   |beam search  |
                   |[S6:L9]      |
                   +-------------+
```

---

## Key Components

### 1. ScaledDotProductAttention (`Modules.py`)

The atomic attention operation [S2:L7-L25].

```
Attention(Q, K, V) = softmax(QK^T / temperature) V
```

- `temperature` is set to `d_k ** 0.5` (=8.0 for default d_k=64) [S3:L24].
- Mask positions filled with `-1e9` before softmax [S2:L20].
- Dropout applied to attention weights after softmax [S2:L13, S2:L22].
- Returns both the weighted output and the raw attention weights [S2:L25].

### 2. MultiHeadAttention (`SubLayers.py`)

Wraps scaled dot-product attention with h parallel heads [S3:L9-L59].

- Four linear projections (W_Q, W_K, W_V, W_O), all without bias [S3:L19-L22].
- Input is projected, reshaped to `(batch, n_head, seq_len, d_k)`, and transposed [S3:L39-L44].
- Mask is unsqueezed along head axis for broadcasting [S3:L47].
- After attention, heads are concatenated and projected back to d_model [S3:L53-L54].
- Residual connection: output = LayerNorm(dropout(fc(attn_out)) + residual) [S3:L54-L57].

### 3. PositionwiseFeedForward (`SubLayers.py`)

Two-layer MLP applied identically to each position [S3:L62-L82].

```
FFN(x) = W_2 * ReLU(W_1 * x + b_1) + b_2
```

- Inner dimension d_hid=2048 (4x model dim) [S8:L220].
- ReLU activation between the two linear layers [S3:L76].
- Residual + LayerNorm applied post-sublayer [S3:L78-L80].

### 4. EncoderLayer (`Layers.py`)

Composes two sublayers [S4:L10-L22]:

1. Self-attention: Q=K=V=enc_input [S4:L19-L20].
2. Position-wise FFN [S4:L21].

Each sublayer has its own residual connection and LayerNorm (handled inside MultiHeadAttention and PositionwiseFeedForward).

### 5. DecoderLayer (`Layers.py`)

Composes three sublayers [S4:L25-L42]:

1. Masked self-attention: Q=K=V=dec_input, with causal mask [S4:L37-L38].
2. Cross-attention: Q=dec_output, K=V=enc_output [S4:L39-L40].
3. Position-wise FFN [S4:L41].

### 6. Encoder (`Models.py`)

Stack of N encoder layers with embedding and positional encoding [S1:L48-L84].

- Word embedding: `nn.Embedding(n_src_vocab, d_word_vec)` with padding_idx [S1:L57].
- Positional encoding added to embeddings, then dropout [S1:L75].
- LayerNorm applied to the embedding sum before entering the layer stack [S1:L76].
- Optional embedding scaling by sqrt(d_model) when weight-sharing is active [S1:L73-L74].
- Iterates through `layer_stack` of N=6 EncoderLayers [S1:L60-L62, S1:L78-L80].

### 7. Decoder (`Models.py`)

Stack of N decoder layers, mirrors encoder structure [S1:L87-L125].

- Identical embedding + positional encoding pipeline [S1:L96-L98, S1:L111-L115].
- Each DecoderLayer receives both `trg_mask` (pad + causal) and `src_mask` (pad only) [S1:L117-L119].

### 8. Transformer (`Models.py`)

Top-level model wiring encoder, decoder, and output projection [S1:L128-L199].

- Output projection: `nn.Linear(d_model, n_trg_vocab, bias=False)` [S1:L169].
- All parameters with dim > 1 initialized via Xavier uniform [S1:L171-L173].
- d_model must equal d_word_vec — enforced by assertion for residual connection compatibility [S1:L175-L177].
- Weight sharing (configurable) [S1:L179-L184]:
  - `trg_emb_prj_weight_sharing`: ties target embedding with output projection [S1:L181].
  - `emb_src_trg_weight_sharing`: ties source and target embeddings [S1:L184].
- Scaling strategy when weights are shared: `scale_emb_or_prj` chooses whether to multiply sqrt(d_model) on the embedding side or inverse-scale on the projection side [S1:L142-L154].

### 9. PositionalEncoding (`Models.py`)

Sinusoidal position encoding, precomputed and stored as a non-trainable buffer [S1:L23-L45].

```
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

- Default max positions: 200 [S1:L25].
- Computed with NumPy, converted to FloatTensor [S1:L38-L42].
- Added to embedding output via broadcasting (no gradient) [S1:L45].

### 10. ScheduledOptim (`Optim.py`)

Wraps any PyTorch optimizer with the Noam learning-rate schedule [S5:L4-L41].

```
lr = lr_mul * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
```

- Warmup phase: LR increases linearly for the first n_warmup_steps [S5:L29].
- Decay phase: LR decreases proportionally to 1/sqrt(step) [S5:L29].
- Default: lr_mul=2.0, warmup=4000 [S8:L227, S8:L226].
- Wraps Adam with betas=(0.9, 0.98), eps=1e-9 [S8:L299].

### 11. Translator (`Translator.py`)

Beam search decoder for inference [S6:L9-L114].

- Beam size default: 5 [S9:L54].
- Max sequence length default: 100 [S9:L55].
- Length penalty: `score / seq_len^alpha` where alpha=0.7 [S6:L19, S6:L111].
- Processes one sentence at a time (batch=1 enforced) [S6:L89].
- Early stop: terminates when all beams contain an EOS token [S6:L109].
- Model is set to eval mode on construction [S6:L27].

---

## Data Flow

### Preprocessing Pipeline

```
Raw parallel corpus (de/en text files)
          |
          v
   +------+-------+
   |  preprocess.py|
   |  mode: wo_bpe |-----> spacy tokenizer (de_core_news_sm, en_core_web_sm) [S10:L270-L271]
   |  mode: bpe    |-----> BPE subword tokenization (32k vocab) [S10:L168]
   +------+--------+
          |
          v
  torchtext.data.Field
  - lower=True (default) [S10:L280]
  - pad=<blank>, bos=<s>, eos=</s> [S7:L1-L4]
  - min_freq=3 (wo_bpe) [S10:L259] or 2 (bpe) [S8:L307]
          |
          v
  Serialized data file (.pkl)
  Contains: {settings, vocab, train/valid/test examples} [S10:L323-L328]
```

### Training Pipeline

```
Serialized data
      |
      v
BucketIterator (batches by similar length) [S8:L360-L361]
      |
      v
patch_src: transpose (seq_len, batch) -> (batch, seq_len) [S8:L61-L63]
patch_trg: transpose + split into trg_seq[:-1] and gold[1:] [S8:L66-L69]
      |
      v
Transformer.forward(src_seq, trg_seq) [S1:L187-L198]
  |-- get_pad_mask(src) [S1:L11-L12]
  |-- get_pad_mask(trg) & get_subsequent_mask(trg) [S1:L15-L20, S1:L190]
  |-- Encoder(src, src_mask) -> enc_output [S1:L192]
  |-- Decoder(trg, trg_mask, enc_output, src_mask) -> dec_output [S1:L193]
  |-- Linear projection -> logits (batch*seq_len, vocab_size) [S1:L194-L198]
      |
      v
cal_loss(pred, gold) [S8:L40-L58]
  |-- Label smoothing: eps=0.1, redistribute across vocab [S8:L46-L55]
  |-- Or standard cross-entropy with ignore_index=pad [S8:L57]
      |
      v
loss.backward() -> optimizer.step_and_update_lr() [S8:L92-L93]
      |
      v
Checkpoint saved to output_dir/model.chkpt [S8:L179-L188]
  Contains: {epoch, settings, model.state_dict()} [S8:L179]
```

### Inference Pipeline

```
Checkpoint + serialized vocab
      |
      v
load_model() -> reconstruct Transformer from saved settings [S9:L14-L39]
      |
      v
Translator(model, beam_size=5, max_seq_len=100) [S9:L83-L90]
      |
      v
For each test example:
  src text -> vocab.stoi lookup -> LongTensor [S9:L96-L97]
      |
      v
  translate_sentence(src_seq) [S6:L86-L114]
    |-- Encode source: Encoder(src, pad_mask) [S6:L48]
    |-- Initialize beam: top-k first tokens [S6:L51-L57]
    |-- Loop steps 2..max_seq_len:
    |     |-- Decode: Decoder(gen_seq[:step], enc_output) [S6:L100]
    |     |-- Expand beams: top-k^2 candidates -> top-k [S6:L60-L83]
    |     |-- Check EOS in all beams -> early stop [S6:L105-L113]
    |-- Score with length penalty: score / len^0.7 [S6:L111]
      |
      v
  pred tokens -> vocab.itos -> output text [S9:L98-L99]
```

---

## Masking

Two mask types protect attention computations:

| Mask | Function | Shape | Used In |
|------|----------|-------|---------|
| Padding mask | `get_pad_mask(seq, pad_idx)` [S1:L11-L12] | `(batch, 1, seq_len)` | Encoder self-attn, Decoder cross-attn |
| Subsequent (causal) mask | `get_subsequent_mask(seq)` [S1:L15-L20] | `(1, seq_len, seq_len)` | Decoder self-attn |

Decoder target mask combines both via bitwise AND [S1:L190]:
```python
trg_mask = get_pad_mask(trg_seq, trg_pad_idx) & get_subsequent_mask(trg_seq)
```

---

## Latencies & Resource Characteristics

| Metric | Value | Source |
|--------|-------|--------|
| Warmup warning threshold | batch_size < 2048 with warmup <= 4000 | [S8:L262-L266] |
| Default batch size | 2048 tokens | [S8:L217] |
| Default max sequence length | 100 tokens (preprocessing) [S10:L258], 200 positions (positional encoding) [S1:L25] | |
| Checkpoint save strategy | `best` (only lowest validation loss) or `all` | [S8:L181-L188] |
| Tensorboard logging | Optional, enabled with `-use_tb` | [S8:L138-L141] |
| Inference batch size | 1 (single sentence per call) | [S6:L89] |
| Training device | CUDA if available, else CPU | [S8:L268] |

TODO: No wall-clock training time or throughput benchmarks documented in this codebase.

---

## Non-Goals

- **Production serving**: No HTTP API, no batched inference, no model export (ONNX, TorchScript). The Translator processes one sentence at a time [S6:L89].
- **Distributed training**: No multi-GPU or multi-node support. Single-device only [S8:L268].
- **Pre-LN variant**: Uses post-LayerNorm exclusively (matching the original paper). Does not implement the Pre-LN variant that later work showed improves training stability [S3:L57, S3:L80].
- **Learned positional embeddings**: Only sinusoidal positional encoding is implemented [S1:L23-L45]. The paper tested learned embeddings but found nearly identical results.
- **BLEU evaluation**: No built-in BLEU scoring. The translate script outputs raw text only [S9:L93-L101].
- **Custom data formats**: The non-BPE preprocessor only supports Multi30k (de-en) out of the box [S10:L291]. Custom data input raises `NotImplementedError` [S10:L294].

---

## Sources & Evidence

| Tag | Source | Location |
|-----|--------|----------|
| [S1] | `transformer/Models.py` | Transformer, Encoder, Decoder, PositionalEncoding, mask functions |
| [S2] | `transformer/Modules.py` | ScaledDotProductAttention |
| [S3] | `transformer/SubLayers.py` | MultiHeadAttention, PositionwiseFeedForward |
| [S4] | `transformer/Layers.py` | EncoderLayer, DecoderLayer |
| [S5] | `transformer/Optim.py` | ScheduledOptim (Noam LR schedule) |
| [S6] | `transformer/Translator.py` | Beam search inference |
| [S7] | `transformer/Constants.py` | Special token definitions (PAD, UNK, BOS, EOS) |
| [S8] | `train.py` | Training loop, loss computation, data loading, CLI args |
| [S9] | `translate.py` | Inference script, model loading |
| [S10] | `preprocess.py` | Data preprocessing (spacy tokenization, BPE, Multi30k) |
| [S11] | `transformer/__init__.py` | Package exports |

Line references use the format `[S#:L##]` where `S#` is the source file and `L##` is the line number.
