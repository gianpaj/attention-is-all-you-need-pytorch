"""
Living Transformer Experiment Runner.

Scientific question: Can a Transformer learn continuously from every token
it processes, adapting to new distributions without forgetting old ones?

Protocol:
  1. Pretrain a TinyGPT on Distribution A (counting UP mod 16)
  2. Switch to "living mode" -- feed Distribution B (counting DOWN)
  3. Periodically test on BOTH A and B
  4. Compare 6 learning strategies on the stability-plasticity spectrum

The key metric is the harmonic mean of old_accuracy (stability) and
new_accuracy (plasticity). A perfect living model would score 1.0 on both.
"""

import sys
import torch
import torch.nn.functional as F
from copy import deepcopy
import time

from tiny_transformer import TinyGPT
from strategies import (
    FrozenStrategy, NaiveOnlineSGD, FastWeightStrategy,
    SurpriseGatedStrategy, HebbianStrategy, EWCStrategy,
    ReplayMixedStrategy, ElasticFastWeightStrategy,
)


# ================================================================
# Data distributions
# ================================================================

def generate_counting_up(batch_size, seq_len, vocab_size=16):
    """
    Distribution A: count UP modulo vocab_size from a random start.
    start=3: [3, 4, 5, 6, 7, 8, 9, 10, ...]
    Rule: next_token = (prev + 1) % V
    """
    starts = torch.randint(0, vocab_size, (batch_size, 1))
    offsets = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    return (starts + offsets) % vocab_size


def generate_counting_down(batch_size, seq_len, vocab_size=16):
    """
    Distribution B: count DOWN modulo vocab_size from a random start.
    start=7: [7, 6, 5, 4, 3, 2, 1, 0, 15, 14, ...]
    Rule: next_token = (prev - 1) % V
    """
    starts = torch.randint(0, vocab_size, (batch_size, 1))
    offsets = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    return (starts - offsets) % vocab_size


def generate_fibonacci_mod(batch_size, seq_len, vocab_size=16):
    """
    Distribution C (bonus): Fibonacci-like modular arithmetic.
    token[i] = (token[i-1] + token[i-2]) % V
    Much harder pattern -- tests deep adaptation capacity.
    """
    seqs = torch.zeros(batch_size, seq_len, dtype=torch.long)
    seqs[:, 0] = torch.randint(0, vocab_size, (batch_size,))
    seqs[:, 1] = torch.randint(0, vocab_size, (batch_size,))
    for i in range(2, seq_len):
        seqs[:, i] = (seqs[:, i - 1] + seqs[:, i - 2]) % vocab_size
    return seqs


# ================================================================
# Assessment
# ================================================================

def assess(model, data_fn, n_batches=20, batch_size=32, seq_len=16,
           vocab_size=16, device='cpu'):
    """Measure next-token prediction accuracy on a distribution."""
    model_was_training = model.training
    model.eval()
    total_correct = 0
    total_tokens = 0
    total_loss = 0.0

    with torch.no_grad():
        for _ in range(n_batches):
            seq = data_fn(batch_size, seq_len, vocab_size).to(device)
            logits, _ = model(seq)

            target = seq[:, 1:]
            pred = logits[:, :-1, :].argmax(dim=-1)

            total_correct += (pred == target).sum().item()
            total_tokens += target.numel()

            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                target.reshape(-1)
            )
            total_loss += loss.item()

    if model_was_training:
        model.train()

    return {
        'accuracy': total_correct / total_tokens,
        'loss': total_loss / n_batches,
    }


# ================================================================
# Pretraining
# ================================================================

def pretrain(model, data_fn, steps=2000, batch_size=32, seq_len=16,
             vocab_size=16, lr=1e-3, device='cpu'):
    """Standard offline pretraining on Distribution A."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for step in range(steps):
        seq = data_fn(batch_size, seq_len, vocab_size).to(device)
        logits, _ = model(seq)

        target = seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(pred.reshape(-1, pred.size(-1)), target.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) % 500 == 0:
            metrics = assess(model, data_fn, device=device, vocab_size=vocab_size)
            print(f"  step {step+1}/{steps}: "
                  f"loss={loss.item():.4f}  acc={metrics['accuracy']:.4f}")

    return model


# ================================================================
# Living mode experiment
# ================================================================

def run_living_experiment(base_model, strategy, new_data_fn, old_data_fn,
                          n_steps=300, batch_size=8, seq_len=16,
                          vocab_size=16, check_every=30, device='cpu'):
    """
    Run one living model experiment.

    Feed new_data_fn to the model one batch at a time.
    After each batch, the strategy decides how (and whether) to update weights.
    Periodically check accuracy on both old and new distributions.
    """
    model = deepcopy(base_model).to(device)
    model.train()
    strategy.attach(model)

    history = []

    for step in range(n_steps):
        seq = new_data_fn(batch_size, seq_len, vocab_size).to(device)
        logits, attns = model(seq)
        metrics = strategy.step(model, seq, logits, attns)

        if (step + 1) % check_every == 0:
            old_result = assess(model, old_data_fn, device=device, vocab_size=vocab_size)
            new_result = assess(model, new_data_fn, device=device, vocab_size=vocab_size)

            record = {
                'step': step + 1,
                'train_loss': metrics['loss'],
                'old_accuracy': old_result['accuracy'],
                'new_accuracy': new_result['accuracy'],
            }
            # Include strategy-specific metrics
            for k, v in metrics.items():
                if k not in ('loss',):
                    record[k] = v
            history.append(record)

    strategy.detach(model)
    return history


# ================================================================
# Results display
# ================================================================

def print_trajectory(results):
    """Print the full learning trajectory for each strategy."""
    print("\n" + "=" * 70)
    print("LEARNING TRAJECTORIES  (old=stability, new=plasticity)")
    print("=" * 70)

    for name, history in results.items():
        if not history:
            continue
        print(f"\n  {name}:")
        print(f"  {'step':>6}  {'old_acc':>8}  {'new_acc':>8}  {'loss':>8}  {'notes':>20}")
        print(f"  {'----':>6}  {'-------':>8}  {'-------':>8}  {'----':>8}  {'-----':>20}")
        for h in history:
            notes = ""
            if 'gate' in h:
                notes = f"gate={h['gate']:.3f}"
            elif 'ewc_penalty' in h:
                notes = f"ewc={h['ewc_penalty']:.4f}"
            print(f"  {h['step']:>6}  {h['old_accuracy']:>8.4f}  {h['new_accuracy']:>8.4f}"
                  f"  {h['train_loss']:>8.4f}  {notes:>20}")


def sparkline(values, width=20):
    """Render a list of floats as a tiny ASCII chart."""
    if not values:
        return ""
    blocks = " _.=+*#@"
    mn, mx = min(values), max(values)
    rng = mx - mn if mx > mn else 1.0
    out = []
    for v in values[-width:]:
        idx = int((v - mn) / rng * (len(blocks) - 1))
        idx = max(0, min(len(blocks) - 1, idx))
        out.append(blocks[idx])
    return "".join(out)


def print_sparklines(results):
    """Print ASCII sparklines showing accuracy over time."""
    print("\n" + "=" * 70)
    print("SPARKLINES  (old_acc | new_acc over time)")
    print("=" * 70)
    for name, history in results.items():
        if not history:
            continue
        old_vals = [h['old_accuracy'] for h in history]
        new_vals = [h['new_accuracy'] for h in history]
        print(f"\n  {name}:")
        print(f"    old: [{sparkline(old_vals)}] {old_vals[-1]:.3f}")
        print(f"    new: [{sparkline(new_vals)}] {new_vals[-1]:.3f}")


def print_summary(results, base_old_acc):
    """Print the final comparison table."""
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"\n  Pretrained accuracy on Distribution A: {base_old_acc:.4f}")
    print(f"\n  {'Strategy':<24} {'Old Acc':>8} {'New Acc':>8} "
          f"{'H-Mean':>8} {'Verdict':<20}")
    print(f"  {'-'*24} {'-'*8} {'-'*8} {'-'*8} {'-'*20}")

    for name, history in results.items():
        if not history:
            print(f"  {name:<24} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
            continue

        final = history[-1]
        old_a = final['old_accuracy']
        new_a = final['new_accuracy']

        if old_a + new_a > 0:
            hmean = 2 * old_a * new_a / (old_a + new_a)
        else:
            hmean = 0.0

        if old_a > 0.8 and new_a > 0.8:
            verdict = "EXCELLENT"
        elif old_a > 0.6 and new_a > 0.6:
            verdict = "GOOD"
        elif old_a > 0.8:
            verdict = "STABLE (rigid)"
        elif new_a > 0.8:
            verdict = "PLASTIC (forgets)"
        else:
            verdict = "POOR"

        print(f"  {name:<24} {old_a:>8.4f} {new_a:>8.4f} "
              f"{hmean:>8.4f} {verdict:<20}")

    print()


# ================================================================
# Main experiment
# ================================================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    VOCAB = 16
    SEQ_LEN = 16
    D_MODEL = 64
    N_HEADS = 4
    N_LAYERS = 2
    D_FF = 128

    # ----------------------------------------------------------
    # Phase 1: Pretrain on Distribution A (count up)
    # ----------------------------------------------------------
    print("=" * 70)
    print("PHASE 1: Pretraining on Distribution A  (count UP mod 16)")
    print("=" * 70)

    model = TinyGPT(
        vocab_size=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_ff=D_FF, max_len=SEQ_LEN,
        dropout=0.0,  # no dropout for clean experiments
    ).to(device)

    print(f"  Parameters: {model.count_parameters():,}\n")

    model = pretrain(model, generate_counting_up,
                     steps=2000, batch_size=32, seq_len=SEQ_LEN,
                     vocab_size=VOCAB, device=device)

    base_metrics = assess(model, generate_counting_up,
                          device=device, vocab_size=VOCAB)
    print(f"\n  Pretrain done. Distribution A accuracy: {base_metrics['accuracy']:.4f}")

    if base_metrics['accuracy'] < 0.9:
        print("  WARNING: pretrain accuracy < 90%%. Results may not be meaningful.")
        print("  Consider increasing pretrain steps.\n")

    # ----------------------------------------------------------
    # Phase 2: Compute Fisher Information for EWC
    # ----------------------------------------------------------
    print("\n" + "=" * 70)
    print("PHASE 2: Computing Fisher Information for EWC")
    print("=" * 70)

    ewc_strategy = EWCStrategy(lr=1e-4, ewc_lambda=100.0)
    fisher_model = deepcopy(model).to(device)
    for p in fisher_model.parameters():
        p.requires_grad = True
    ewc_strategy.compute_fisher(
        fisher_model,
        lambda: generate_counting_up(1, SEQ_LEN, VOCAB).to(device),
        n_samples=200,
    )
    del fisher_model
    print("  Fisher computed (200 samples).")

    # ----------------------------------------------------------
    # Phase 3: Living mode -- learn Distribution B
    # ----------------------------------------------------------
    print("\n" + "=" * 70)
    print("PHASE 3: Living mode -- adapting to Distribution B  (count DOWN)")
    print("  Each strategy starts from the same pretrained checkpoint.")
    print("  300 online steps, measured every 30 steps.")
    print("=" * 70)

    strategies = {
        'Frozen (baseline)':   FrozenStrategy(),
        'Naive Online SGD':    NaiveOnlineSGD(lr=1e-4),
        'Fast Weights (r=4)':  FastWeightStrategy(rank=4, lr=1e-3, decay=0.995),
        'Surprise-Gated':      SurpriseGatedStrategy(base_lr=5e-4, surprise_threshold=2.0),
        'Hebbian (local)':     HebbianStrategy(lr=1e-3, weight_decay=0.01),  # 100x higher lr
        'EWC (lambda=100)':    ewc_strategy,
        'Replay (50/50 mix)':  ReplayMixedStrategy(
            old_data_fn=generate_counting_up, lr=1e-4,
            mix_ratio=0.5, seq_len=SEQ_LEN, vocab_size=VOCAB,
        ),
        'Elastic Fast (hybrid)': ElasticFastWeightStrategy(
            old_data_fn=generate_counting_up, rank=8, lr=5e-4,
            decay=0.999, surprise_threshold=1.0, replay_ratio=0.3,
            seq_len=SEQ_LEN, vocab_size=VOCAB,
        ),
    }

    results = {}
    for name, strategy in strategies.items():
        t0 = time.time()
        print(f"\n  Running: {name} ...", end=" ", flush=True)
        history = run_living_experiment(
            base_model=model,
            strategy=strategy,
            new_data_fn=generate_counting_down,
            old_data_fn=generate_counting_up,
            n_steps=300,
            batch_size=8,
            seq_len=SEQ_LEN,
            vocab_size=VOCAB,
            check_every=30,
            device=device,
        )
        elapsed = time.time() - t0
        results[name] = history

        if history:
            final = history[-1]
            print(f"done ({elapsed:.1f}s)  "
                  f"old={final['old_accuracy']:.3f}  new={final['new_accuracy']:.3f}")
        else:
            print(f"done ({elapsed:.1f}s)  no data")

    # ----------------------------------------------------------
    # Phase 4: Results
    # ----------------------------------------------------------
    print_trajectory(results)
    print_sparklines(results)
    print_summary(results, base_metrics['accuracy'])

    # ----------------------------------------------------------
    # Phase 5: Key observations
    # ----------------------------------------------------------
    print("=" * 70)
    print("WHAT TO LOOK FOR")
    print("=" * 70)
    print("""
  1. CATASTROPHIC FORGETTING: Does Naive SGD's old_acc drop to ~0?
     Pure plasticity should destroy prior knowledge.

  2. STABILITY-PLASTICITY BALANCE: Which strategy achieves the highest
     harmonic mean (H-Mean)? That is the best living model.

  3. FAST WEIGHT DECAY: Do Fast Weights adapt quickly then partially
     forget as the decay erodes the adapters?

  4. SURPRISE GATING: Does the gate value decrease over time?
     Early: high loss -> open gate -> learning.
     Later: low loss -> closed gate -> stability.

  5. HEBBIAN WITHOUT BACKPROP: Does purely local learning show ANY
     adaptation? Even partial adaptation from a backprop-free method
     would be remarkable.

  6. EWC PROTECTION: Does EWC preserve old accuracy better than
     Naive SGD while still showing some adaptation?

  Next experiments to try:
  - Distribution C (Fibonacci): harder pattern
  - Longer runs (1000+ steps) for long-term dynamics
  - Hyperparameter sweeps (lr, decay, ewc_lambda, threshold)
  - Combined strategies (Surprise-Gated + Fast Weights)
  - Sequential: A -> B -> C -> A (circular curriculum)
""")


if __name__ == '__main__':
    main()
