"""
Zero-Replay Experiment: Can the model learn without ANY replay data?

The hardest version of continual learning. No old data generators,
no self-generated buffers, no replay of any kind.

Strategies tested:
  1. Naive SGD          -- maximum forgetting baseline
  2. Self-Replay        -- reference (best zero-oracle so far, but uses buffer)
  3. OGD                -- orthogonal gradient descent (zero-replay)
  4. Self-Distillation  -- LwF: KL penalty from frozen snapshot (zero-replay)
  5. Gradient Mask      -- parameter partitioning (zero-replay)

Protocol (same 3-phase sequential curriculum):
  Phase 0: Pretrain on A (count UP)
  Phase 1: Live on B (count DOWN)     -- measure A, B
  Phase 2: Live on C (fibonacci mod)  -- measure A, B, C
  Phase 3: Live on A again            -- can it rediscover A?
"""

import random
import torch
import torch.nn.functional as F
from copy import deepcopy
import time

from tiny_transformer import TinyGPT
from strategies import (
    NaiveOnlineSGD, BufferedSelfReplay,
    OrthogonalGradientDescent, SelfDistillation, GradientMask,
)

VOCAB = 16
SEQ_LEN = 16


def dist_a(batch_size, seq_len=SEQ_LEN, vocab_size=VOCAB):
    starts = torch.randint(0, vocab_size, (batch_size, 1))
    offsets = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    return (starts + offsets) % vocab_size


def dist_b(batch_size, seq_len=SEQ_LEN, vocab_size=VOCAB):
    starts = torch.randint(0, vocab_size, (batch_size, 1))
    offsets = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    return (starts - offsets) % vocab_size


def dist_c(batch_size, seq_len=SEQ_LEN, vocab_size=VOCAB):
    seqs = torch.zeros(batch_size, seq_len, dtype=torch.long)
    seqs[:, 0] = torch.randint(0, vocab_size, (batch_size,))
    seqs[:, 1] = torch.randint(0, vocab_size, (batch_size,))
    for i in range(2, seq_len):
        seqs[:, i] = (seqs[:, i - 1] + seqs[:, i - 2]) % vocab_size
    return seqs


ALL_DISTS = {'A (up)': dist_a, 'B (down)': dist_b, 'C (fib)': dist_c}


def check_accuracy(model, data_fn, n_batches=20, batch_size=32, device='cpu'):
    was_training = model.training
    model.eval()  # switch to inference mode
    correct = total = 0
    with torch.no_grad():
        for _ in range(n_batches):
            seq = data_fn(batch_size).to(device)
            logits, _ = model(seq)
            pred = logits[:, :-1, :].argmax(dim=-1)
            target = seq[:, 1:]
            correct += (pred == target).sum().item()
            total += target.numel()
    if was_training:
        model.train()
    return correct / total


def check_all(model, dists, device='cpu'):
    return {name: check_accuracy(model, fn, device=device) for name, fn in dists.items()}


def pretrain(model, data_fn, steps=2000, batch_size=32, lr=1e-3, device='cpu'):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(steps):
        seq = data_fn(batch_size).to(device)
        logits, _ = model(seq)
        target = seq[:, 1:]
        loss = F.cross_entropy(
            logits[:, :-1, :].reshape(-1, logits.size(-1)),
            target.reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            acc = check_accuracy(model, data_fn, device=device)
            print(f"    step {step+1}: acc={acc:.4f}")
    return model


def run_phase(model, strategy, new_data_fn, all_dists,
              n_steps=300, batch_size=8, check_every=60, device='cpu'):
    model.train()
    history = []
    for step in range(n_steps):
        seq = new_data_fn(batch_size).to(device)
        logits, attns = model(seq)
        strategy.step(model, seq, logits, attns)
        if (step + 1) % check_every == 0:
            accs = check_all(model, all_dists, device=device)
            accs['step'] = step + 1
            history.append(accs)
    return history


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    print("=" * 75)
    print("PRETRAINING on Distribution A (count UP)")
    print("=" * 75)

    model = TinyGPT(
        vocab_size=VOCAB, d_model=64, n_heads=4, n_layers=2,
        d_ff=128, max_len=SEQ_LEN, dropout=0.0,
    ).to(device)
    print(f"  Parameters: {model.count_parameters():,}\n")
    model = pretrain(model, dist_a, steps=2000, device=device)

    base = check_all(model, ALL_DISTS, device=device)
    print(f"\n  After pretrain: "
          f"A={base['A (up)']:.3f}  B={base['B (down)']:.3f}  C={base['C (fib)']:.3f}")

    # ----- Strategy setup -----
    strategy_configs = [
        ('Naive SGD',        'naive'),
        ('Self-Replay',      'self'),
        ('OGD',              'ogd'),
        ('Self-Distillation','distill'),
        ('Gradient Mask',    'mask'),
    ]

    phases = [
        ('Phase 1: Live on B (count DOWN)', dist_b),
        ('Phase 2: Live on C (fibonacci)',   dist_c),
        ('Phase 3: Live on A (rediscovery)', dist_a),
    ]

    models = {name: deepcopy(model).to(device) for name, _ in strategy_configs}
    all_history = {name: [] for name, _ in strategy_configs}

    # Build persistent strategy objects
    strats = {}
    for name, kind in strategy_configs:
        if kind == 'naive':
            s = NaiveOnlineSGD(lr=1e-4)
            s.attach(models[name])
            strats[name] = s
        elif kind == 'self':
            s = BufferedSelfReplay(lr=1e-4, buffer_size=256,
                                   replay_ratio=0.5, seq_len=SEQ_LEN)
            s.attach(models[name])
            strats[name] = s
        elif kind == 'ogd':
            s = OrthogonalGradientDescent(lr=1e-4, n_basis=50,
                                           seq_len=SEQ_LEN, vocab_size=VOCAB)
            # Snapshot gradients from pretrained task A
            print(f"  [{name}] Snapshotting gradient basis from task A...", end=" ", flush=True)
            s.snapshot_gradients(models[name], dist_a, n_samples=50, device=device)
            print(f"done ({len(s.gradient_basis)} basis vectors)")
            s.attach(models[name])
            strats[name] = s
        elif kind == 'distill':
            s = SelfDistillation(lr=1e-4, alpha=1.0, temperature=2.0)
            # Snapshot the pretrained model
            s.snapshot(models[name])
            s.attach(models[name])
            strats[name] = s
        elif kind == 'mask':
            s = GradientMask(lr=1e-4, importance_ratio=0.3,
                             seq_len=SEQ_LEN, vocab_size=VOCAB)
            # Freeze the most important params for task A
            print(f"  [{name}] Computing importance mask for task A...", end=" ", flush=True)
            s.freeze_task(models[name], dist_a, n_samples=100, device=device)
            s.attach(models[name])
            strats[name] = s

    # ----- Run phases -----
    for phase_idx, (phase_name, new_dist) in enumerate(phases):
        print(f"\n{'=' * 75}")
        print(f"{phase_name}")
        print(f"{'=' * 75}")

        for name, kind in strategy_configs:
            t0 = time.time()
            m = models[name]
            strat = strats[name]

            # Pre-phase hooks
            if kind == 'self' and phase_idx > 0:
                print(f"    [{name}] Refreshing self-replay buffer...", end=" ", flush=True)
                strat.refresh_buffer(m)
                print("done.")
            elif kind == 'distill' and phase_idx > 0:
                # Update teacher snapshot before each new phase
                print(f"    [{name}] Updating teacher snapshot...", end=" ", flush=True)
                strat.snapshot(m)
                print("done.")

            history = run_phase(m, strat, new_dist, ALL_DISTS,
                                n_steps=300, batch_size=8, check_every=60,
                                device=device)
            elapsed = time.time() - t0

            # Post-phase hooks for zero-replay strategies
            if kind == 'ogd':
                # Snapshot gradient directions from the distribution we just learned
                print(f"    [{name}] Snapshotting gradients from current phase...", end=" ", flush=True)
                strat.snapshot_gradients(m, new_dist, n_samples=50, device=device)
                print(f"done ({len(strat.gradient_basis)} basis vectors)")
            elif kind == 'mask':
                # Freeze important params for the distribution we just learned
                strat.freeze_task(m, new_dist, n_samples=100, device=device)

            all_history[name].extend(history)

            if history:
                last = history[-1]
                print(f"  {name:<20} ({elapsed:.1f}s)  "
                      f"A={last['A (up)']:.3f}  B={last['B (down)']:.3f}  C={last['C (fib)']:.3f}")

    # ----- Final results -----
    print(f"\n{'=' * 75}")
    print("FINAL RESULTS AFTER ALL 3 PHASES")
    print(f"{'=' * 75}")
    print(f"\n  {'Strategy':<20} {'A (up)':>8} {'B (down)':>8} {'C (fib)':>8} "
          f"{'Mean':>8} {'Min':>8} {'Replay?':<10} {'Verdict':<16}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*16}")

    replay_labels = {
        'naive': 'none',
        'self': 'self-gen',
        'ogd': 'NONE',
        'distill': 'NONE',
        'mask': 'NONE',
    }

    for name, kind in strategy_configs:
        accs = check_all(models[name], ALL_DISTS, device=device)
        a, b, c = accs['A (up)'], accs['B (down)'], accs['C (fib)']
        mean = (a + b + c) / 3
        mn = min(a, b, c)
        replay = replay_labels[kind]
        if mn > 0.8:
            verdict = "EXCELLENT"
        elif mn > 0.5:
            verdict = "GOOD"
        elif mean > 0.5:
            verdict = "PARTIAL"
        else:
            verdict = "POOR"
        print(f"  {name:<20} {a:>8.4f} {b:>8.4f} {c:>8.4f} "
              f"{mean:>8.4f} {mn:>8.4f} {replay:<10} {verdict:<16}")

    # ----- Full trajectory -----
    print(f"\n{'=' * 75}")
    print("TRAJECTORY  (15 checkpoints: 5 per phase)")
    print("Phase 1=B, Phase 2=C, Phase 3=A")
    print(f"{'=' * 75}")

    for name, _ in strategy_configs:
        hist = all_history[name]
        if not hist:
            continue
        print(f"\n  {name}:")
        print(f"  {'#':>4}  {'A (up)':>8} {'B (down)':>8} {'C (fib)':>8}  phase")
        print(f"  {'--':>4}  {'------':>8} {'-------':>8} {'------':>8}  -----")
        for i, h in enumerate(hist):
            phase_label = ['B', 'B', 'B', 'B', 'B',
                           'C', 'C', 'C', 'C', 'C',
                           'A', 'A', 'A', 'A', 'A'][i] if i < 15 else '?'
            print(f"  {i+1:>4}  {h['A (up)']:>8.4f} {h['B (down)']:>8.4f} "
                  f"{h['C (fib)']:>8.4f}  {phase_label}")

    # ----- Analysis -----
    print(f"\n{'=' * 75}")
    print("WHAT THIS TELLS US")
    print(f"{'=' * 75}")
    print("""
  ZERO-REPLAY STRATEGIES (OGD, Self-Distillation, Gradient Mask):
  These approaches use NO old data whatsoever -- not self-generated either.

  OGD (Orthogonal Gradient Descent):
    Updates only in directions that don't interfere with old tasks.
    If it works: proves the parameter space has enough "free" dimensions
    for multiple tasks. If it fails: the tasks share too much structure.

  Self-Distillation (LwF):
    Uses a frozen snapshot as a soft teacher. The model is penalized for
    changing its output distribution, on new inputs. If it works:
    output-space regularization is sufficient. If it fails: the teacher's
    outputs on new data don't carry enough information about old tasks.

  Gradient Mask (Parameter Partitioning):
    Physically freezes the most important parameters per task. Guarantees
    zero interference but sacrifices capacity. If it works with 30% frozen
    per task: the model has enough spare capacity. If plasticity drops after
    2+ tasks: the budget ran out.

  COMPARISON WITH SELF-REPLAY:
    Self-Replay (buffer-based) is the reference. Any zero-replay strategy
    that matches it would be a significant result -- learning without ANY
    form of rehearsal, real or imagined.
""")


if __name__ == '__main__':
    main()
