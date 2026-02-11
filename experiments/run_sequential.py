"""
Sequential Multi-Distribution Experiment.

Protocol:
  Phase 0: Pretrain on A (count UP)
  Phase 1: Live on B (count DOWN)     -- measure A, B
  Phase 2: Live on C (fibonacci mod)  -- measure A, B, C
  Phase 3: Live on A again            -- can it rediscover A?

Strategies tested:
  1. Naive SGD          -- maximum forgetting baseline
  2. Oracle Replay      -- has access to all old data generators (upper bound)
  3. Self-Replay        -- NO old data, uses self-generated buffer
  4. Elastic Fast+Replay -- frozen base + adapters + oracle replay
"""

import random
import torch
import torch.nn.functional as F
from copy import deepcopy
import time

from tiny_transformer import TinyGPT
from strategies import (
    NaiveOnlineSGD, ReplayMixedStrategy, BufferedSelfReplay,
    ElasticFastWeightStrategy,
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


def multi_dist(*fns):
    def combined(batch_size, seq_len=SEQ_LEN, vocab_size=VOCAB):
        fn = random.choice(fns)
        return fn(batch_size, seq_len, vocab_size)
    return combined


ALL_DISTS = {'A (up)': dist_a, 'B (down)': dist_b, 'C (fib)': dist_c}


def assess(model, data_fn, n_batches=20, batch_size=32, device='cpu'):
    was_training = model.training
    model.eval()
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


def assess_all(model, dists, device='cpu'):
    return {name: assess(model, fn, device=device) for name, fn in dists.items()}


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
            acc = assess(model, data_fn, device=device)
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
            accs = assess_all(model, all_dists, device=device)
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

    base = assess_all(model, ALL_DISTS, device=device)
    print(f"\n  After pretrain: "
          f"A={base['A (up)']:.3f}  B={base['B (down)']:.3f}  C={base['C (fib)']:.3f}")

    # ----- Strategy setup -----
    strategy_configs = [
        ('Naive SGD', 'naive'),
        ('Oracle Replay', 'oracle'),
        ('Self-Replay', 'self'),
        ('Elastic+Oracle', 'elastic'),
    ]

    phases = [
        ('Phase 1: Live on B (count DOWN)', dist_b),
        ('Phase 2: Live on C (fibonacci)',   dist_c),
        ('Phase 3: Live on A (rediscovery)', dist_a),
    ]

    seen_dists = [dist_a]
    models = {name: deepcopy(model).to(device) for name, _ in strategy_configs}
    all_history = {name: [] for name, _ in strategy_configs}

    # Persistent strategies for non-oracle types
    persistent_strats = {}
    for name, kind in strategy_configs:
        if kind == 'naive':
            s = NaiveOnlineSGD(lr=1e-4)
            s.attach(models[name])
            persistent_strats[name] = s
        elif kind == 'self':
            s = BufferedSelfReplay(lr=1e-4, buffer_size=256,
                                   replay_ratio=0.5, seq_len=SEQ_LEN)
            s.attach(models[name])
            persistent_strats[name] = s

    # ----- Run phases -----
    for phase_name, new_dist in phases:
        print(f"\n{'=' * 75}")
        print(f"{phase_name}")
        print(f"{'=' * 75}")

        for name, kind in strategy_configs:
            t0 = time.time()
            m = models[name]

            if kind == 'oracle':
                old_fn = multi_dist(*seen_dists)
                strat = ReplayMixedStrategy(
                    old_data_fn=old_fn, lr=1e-4, mix_ratio=0.5,
                    seq_len=SEQ_LEN, vocab_size=VOCAB)
                strat.attach(m)
            elif kind == 'elastic':
                old_fn = multi_dist(*seen_dists)
                strat = ElasticFastWeightStrategy(
                    old_data_fn=old_fn, rank=8, lr=5e-4, decay=0.999,
                    replay_ratio=0.3, seq_len=SEQ_LEN, vocab_size=VOCAB)
                strat.attach(m)
            elif kind == 'self':
                strat = persistent_strats[name]
                # Refresh buffer between phases (the model "dreams")
                print(f"    [{name}] Refreshing self-replay buffer...", end=" ", flush=True)
                strat.refresh_buffer(m)
                print("done.")
            else:
                strat = persistent_strats[name]

            history = run_phase(m, strat, new_dist, ALL_DISTS,
                                n_steps=300, batch_size=8, check_every=60,
                                device=device)
            elapsed = time.time() - t0

            if kind in ('oracle', 'elastic'):
                strat.detach(m)

            all_history[name].extend(history)

            if history:
                last = history[-1]
                print(f"  {name:<20} ({elapsed:.1f}s)  "
                      f"A={last['A (up)']:.3f}  B={last['B (down)']:.3f}  C={last['C (fib)']:.3f}")

        seen_dists.append(new_dist)

    # ----- Final results -----
    print(f"\n{'=' * 75}")
    print("FINAL RESULTS AFTER ALL 3 PHASES")
    print(f"{'=' * 75}")
    print(f"\n  {'Strategy':<20} {'A (up)':>8} {'B (down)':>8} {'C (fib)':>8} "
          f"{'Mean':>8} {'Min':>8} {'Verdict':<16}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*16}")

    for name, _ in strategy_configs:
        accs = assess_all(models[name], ALL_DISTS, device=device)
        a, b, c = accs['A (up)'], accs['B (down)'], accs['C (fib)']
        mean = (a + b + c) / 3
        mn = min(a, b, c)
        if mn > 0.8:
            verdict = "EXCELLENT"
        elif mn > 0.5:
            verdict = "GOOD"
        elif mean > 0.5:
            verdict = "PARTIAL"
        else:
            verdict = "POOR"
        print(f"  {name:<20} {a:>8.4f} {b:>8.4f} {c:>8.4f} "
              f"{mean:>8.4f} {mn:>8.4f} {verdict:<16}")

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

    print(f"\n{'=' * 75}")
    print("WHAT THIS TELLS US")
    print(f"{'=' * 75}")
    print("""
  If Self-Replay (no old data) approaches Oracle Replay performance,
  it means the model can maintain knowledge through self-generated
  rehearsal alone -- genuine continual learning without external memory.

  If Elastic+Oracle outperforms plain Oracle Replay, the frozen base
  weights provide structural stability beyond what replay alone offers.

  If Phase 3 (rediscovering A) is easier than Phase 1 (first learning B),
  it suggests the model retains latent knowledge even when accuracy drops.
""")


if __name__ == '__main__':
    main()
