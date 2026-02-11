"""
Learning strategies for the Living Transformer.

Each strategy defines HOW the model updates its weights from every input/output
during inference. All share a common interface so they can be swapped and compared.

The core question: how do you learn continuously without forgetting?

Strategies implemented:
  1. Frozen         — baseline, no updates (pure stability)
  2. NaiveOnlineSGD — backprop every input (pure plasticity)
  3. FastWeights    — low-rank adapters with decay (two-speed system)
  4. SurpriseGated  — only learn when the model is wrong
  5. Hebbian        — local learning rules, no backprop
  6. EWC            — penalize changes to important weights
  7. ReplayMixed    — mix old+new data during online learning
  8. ElasticFastWeights — fast weights with surprise gating + replay
  9. BufferedSelfReplay — self-generated replay (dreaming)
 10. OGD            — orthogonal gradient descent (zero-replay)
 11. SelfDistillation — learning without forgetting / LwF (zero-replay)
 12. GradientMask   — parameter partitioning per task (zero-replay)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from copy import deepcopy


# ================================================================
# Base class
# ================================================================

class LearningStrategy(ABC):
    """Interface for all living model learning strategies."""

    @abstractmethod
    def attach(self, model):
        """Initialize strategy for a model. Called once before living mode."""
        pass

    @abstractmethod
    def step(self, model, input_seq, logits, attentions):
        """
        One learning step from a forward pass.

        Args:
            model: TinyGPT model
            input_seq: token IDs (B, T)
            logits: output logits (B, T, V)
            attentions: list of attention tensors per layer

        Returns:
            dict of metrics (loss, updated, etc.)
        """
        pass

    def detach(self, model):
        """Cleanup when strategy is removed."""
        pass


# ================================================================
# Strategy 1: Frozen (baseline)
# ================================================================

class FrozenStrategy(LearningStrategy):
    """
    No learning. The model never changes.

    Serves as the pure-stability baseline.
    Expected: perfect old accuracy, zero adaptation.
    """

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = False

    def step(self, model, input_seq, logits, attentions):
        with torch.no_grad():
            target = input_seq[:, 1:]
            pred = logits[:, :-1, :].contiguous()
            loss = F.cross_entropy(
                pred.reshape(-1, pred.size(-1)),
                target.reshape(-1)
            )
        return {'loss': loss.item(), 'updated': False}


# ================================================================
# Strategy 2: Naive Online SGD
# ================================================================

class NaiveOnlineSGD(LearningStrategy):
    """
    Backprop on every input. Self-supervised: next-token prediction.

    The simplest possible online learning. Every token the model sees
    becomes a training example. No protection against forgetting.

    Expected: fast adaptation, catastrophic forgetting of old distribution.
    """

    def __init__(self, lr=1e-4):
        self.lr = lr
        self.optimizer = None

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {'loss': loss.item(), 'updated': True}


# ================================================================
# Strategy 3: Fast Weights (two-speed system)
# ================================================================

class FastWeightStrategy(LearningStrategy):
    """
    Inspired by Ba & Hinton (2016) and biological synaptic plasticity.

    Two sets of weights:
      - Slow (frozen): the pretrained model, never changes
      - Fast (adapters): low-rank A@B matrices added via hooks, trained online

    Fast weights decay exponentially each step, acting as fading memory.
    This is like synaptic short-term potentiation vs long-term potentiation.

    W_effective = W_frozen + A @ B
    After each step: A *= decay, B *= decay

    Expected: moderate adaptation, good stability, graceful forgetting.
    """

    def __init__(self, rank=4, lr=1e-3, decay=0.995):
        self.rank = rank
        self.lr = lr
        self.decay = decay
        self.adapters = None
        self.hooks = []
        self.optimizer = None

    def attach(self, model):
        # Clean up any previous state
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

        # Freeze base weights — they become the "slow" system
        for p in model.parameters():
            p.requires_grad = False

        # Create low-rank adapters for each Linear layer (the "fast" system)
        self.adapters = nn.ModuleDict()
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                safe_name = name.replace('.', '__')
                A = nn.Linear(module.in_features, self.rank, bias=False)
                B = nn.Linear(self.rank, module.out_features, bias=False)
                # B starts at zero → adapter initially has no effect
                nn.init.zeros_(B.weight)
                nn.init.kaiming_uniform_(A.weight)
                self.adapters[safe_name] = nn.ModuleDict({'A': A, 'B': B})

                # Forward hook: output += input @ A^T @ B^T
                hook = module.register_forward_hook(self._make_hook(self.adapters[safe_name]))
                self.hooks.append(hook)

        device = next(model.parameters()).device
        self.adapters = self.adapters.to(device)
        self.optimizer = torch.optim.Adam(self.adapters.parameters(), lr=self.lr)

    def _make_hook(self, adapter):
        def hook(module, input, output):
            x = input[0]
            delta = adapter['B'](adapter['A'](x))
            return output + delta
        return hook

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Exponential decay — fast weights fade like short-term memory
        with torch.no_grad():
            for adapter in self.adapters.values():
                adapter['A'].weight.data *= self.decay
                adapter['B'].weight.data *= self.decay

        return {'loss': loss.item(), 'updated': True}

    def detach(self, model):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


# ================================================================
# Strategy 4: Surprise-Gated Learning
# ================================================================

class SurpriseGatedStrategy(LearningStrategy):
    """
    Only update when the model is WRONG (high loss = high surprise).

    Learning rate scales with surprise:
        gate = sigmoid(scale * (loss - threshold))
        effective_lr = base_lr * gate

    When confident and correct (low loss): gate ≈ 0 → no update → stability.
    When wrong (high loss): gate ≈ 1 → full update → plasticity.

    This directly addresses the stability-plasticity dilemma:
    familiar inputs don't change the model, novel inputs do.

    Expected: selective adaptation, best stability-plasticity balance.
    """

    def __init__(self, base_lr=5e-4, surprise_threshold=2.0, scale=2.0):
        self.base_lr = base_lr
        self.surprise_threshold = surprise_threshold
        self.scale = scale
        self.optimizer = None

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.base_lr)

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        surprise = loss.item()

        # Sigmoid gate: smooth transition from "don't learn" to "learn hard"
        gate = torch.sigmoid(
            torch.tensor(self.scale * (surprise - self.surprise_threshold))
        ).item()

        effective_lr = self.base_lr * gate
        for pg in self.optimizer.param_groups:
            pg['lr'] = effective_lr

        updated = gate > 0.01
        if updated:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return {
            'loss': surprise,
            'updated': updated,
            'gate': gate,
            'effective_lr': effective_lr,
        }


# ================================================================
# Strategy 5: Hebbian (local learning rules, no backprop)
# ================================================================

class HebbianStrategy(LearningStrategy):
    """
    Local learning rules inspired by neuroscience. NO BACKPROPAGATION.

    For each Linear layer:
        dW = eta * (output^T @ input) / N  -  lambda * W

    "Neurons that fire together, wire together" + weight decay.
    This is Oja's rule — Hebbian learning with normalization
    to prevent unbounded weight growth.

    The radical idea: each layer adapts based only on its own local
    activation statistics. No global loss signal. No backward pass.
    This is how biological neural networks actually learn.

    Expected: unpredictable but biologically interesting. May show
    emergent adaptation without explicit optimization.
    """

    def __init__(self, lr=1e-5, weight_decay=1e-3):
        self.lr = lr
        self.weight_decay = weight_decay
        self.activations = {}
        self.hooks = []

    def attach(self, model):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.activations.clear()

        # No gradients needed — we don't use backprop
        for p in model.parameters():
            p.requires_grad = False

        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                hook = module.register_forward_hook(self._capture_hook(name))
                self.hooks.append(hook)

    def _capture_hook(self, name):
        def hook(module, input, output):
            # Store detached copies of activations
            self.activations[name] = (input[0].detach(), output.detach())
        return hook

    def step(self, model, input_seq, logits, attentions):
        # Compute loss for metrics only (no backprop)
        with torch.no_grad():
            target = input_seq[:, 1:]
            pred = logits[:, :-1, :].contiguous()
            loss = F.cross_entropy(
                pred.reshape(-1, pred.size(-1)),
                target.reshape(-1)
            )

        # Apply Hebbian update to each Linear layer
        with torch.no_grad():
            for name, module in model.named_modules():
                if name in self.activations and isinstance(module, nn.Linear):
                    inp, out = self.activations[name]

                    # Flatten batch and sequence dims
                    inp_flat = inp.reshape(-1, inp.size(-1))  # (N, in_features)
                    out_flat = out.reshape(-1, out.size(-1))  # (N, out_features)

                    N = inp_flat.size(0)

                    # Hebbian: dW = eta * (out^T @ in) / N
                    # Weight has shape (out_features, in_features)
                    hebbian = (out_flat.t() @ inp_flat) / N

                    # Weight decay prevents unbounded growth (Oja's rule)
                    decay = self.weight_decay * module.weight.data

                    module.weight.data += self.lr * (hebbian - decay)

        self.activations.clear()
        return {'loss': loss.item(), 'updated': True}

    def detach(self, model):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.activations.clear()


# ================================================================
# Strategy 6: Elastic Weight Consolidation (EWC)
# ================================================================

class EWCStrategy(LearningStrategy):
    """
    Kirkpatrick et al. (2017): "Overcoming catastrophic forgetting."

    Key insight: not all weights are equally important. Some weights
    are critical for the old task (high Fisher Information), others
    are free to change.

    Loss = CE_loss + (lambda/2) * sum_i F_i * (theta_i - theta_i*)^2

    Where F_i is the diagonal Fisher Information Matrix (how much
    the loss changes if weight i changes) and theta_i* are the
    optimal weights from pretraining.

    Expected: good at preventing forgetting, moderate adaptation.
    The model can only adapt using its "free" parameters.
    """

    def __init__(self, lr=1e-4, ewc_lambda=100.0, fisher_samples=200):
        self.lr = lr
        self.ewc_lambda = ewc_lambda
        self.fisher_samples = fisher_samples
        self.fisher = {}
        self.optimal_params = {}
        self.optimizer = None

    def compute_fisher(self, model, data_generator, n_samples=None):
        """
        Compute diagonal Fisher Information Matrix from sample data.
        Call AFTER pretraining, BEFORE living mode.

        Uses the empirical Fisher: E[grad(log p(y|x))^2] estimated from
        the model's own output distribution (not the true labels).
        This avoids the zero-gradient problem when the model is perfectly fit.
        """
        n_samples = n_samples or self.fisher_samples
        model.train()

        fisher = {name: torch.zeros_like(param)
                  for name, param in model.named_parameters()}

        for _ in range(n_samples):
            seq = data_generator()
            if seq.dim() == 1:
                seq = seq.unsqueeze(0)

            logits, _ = model(seq)

            # FIX: Use sampled outputs from the model's own distribution
            # instead of true labels. This gives non-zero Fisher even when
            # the model is perfectly fit (loss ~ 0, grads ~ 0).
            with torch.no_grad():
                probs = F.softmax(logits[:, :-1, :].contiguous(), dim=-1)
                sampled = torch.multinomial(
                    probs.reshape(-1, probs.size(-1)), 1
                ).reshape(probs.shape[:2])

            pred = logits[:, :-1, :].contiguous()
            loss = F.cross_entropy(
                pred.reshape(-1, pred.size(-1)),
                sampled.reshape(-1)
            )

            model.zero_grad()
            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.data ** 2 / n_samples

        self.fisher = fisher

        # Store the pretrained weights as the "anchor"
        for name, param in model.named_parameters():
            self.optimal_params[name] = param.data.clone()

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True

        # Only set optimal params if Fisher wasn't precomputed
        if not self.optimal_params:
            for name, param in model.named_parameters():
                self.optimal_params[name] = param.data.clone()

        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()

        ce_loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        # EWC penalty: penalize changing important weights
        ewc_loss = torch.tensor(0.0, device=input_seq.device)
        for name, param in model.named_parameters():
            if name in self.fisher:
                ewc_loss = ewc_loss + (
                    self.fisher[name] * (param - self.optimal_params[name]) ** 2
                ).sum()

        total_loss = ce_loss + 0.5 * self.ewc_lambda * ewc_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            'loss': ce_loss.item(),
            'ewc_penalty': ewc_loss.item(),
            'total_loss': total_loss.item(),
            'updated': True,
        }


# ================================================================
# Strategy 7: Replay-Mixed (interleave old + new data)
# ================================================================

class ReplayMixedStrategy(LearningStrategy):
    """
    The simplest anti-forgetting approach: mix old data with new data.

    Each step, generate a replay batch from the old distribution and
    train on both old + new simultaneously. The model never fully forgets
    because it keeps seeing examples from the old distribution.

    This is inspired by experience replay from reinforcement learning
    and complementary learning systems theory (hippocampal replay).

    The mix_ratio controls stability vs plasticity:
      0.0 = only new data (same as NaiveSGD)
      0.5 = equal mix
      1.0 = only old data (no adaptation)

    Expected: strong baseline. Hard to beat on the stability-plasticity
    tradeoff, but requires access to old data (or a generative model of it).
    """

    def __init__(self, old_data_fn, lr=1e-4, mix_ratio=0.5,
                 seq_len=16, vocab_size=16):
        self.old_data_fn = old_data_fn
        self.lr = lr
        self.mix_ratio = mix_ratio
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.optimizer = None

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

    def step(self, model, input_seq, logits, attentions):
        device = input_seq.device
        batch_size = input_seq.size(0)

        # Compute loss on new data (already forwarded)
        target_new = input_seq[:, 1:]
        pred_new = logits[:, :-1, :].contiguous()
        loss_new = F.cross_entropy(
            pred_new.reshape(-1, pred_new.size(-1)),
            target_new.reshape(-1)
        )

        # Generate and forward replay batch from old distribution
        replay_seq = self.old_data_fn(batch_size, self.seq_len, self.vocab_size).to(device)
        replay_logits, _ = model(replay_seq)
        target_old = replay_seq[:, 1:]
        pred_old = replay_logits[:, :-1, :].contiguous()
        loss_old = F.cross_entropy(
            pred_old.reshape(-1, pred_old.size(-1)),
            target_old.reshape(-1)
        )

        # Weighted combination
        r = self.mix_ratio
        loss = (1 - r) * loss_new + r * loss_old

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            'loss': loss.item(),
            'loss_new': loss_new.item(),
            'loss_old': loss_old.item(),
            'updated': True,
        }


# ================================================================
# Strategy 8: Elastic Fast Weights (combined approach)
# ================================================================

class ElasticFastWeightStrategy(LearningStrategy):
    """
    THE HYBRID: combines the best ideas from multiple strategies.

    Architecture:
      - Base weights: frozen (stability)
      - Low-rank adapters: trainable, with decay (plasticity)
      - Surprise gate: only update when the model is wrong
      - Replay: periodically reinforce old knowledge

    This is the "complementary learning system" approach:
      - Slow pathway (base weights) = neocortex (stable knowledge)
      - Fast pathway (adapters) = hippocampus (rapid learning)
      - Surprise gate = novelty detection (amygdala)
      - Replay = memory consolidation (sleep/dreaming)

    Expected: best overall stability-plasticity balance.
    """

    def __init__(self, old_data_fn, rank=8, lr=5e-4, decay=0.999,
                 surprise_threshold=1.0, replay_ratio=0.3,
                 seq_len=16, vocab_size=16):
        self.old_data_fn = old_data_fn
        self.rank = rank
        self.lr = lr
        self.decay = decay
        self.surprise_threshold = surprise_threshold
        self.replay_ratio = replay_ratio
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.adapters = None
        self.hooks = []
        self.optimizer = None
        # Adaptive threshold: exponential moving average of loss
        self.ema_loss = None
        self.ema_alpha = 0.1

    def attach(self, model):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

        # Freeze base
        for p in model.parameters():
            p.requires_grad = False

        # Low-rank adapters (higher rank than basic FastWeights for more capacity)
        self.adapters = nn.ModuleDict()
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                safe_name = name.replace('.', '__')
                A = nn.Linear(module.in_features, self.rank, bias=False)
                B = nn.Linear(self.rank, module.out_features, bias=False)
                nn.init.zeros_(B.weight)
                nn.init.kaiming_uniform_(A.weight)
                self.adapters[safe_name] = nn.ModuleDict({'A': A, 'B': B})

                hook = module.register_forward_hook(self._make_hook(self.adapters[safe_name]))
                self.hooks.append(hook)

        device = next(model.parameters()).device
        self.adapters = self.adapters.to(device)
        self.optimizer = torch.optim.Adam(self.adapters.parameters(), lr=self.lr)
        self.ema_loss = None

    def _make_hook(self, adapter):
        def hook(module, input, output):
            x = input[0]
            delta = adapter['B'](adapter['A'](x))
            return output + delta
        return hook

    def step(self, model, input_seq, logits, attentions):
        device = input_seq.device
        batch_size = input_seq.size(0)

        # Loss on new data
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss_new = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        current_loss = loss_new.item()

        # Adaptive surprise threshold using EMA
        if self.ema_loss is None:
            self.ema_loss = current_loss
        else:
            self.ema_loss = (1 - self.ema_alpha) * self.ema_loss + self.ema_alpha * current_loss

        # Surprise gate: learn more when loss is above the running average
        surprise = current_loss - self.ema_loss * 0.5  # threshold at half the EMA
        gate = torch.sigmoid(torch.tensor(2.0 * surprise)).item()
        gate = max(gate, 0.1)  # always maintain a minimum learning rate

        # Replay: reinforce old knowledge
        replay_seq = self.old_data_fn(batch_size, self.seq_len, self.vocab_size).to(device)
        replay_logits, _ = model(replay_seq)
        target_old = replay_seq[:, 1:]
        pred_old = replay_logits[:, :-1, :].contiguous()
        loss_old = F.cross_entropy(
            pred_old.reshape(-1, pred_old.size(-1)),
            target_old.reshape(-1)
        )

        # Combined loss: new learning (gated) + replay
        r = self.replay_ratio
        total_loss = gate * (1 - r) * loss_new + r * loss_old

        # Scale optimizer LR with gate
        for pg in self.optimizer.param_groups:
            pg['lr'] = self.lr * gate

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        # Gentle decay on adapters
        with torch.no_grad():
            for adapter in self.adapters.values():
                adapter['A'].weight.data *= self.decay
                adapter['B'].weight.data *= self.decay

        return {
            'loss': current_loss,
            'loss_old': loss_old.item(),
            'gate': gate,
            'ema_loss': self.ema_loss,
            'updated': True,
        }

    def detach(self, model):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


# ================================================================
# Strategy 9: Buffered Self-Replay (NO access to old data)
# ================================================================

class BufferedSelfReplay(LearningStrategy):
    """
    Self-generated replay: the model dreams its own training data.

    Instead of requiring access to old training distributions,
    the model generates sequences from its own learned distribution and
    replays them. Analogous to hippocampal replay during sleep.

    Protocol:
      1. At attach time, auto-regressively sample sequences and store them.
      2. During online learning, mix new data with buffer samples.
      3. Call refresh_buffer() between phases to capture current knowledge.
    """

    def __init__(self, lr=1e-4, buffer_size=256, replay_ratio=0.5,
                 seq_len=16, temperature=0.8):
        self.lr = lr
        self.buffer_size = buffer_size
        self.replay_ratio = replay_ratio
        self.seq_len = seq_len
        self.temperature = temperature
        self.buffer = []
        self.optimizer = None

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        self.refresh_buffer(model)

    @torch.no_grad()
    def refresh_buffer(self, model):
        """Fill buffer with auto-regressively generated sequences."""
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        self.buffer = []

        for _ in range(self.buffer_size):
            seq = torch.randint(0, model.vocab_size, (1, 1), device=device)
            for _ in range(self.seq_len - 1):
                logits, _ = model(seq)
                probs = F.softmax(logits[:, -1, :] / self.temperature, dim=-1)
                next_tok = torch.multinomial(probs, 1)
                seq = torch.cat([seq, next_tok], dim=1)
            self.buffer.append(seq.squeeze(0))

        if was_training:
            model.train()

    def _sample_buffer(self, batch_size, device):
        indices = torch.randint(0, len(self.buffer), (batch_size,))
        return torch.stack([self.buffer[i] for i in indices]).to(device)

    def step(self, model, input_seq, logits, attentions):
        device = input_seq.device
        batch_size = input_seq.size(0)

        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss_new = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        replay_batch = self._sample_buffer(batch_size, device)
        replay_logits, _ = model(replay_batch)
        target_old = replay_batch[:, 1:]
        pred_old = replay_logits[:, :-1, :].contiguous()
        loss_old = F.cross_entropy(
            pred_old.reshape(-1, pred_old.size(-1)),
            target_old.reshape(-1)
        )

        r = self.replay_ratio
        loss = (1 - r) * loss_new + r * loss_old

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {
            'loss': loss.item(),
            'loss_new': loss_new.item(),
            'loss_old': loss_old.item(),
            'buffer_size': len(self.buffer),
            'updated': True,
        }


# ================================================================
# Strategy 10: Orthogonal Gradient Descent (OGD) — zero replay
# ================================================================

class OrthogonalGradientDescent(LearningStrategy):
    """
    Project new-task gradients to be orthogonal to old-task gradient space.

    Core idea (Farajtabar et al., 2020): if we store a basis of gradient
    directions that were important for old tasks, we can project new gradients
    into the orthogonal complement — updating the model in directions that
    don't interfere with old knowledge.

    Protocol:
      1. After pretraining (or any phase), call snapshot_gradients(model, data_fn)
         to record important gradient directions for the current task.
      2. During online learning, each gradient is projected: g' = g - G @ G^T @ g
         where G is the (truncated) basis of old gradient directions.
      3. The model only updates in the "free" subspace.

    Zero replay: no old data needed at inference time — only gradient directions
    stored from prior phases.

    Expected: good stability (updates can't interfere with old tasks by
    construction), possibly limited plasticity if the free subspace is small.
    """

    def __init__(self, lr=1e-4, n_basis=50, seq_len=16, vocab_size=16):
        self.lr = lr
        self.n_basis = n_basis
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.optimizer = None
        # Stored gradient basis: list of flat gradient vectors
        self.gradient_basis = []  # each is a 1D tensor

    def snapshot_gradients(self, model, data_fn, n_samples=None, device='cpu'):
        """
        Record gradient directions from the current task.
        Call AFTER training on a distribution, BEFORE switching to the next.
        """
        n_samples = n_samples or self.n_basis
        model.train()
        grads = []

        for _ in range(n_samples):
            seq = data_fn(1, self.seq_len, self.vocab_size).to(device)
            logits, _ = model(seq)
            target = seq[:, 1:]
            pred = logits[:, :-1, :].contiguous()
            loss = F.cross_entropy(
                pred.reshape(-1, pred.size(-1)),
                target.reshape(-1)
            )
            model.zero_grad()
            loss.backward()

            # Flatten all gradients into one vector
            g = torch.cat([
                p.grad.flatten() for p in model.parameters()
                if p.grad is not None
            ])
            grads.append(g)

        # Stack and compute SVD to get orthonormal basis of gradient space
        G = torch.stack(grads)  # (n_samples, n_params)
        # Truncated SVD: keep top-k singular vectors
        k = min(self.n_basis, G.shape[0], G.shape[1])
        U, S, Vh = torch.linalg.svd(G, full_matrices=False)
        # Vh rows are the principal gradient directions
        basis_vectors = Vh[:k]  # (k, n_params)

        # Accumulate basis (for multiple phases)
        for i in range(basis_vectors.shape[0]):
            self.gradient_basis.append(basis_vectors[i].detach().cpu())

        # Re-orthogonalize the full basis if it's grown large
        if len(self.gradient_basis) > self.n_basis:
            full = torch.stack(self.gradient_basis)
            U2, S2, Vh2 = torch.linalg.svd(full, full_matrices=False)
            self.gradient_basis = [
                Vh2[i] for i in range(min(self.n_basis, Vh2.shape[0]))
            ]

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

    def _project_gradients(self, model):
        """Project current gradients orthogonal to stored basis."""
        if not self.gradient_basis:
            return  # No basis yet, nothing to project

        device = next(model.parameters()).device

        # Flatten current gradient
        grad_flat = torch.cat([
            p.grad.flatten() for p in model.parameters()
            if p.grad is not None
        ]).to(device)

        # Build basis matrix on device
        G = torch.stack(self.gradient_basis).to(device)  # (k, n_params)

        # Project: g' = g - G^T @ G @ g
        projections = G @ grad_flat  # (k,)
        removal = G.t() @ projections  # (n_params,)
        grad_projected = grad_flat - removal

        # Write back to model parameters
        offset = 0
        for p in model.parameters():
            if p.grad is not None:
                numel = p.grad.numel()
                p.grad.data = grad_projected[offset:offset + numel].reshape(p.grad.shape)
                offset += numel

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        self.optimizer.zero_grad()
        loss.backward()

        # Project gradients to orthogonal subspace
        self._project_gradients(model)

        self.optimizer.step()

        return {
            'loss': loss.item(),
            'n_basis': len(self.gradient_basis),
            'updated': True,
        }


# ================================================================
# Strategy 11: Self-Distillation / Learning without Forgetting (LwF)
# ================================================================

class SelfDistillation(LearningStrategy):
    """
    Learning without Forgetting (Li & Hoiem, 2017).

    Keep a frozen snapshot of the model from before the distribution shift.
    When training on new data, add a KL-divergence penalty that prevents
    the model's output distribution from drifting too far from the snapshot.

    Loss = CE(new_data) + alpha * KL(current_model || frozen_snapshot)

    The KL term is computed on the NEW inputs — no old data needed.
    The frozen model acts as a "soft teacher" that regularizes how the
    live model's predictions change, even on inputs from the new distribution.

    Zero replay: no old data at all. The old knowledge is preserved
    implicitly through the output distribution constraint.

    Expected: good stability on inputs similar to old distribution,
    but may struggle if old and new distributions are very different
    (the teacher's outputs on new data may not carry useful signal).
    """

    def __init__(self, lr=1e-4, alpha=1.0, temperature=2.0):
        self.lr = lr
        self.alpha = alpha  # weight of distillation loss
        self.temperature = temperature  # softens distributions for better KL
        self.optimizer = None
        self.teacher = None  # frozen snapshot

    def snapshot(self, model):
        """Take a frozen snapshot of the current model. Call before each phase."""
        self.teacher = deepcopy(model)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        # If no snapshot yet, take one now
        if self.teacher is None:
            self.snapshot(model)

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()

        # Standard CE loss on new data
        ce_loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        # Distillation loss: KL divergence from teacher on the SAME input
        with torch.no_grad():
            teacher_logits, _ = self.teacher(input_seq)
        teacher_pred = teacher_logits[:, :-1, :].contiguous()

        T = self.temperature
        student_log_probs = F.log_softmax(pred / T, dim=-1)
        teacher_probs = F.softmax(teacher_pred / T, dim=-1)

        # KL(teacher || student) summed over vocab, averaged over tokens
        kl_loss = F.kl_div(
            student_log_probs.reshape(-1, pred.size(-1)),
            teacher_probs.reshape(-1, pred.size(-1)),
            reduction='batchmean',
        ) * (T * T)  # scale by T^2 as per Hinton et al.

        total_loss = ce_loss + self.alpha * kl_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            'loss': ce_loss.item(),
            'kl_loss': kl_loss.item(),
            'total_loss': total_loss.item(),
            'updated': True,
        }


# ================================================================
# Strategy 12: Gradient Masking / Parameter Partitioning
# ================================================================

class GradientMask(LearningStrategy):
    """
    Physically partition model parameters across tasks using binary masks.

    Core idea: different tasks can use different subsets of parameters.
    When learning task B, only update the parameters NOT used by task A.
    This prevents interference by construction — but limits capacity.

    Protocol:
      1. After pretraining on task A, call freeze_task(model, data_fn)
         to identify which parameters are most important for A
         (via gradient magnitude) and mask them.
      2. During online learning, gradients are zeroed for masked params.
      3. Each new task gets its own mask. The model's capacity is split.

    Importance scoring: parameters with high average gradient magnitude
    on the old task are considered "important" and frozen.

    Zero replay: no old data during online learning.

    Expected: perfect stability for masked parameters, but increasingly
    limited plasticity as more tasks consume the parameter budget.
    """

    def __init__(self, lr=1e-4, importance_ratio=0.3, seq_len=16, vocab_size=16):
        self.lr = lr
        self.importance_ratio = importance_ratio  # fraction of params to freeze per task
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.optimizer = None
        # Binary mask: True = frozen (important for some old task)
        self.frozen_mask = {}  # param_name -> bool tensor

    def freeze_task(self, model, data_fn, n_samples=100, device='cpu'):
        """
        Identify the most important parameters for the current task
        and add them to the frozen mask. Call after each training phase.
        """
        model.train()
        importance = {name: torch.zeros_like(param)
                      for name, param in model.named_parameters()}

        for _ in range(n_samples):
            seq = data_fn(4, self.seq_len, self.vocab_size).to(device)
            logits, _ = model(seq)
            target = seq[:, 1:]
            pred = logits[:, :-1, :].contiguous()
            loss = F.cross_entropy(
                pred.reshape(-1, pred.size(-1)),
                target.reshape(-1)
            )
            model.zero_grad()
            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    importance[name] += param.grad.abs() / n_samples

        # For each parameter tensor, find the top-k% most important elements
        for name, imp in importance.items():
            flat = imp.flatten()
            k = max(1, int(flat.numel() * self.importance_ratio))
            threshold = flat.topk(k).values[-1]

            new_mask = imp >= threshold

            if name in self.frozen_mask:
                # Union: once frozen, always frozen
                self.frozen_mask[name] = self.frozen_mask[name] | new_mask
            else:
                self.frozen_mask[name] = new_mask

        # Report how much of the model is now frozen
        total = sum(m.numel() for m in self.frozen_mask.values())
        frozen = sum(m.sum().item() for m in self.frozen_mask.values())
        print(f"    [GradientMask] {frozen}/{total} params frozen "
              f"({100*frozen/total:.1f}%)")

    def attach(self, model):
        for p in model.parameters():
            p.requires_grad = True
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

    def step(self, model, input_seq, logits, attentions):
        target = input_seq[:, 1:]
        pred = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(
            pred.reshape(-1, pred.size(-1)),
            target.reshape(-1)
        )

        self.optimizer.zero_grad()
        loss.backward()

        # Zero out gradients for frozen parameters
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.frozen_mask and param.grad is not None:
                    param.grad.data[self.frozen_mask[name].to(param.device)] = 0.0

        self.optimizer.step()

        frozen_count = sum(m.sum().item() for m in self.frozen_mask.values()) if self.frozen_mask else 0
        return {
            'loss': loss.item(),
            'frozen_params': frozen_count,
            'updated': True,
        }
