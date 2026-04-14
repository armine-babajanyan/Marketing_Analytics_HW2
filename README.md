# Homework 2 — Bayesian A/B Testing with Multi-Armed Bandits

Implementation of **Epsilon-Greedy** (decaying ε = 1/t) and **Thompson Sampling**
(Gaussian reward, known precision) for a 4-arm advertisement A/B test.

- **Bandit rewards (true means):** `[1, 2, 3, 4]`
- **Number of trials:** `20,000`
- **Reward model:** `X ~ N(μ, 1)` — Gaussian with known precision τ = 1
- **TS prior:** `μ ~ N(0, 1)` (conjugate Normal-Normal update)

Based on the class slides *DS-223 Bayesian A/B Testing* (Karen Hovhannisyan, AUA).

## Repository layout

```
.
├── Bandit.py            # Main implementation (all classes + experiment pipeline)
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── bandit_rewards.csv   # Generated after running — per-pull log
├── plot1_learning_process.png   # Generated — learning curves (linear & log)
└── plot2_comparison.png         # Generated — cumulative reward/regret comparison
```

## Installation

```bash
pip install -r requirements.txt
```

## Running

```bash
python Bandit.py
```

This will:

1. Run 20,000 trials of Epsilon-Greedy.
2. Run 20,000 trials of Thompson Sampling.
3. Append every pull `(Bandit, Reward, Algorithm)` to `bandit_rewards.csv`.
4. Log cumulative reward and cumulative regret for each algorithm via `loguru`.
5. Save two plots:
   - `plot1_learning_process.png` — average reward vs. trial (linear + log-x) per algorithm.
   - `plot2_comparison.png` — cumulative reward & cumulative regret side-by-side.

## Algorithms — at a glance

### Epsilon-Greedy (decaying ε = 1/t)

At trial `t`:
- With probability `ε(t) = 1/t` → pull a uniformly random arm (explore).
- Otherwise → pull the arm with the highest running mean estimate (exploit).
- Update the running mean of the chosen arm incrementally.

### Thompson Sampling (Gaussian, known precision τ)

Posterior update after observing rewards `x₁, …, x_N` on a given arm:

```
λ = λ₀ + N·τ
m = (τ · Σ xᵢ + λ₀ · m₀) / λ
```

At each trial we draw one sample from every arm's posterior `N(m, 1/λ)` and
pull the arm with the largest draw.

## Example output (seed=42)

```
Epsilon-Greedy — cumulative reward ≈ 79,734    cumulative regret ≈ 266
Thompson       — cumulative reward ≈ 79,369    cumulative regret ≈ 631
```

Both algorithms identify arm #4 (true mean = 4) as optimal and converge their
estimates to the true values. The exact numbers depend on the random seed.

## Bonus — suggested improvements

See the end of `Bandit.py` for a detailed list: smarter ε-decay schedules
(`max(ε_min, ε₀ · αᵗ)`, logarithmic decay), UCB1, Thompson Sampling with
unknown precision (Normal-Gamma prior), Bayesian early-stopping, contextual
bandits (LinUCB), batched updates for live deployments, and seed-averaged
evaluation for statistically sound comparison.
