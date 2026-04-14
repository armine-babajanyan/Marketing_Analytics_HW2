"""
Bandit.py
=========


This module implements a simulation of an A/B test across four advertisement
options (bandits) using two classic explore-exploit strategies:

1. Epsilon-Greedy with a decaying epsilon schedule :math:`\\epsilon(t) = 1/t`.
2. Thompson Sampling with Gaussian reward and known precision
   (conjugate Normal-Normal update).

"""

from abc import ABC, abstractmethod
from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from loguru import logger


BANDIT_REWARDS: List[float] = [1, 2, 3, 4]
"""True mean reward of each of the four advertisement bandits."""

NUM_TRIALS: int = 20000
"""Total number of pulls each algorithm performs during its experiment."""

CSV_PATH: str = "bandit_rewards.csv"
"""Destination file where per-pull rewards are stored."""

np.random.seed(100)


class Bandit(ABC):
    """Abstract base class defining the Bandit interface.

    Any concrete bandit algorithm (Epsilon-Greedy, Thompson Sampling, UCB, ...)
    inherits from this class and implements the five abstract methods below.

    :param p: The true mean (or probability) of the bandit's reward.
    """

    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        pass


class Visualization:
    """Plotting helpers for bandit learning curves and head-to-head comparison."""

    @staticmethod
    def plot1(eg_rewards: np.ndarray,
              ts_rewards: np.ndarray,
              optimal_reward: float) -> None:
        """Visualize the learning process (average reward per trial) of each algorithm.

        Produces a 2 x 2 grid: linear and log-scale x-axis for each algorithm.
        This shows how quickly each algorithm's *running average reward* converges
        towards the optimal arm's mean.

        :param eg_rewards: Rewards collected by Epsilon-Greedy, shape ``(NUM_TRIALS,)``.
        :param ts_rewards: Rewards collected by Thompson Sampling, shape ``(NUM_TRIALS,)``.
        :param optimal_reward: True mean reward of the best arm.
        """
        trials = np.arange(1, len(eg_rewards) + 1)
        eg_avg = np.cumsum(eg_rewards) / trials
        ts_avg = np.cumsum(ts_rewards) / trials

        fig, axes = plt.subplots(2, 2, figsize=(13, 8))

        # --- Epsilon-Greedy — linear and log
        axes[0, 0].plot(trials, eg_avg, label="E-Greedy avg reward", color="tab:blue")
        axes[0, 0].axhline(optimal_reward, color="red", linestyle="--", label="Optimal")
        axes[0, 0].set_title("Epsilon-Greedy — linear scale")
        axes[0, 0].set_xlabel("Trial")
        axes[0, 0].set_ylabel("Average reward")
        axes[0, 0].legend()

        axes[0, 1].plot(trials, eg_avg, label="E-Greedy avg reward", color="tab:blue")
        axes[0, 1].axhline(optimal_reward, color="red", linestyle="--", label="Optimal")
        axes[0, 1].set_xscale("log")
        axes[0, 1].set_title("Epsilon-Greedy — log scale")
        axes[0, 1].set_xlabel("Trial (log)")
        axes[0, 1].set_ylabel("Average reward")
        axes[0, 1].legend()

        # --- Thompson Sampling — linear and log
        axes[1, 0].plot(trials, ts_avg, label="Thompson avg reward", color="tab:green")
        axes[1, 0].axhline(optimal_reward, color="red", linestyle="--", label="Optimal")
        axes[1, 0].set_title("Thompson Sampling — linear scale")
        axes[1, 0].set_xlabel("Trial")
        axes[1, 0].set_ylabel("Average reward")
        axes[1, 0].legend()

        axes[1, 1].plot(trials, ts_avg, label="Thompson avg reward", color="tab:green")
        axes[1, 1].axhline(optimal_reward, color="red", linestyle="--", label="Optimal")
        axes[1, 1].set_xscale("log")
        axes[1, 1].set_title("Thompson Sampling — log scale")
        axes[1, 1].set_xlabel("Trial (log)")
        axes[1, 1].set_ylabel("Average reward")
        axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig("plot1_learning_process.png", dpi=120)
        plt.show()
        logger.info("plot1 saved to plot1_learning_process.png")

    @staticmethod
    def plot2(eg_rewards: np.ndarray,
              ts_rewards: np.ndarray,
              optimal_reward: float) -> None:
        """Compare cumulative rewards and cumulative regrets of the two algorithms.

        :param eg_rewards: Rewards from Epsilon-Greedy.
        :param ts_rewards: Rewards from Thompson Sampling.
        :param optimal_reward: True mean reward of the best arm.
        """
        trials = np.arange(1, len(eg_rewards) + 1)

        eg_cum_reward = np.cumsum(eg_rewards)
        ts_cum_reward = np.cumsum(ts_rewards)

        # Regret at step t = optimal_reward * t - sum of rewards up to t
        eg_cum_regret = optimal_reward * trials - eg_cum_reward
        ts_cum_regret = optimal_reward * trials - ts_cum_reward

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].plot(trials, eg_cum_reward, label="Epsilon-Greedy", color="tab:blue")
        axes[0].plot(trials, ts_cum_reward, label="Thompson Sampling", color="tab:green")
        axes[0].set_title("Cumulative Reward")
        axes[0].set_xlabel("Trial")
        axes[0].set_ylabel("Cumulative reward")
        axes[0].legend()

        axes[1].plot(trials, eg_cum_regret, label="Epsilon-Greedy", color="tab:blue")
        axes[1].plot(trials, ts_cum_regret, label="Thompson Sampling", color="tab:green")
        axes[1].set_title("Cumulative Regret")
        axes[1].set_xlabel("Trial")
        axes[1].set_ylabel("Cumulative regret")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig("plot2_comparison.png", dpi=120)
        plt.show()
        logger.info("plot2 saved to plot2_comparison.png")

    @staticmethod
    def plot3(snapshots: dict, bandit_rewards: List[float]) -> None:
        """Visualize Thompson Sampling posterior distributions over time.

        Reproduces the *"Bandit distributions after N trials"* plot shown on
        slides 136-145 of the lecture.  At each snapshot trial a subplot is
        drawn showing the Gaussian posterior :math:`\\mathcal{N}(m, 1/\\lambda)`
        of every arm, together with a vertical line at its true mean.  As
        trials accumulate, each posterior narrows and centers on the true mean.

        :param snapshots: Dict ``{trial_index: [(m, lambda_, N, true_mean), ...]}``
                          produced by :meth:`ThompsonSampling.experiment`.
        :param bandit_rewards: True mean of each arm (for the plot x-range).
        """
        if not snapshots:
            logger.warning("No snapshots to plot — skipping plot3.")
            return

        trials_sorted = sorted(snapshots.keys())
        n = len(trials_sorted)
        cols = 3 if n >= 3 else n
        rows = (n + cols - 1) // cols

        # Fixed x-range covering all true means with generous padding.
        x_min = min(bandit_rewards) - 3
        x_max = max(bandit_rewards) + 3
        x = np.linspace(x_min, x_max, 400)

        # One consistent color per arm across all subplots.
        colors = plt.cm.tab10(np.linspace(0, 1, len(bandit_rewards)))

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows),
                                 squeeze=False)

        for idx, t in enumerate(trials_sorted):
            ax = axes[idx // cols][idx % cols]
            for k, (m, lam, N, true_mean) in enumerate(snapshots[t]):
                y = norm.pdf(x, loc=m, scale=1.0 / np.sqrt(lam))
                ax.plot(x, y, color=colors[k],
                        label=f"μ={true_mean:.1f}  (N={N})")
                ax.axvline(true_mean, color=colors[k],
                           linestyle=":", alpha=0.4)
            ax.set_title(f"Bandit posteriors after {t} trials")
            ax.set_xlabel("θ (posterior mean of arm)")
            ax.set_ylabel("density")
            ax.legend(fontsize=8)

        # Hide any unused subplot cells.
        for idx in range(n, rows * cols):
            axes[idx // cols][idx % cols].axis("off")

        plt.tight_layout()
        plt.savefig("plot3_posterior_evolution.png", dpi=120)
        plt.show()
        logger.info("plot3 saved to plot3_posterior_evolution.png")


# ============================================================================ #
#                               EPSILON-GREEDY                                 #
# ============================================================================ #
class EpsilonGreedy(Bandit):
    """Epsilon-Greedy multi-armed bandit strategy with decaying epsilon.

    :param p: True mean reward of this arm.
    """

    def __init__(self, p: float):
        """Initialize the arm with a true mean ``p`` and zeroed estimates.

        :param p: True mean reward of this arm.
        """
        self.p: float = float(p)            # true mean
        self.p_estimate: float = 0.0        # running mean estimate
        self.N: int = 0                     # number of pulls
        self.reward_sum: float = 0.0        # sum of observed rewards

    def __repr__(self) -> str:
        """Return a short description including true mean and current estimate."""
        return (f"EpsilonGreedyArm(true_mean={self.p:.3f}, "
                f"estimate={self.p_estimate:.3f}, N={self.N})")

    def pull(self) -> float:
        """Pull the arm and observe a Gaussian reward.

        :return: A sample from :math:`\\mathcal{N}(p, 1)`.
        """
        return float(np.random.randn() + self.p)

    def update(self, x: float) -> None:
        """Update the running mean estimate incrementally.

        Uses the incremental mean update
        :math:`\\hat{\\mu}_N = \\hat{\\mu}_{N-1} + (x - \\hat{\\mu}_{N-1}) / N`.

        :param x: The freshly observed reward.
        """
        self.N += 1
        self.reward_sum += x
        self.p_estimate = self.p_estimate + (x - self.p_estimate) / self.N

    # --- class-level experiment utilities ---------------------------------- #
    @staticmethod
    def experiment(bandit_rewards: List[float] = BANDIT_REWARDS,
                   num_trials: int = NUM_TRIALS
                   ) -> Tuple[List["EpsilonGreedy"], np.ndarray, np.ndarray]:
        """Run the full Epsilon-Greedy experiment.

        At trial ``t`` (1-indexed) the decaying epsilon is :math:`\\epsilon = 1/t`.
        With probability :math:`\\epsilon` a random arm is chosen (explore), else
        the arm with the highest estimate is chosen (exploit).

        :param bandit_rewards: True mean reward of each arm.
        :param num_trials: Number of pulls to run.
        :return: Tuple ``(bandits, rewards, chosen_arms)`` where
                 ``bandits`` is the list of ``EpsilonGreedy`` objects,
                 ``rewards`` is an array of observed rewards,
                 ``chosen_arms`` is an array of arm indices selected at every step.
        """
        bandits: List[EpsilonGreedy] = [EpsilonGreedy(p) for p in bandit_rewards]
        rewards = np.empty(num_trials)
        chosen = np.empty(num_trials, dtype=int)

        for t in range(1, num_trials + 1):
            epsilon = 1.0 / t                          # decaying schedule
            if np.random.random() < epsilon:
                j = np.random.randint(len(bandits))    # explore
            else:
                j = int(np.argmax([b.p_estimate for b in bandits]))  # exploit

            x = bandits[j].pull()
            bandits[j].update(x)
            rewards[t - 1] = x
            chosen[t - 1] = j

        return bandits, rewards, chosen

    @staticmethod
    def report(bandits: List["EpsilonGreedy"],
               rewards: np.ndarray,
               chosen: np.ndarray,
               optimal_reward: float,
               csv_path: str = CSV_PATH) -> pd.DataFrame:
        """Persist per-pull results to CSV and log summary statistics.

        :param bandits: The arms used in the experiment.
        :param rewards: Per-trial observed reward.
        :param chosen: Per-trial arm index that was pulled.
        :param optimal_reward: True mean of the best arm (for regret).
        :param csv_path: File to append the per-pull records to.
        :return: A DataFrame with columns ``Bandit``, ``Reward``, ``Algorithm``.
        """
        df = pd.DataFrame({
            "Bandit": [bandits[j].p for j in chosen],
            "Reward": rewards,
            "Algorithm": "EpsilonGreedy",
        })

        # Append (create on first call) to the shared CSV
        header_needed = not _csv_exists(csv_path)
        df.to_csv(csv_path, mode="a", header=header_needed, index=False)

        total_reward = float(rewards.sum())
        avg_reward = total_reward / len(rewards)
        total_regret = float(optimal_reward * len(rewards) - total_reward)
        avg_regret = total_regret / len(rewards)

        logger.info("=" * 60)
        logger.info("Epsilon-Greedy — Report")
        logger.info("=" * 60)
        for b in bandits:
            logger.info(f"  {b}")
        logger.info(f"Cumulative reward : {total_reward:,.2f}")
        logger.info(f"Average reward    : {avg_reward:.4f}")
        logger.info(f"Cumulative regret : {total_regret:,.2f}")
        logger.info(f"Average regret    : {avg_regret:.4f}")

        return df


# ============================================================================ #
#                              THOMPSON SAMPLING                               #
# ============================================================================ #
class ThompsonSampling(Bandit):
    """Thompson Sampling for Gaussian bandits with known precision.

    :param p: True mean reward of this arm (used only by ``pull``).
    """

    # Hyper-parameters — chosen as in the slides (uninformative N(0, 1) prior,
    # known reward precision tau = 1)
    PRIOR_MEAN: float = 0.0
    PRIOR_PRECISION: float = 1.0
    KNOWN_TAU: float = 1.0

    def __init__(self, p: float):
        """Initialize posterior with the prior ``N(PRIOR_MEAN, 1/PRIOR_PRECISION)``.

        :param p: True mean reward of this arm.
        """
        self.p: float = float(p)
        self.m: float = self.PRIOR_MEAN          # posterior mean
        self.lambda_: float = self.PRIOR_PRECISION  # posterior precision
        self.tau: float = self.KNOWN_TAU         # known reward precision
        self.N: int = 0
        self.sum_x: float = 0.0

    @property
    def p_estimate(self) -> float:
        """Posterior mean — used as the point estimate of the arm's true mean."""
        return self.m

    def __repr__(self) -> str:
        """Return a short description including posterior statistics."""
        return (f"ThompsonArm(true_mean={self.p:.3f}, "
                f"post_mean={self.m:.3f}, post_precision={self.lambda_:.2f}, "
                f"N={self.N})")

    def pull(self) -> float:
        """Pull the arm: sample a reward from :math:`\\mathcal{N}(p, 1/\\tau)`.

        :return: One stochastic reward.
        """
        return float(np.random.randn() / np.sqrt(self.tau) + self.p)

    def sample(self) -> float:
        """Draw a sample from the current posterior over the mean.

        :return: One sample from :math:`\\mathcal{N}(m, 1/\\lambda)`.
        """
        return float(np.random.randn() / np.sqrt(self.lambda_) + self.m)

    def update(self, x: float) -> None:
        """Conjugate Normal–Normal posterior update with known precision.

        :param x: The freshly observed reward.
        """
        self.lambda_ += self.tau
        self.sum_x += x
        self.m = (self.tau * self.sum_x
                  + self.PRIOR_PRECISION * self.PRIOR_MEAN) / self.lambda_
        self.N += 1

    # --- class-level experiment utilities ---------------------------------- #
    SNAPSHOT_TRIALS: Tuple[int, ...] = (5, 10, 50, 200, 1000, 5000, 20000)

    @staticmethod
    def experiment(bandit_rewards: List[float] = BANDIT_REWARDS,
                   num_trials: int = NUM_TRIALS,
                   snapshot_trials: Tuple[int, ...] = SNAPSHOT_TRIALS
                   ) -> Tuple[List["ThompsonSampling"], np.ndarray, np.ndarray, dict]:
        """Run the full Thompson Sampling experiment.

        :param bandit_rewards: True mean reward of each arm.
        :param num_trials: Number of pulls to run.
        :param snapshot_trials: Trial indices at which to snapshot each arm's
                                posterior ``(m, lambda, N)`` — used for plot3.
        :return: Tuple ``(bandits, rewards, chosen_arms, snapshots)`` where
                 ``snapshots`` is a dict mapping trial index to a list of
                 per-arm ``(m, lambda_, N)`` tuples.
        """
        bandits: List[ThompsonSampling] = [ThompsonSampling(p) for p in bandit_rewards]
        rewards = np.empty(num_trials)
        chosen = np.empty(num_trials, dtype=int)
        snap_set = set(snapshot_trials)
        snapshots: dict = {}

        for t in range(num_trials):
            j = int(np.argmax([b.sample() for b in bandits]))  # Thompson draw
            x = bandits[j].pull()
            bandits[j].update(x)
            rewards[t] = x
            chosen[t] = j

            # Record posteriors AFTER the update at the snapshot trial (1-indexed).
            if (t + 1) in snap_set:
                snapshots[t + 1] = [(b.m, b.lambda_, b.N, b.p) for b in bandits]

        return bandits, rewards, chosen, snapshots

    @staticmethod
    def report(bandits: List["ThompsonSampling"],
               rewards: np.ndarray,
               chosen: np.ndarray,
               optimal_reward: float,
               csv_path: str = CSV_PATH) -> pd.DataFrame:
        """Persist results to CSV and log summary statistics.

        :param bandits: The arms used in the experiment.
        :param rewards: Per-trial observed reward.
        :param chosen: Per-trial arm index that was pulled.
        :param optimal_reward: True mean of the best arm (for regret).
        :param csv_path: File to append the per-pull records to.
        :return: A DataFrame with columns ``Bandit``, ``Reward``, ``Algorithm``.
        """
        df = pd.DataFrame({
            "Bandit": [bandits[j].p for j in chosen],
            "Reward": rewards,
            "Algorithm": "ThompsonSampling",
        })

        header_needed = not _csv_exists(csv_path)
        df.to_csv(csv_path, mode="a", header=header_needed, index=False)

        total_reward = float(rewards.sum())
        avg_reward = total_reward / len(rewards)
        total_regret = float(optimal_reward * len(rewards) - total_reward)
        avg_regret = total_regret / len(rewards)

        logger.info("=" * 60)
        logger.info("Thompson Sampling — Report")
        logger.info("=" * 60)
        for b in bandits:
            logger.info(f"  {b}")
        logger.info(f"Cumulative reward : {total_reward:,.2f}")
        logger.info(f"Average reward    : {avg_reward:.4f}")
        logger.info(f"Cumulative regret : {total_regret:,.2f}")
        logger.info(f"Average regret    : {avg_regret:.4f}")

        return df


# ============================================================================ #
#                                  HELPERS                                     #
# ============================================================================ #
def _csv_exists(path: str) -> bool:
    """Return True iff ``path`` exists as a non-empty file.

    :param path: File path.
    :return: Whether CSV header should be skipped on append.
    """
    import os
    return os.path.exists(path) and os.path.getsize(path) > 0


def comparison() -> None:
    """Run both algorithms end-to-end and produce visual & numeric comparisons.

    This is the "think of a way to compare the performances" step.  It:

    * deletes any previous CSV so the fresh run is self-contained,
    * runs Epsilon-Greedy and Thompson Sampling with identical settings,
    * produces the two required plots (learning process & cumulative metrics),
    * logs a side-by-side summary of cumulative reward and regret.
    """
    import os
    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)
        logger.debug(f"Removed stale {CSV_PATH}")

    optimal = max(BANDIT_REWARDS)

    # ---- Epsilon-Greedy
    logger.info(">>> Running Epsilon-Greedy experiment ...")
    eg_bandits, eg_rewards, eg_chosen = EpsilonGreedy.experiment()
    EpsilonGreedy.report(eg_bandits, eg_rewards, eg_chosen, optimal)

    # ---- Thompson Sampling
    logger.info(">>> Running Thompson Sampling experiment ...")
    ts_bandits, ts_rewards, ts_chosen, ts_snapshots = ThompsonSampling.experiment()
    ThompsonSampling.report(ts_bandits, ts_rewards, ts_chosen, optimal)

    # ---- Plots
    Visualization.plot1(eg_rewards, ts_rewards, optimal)
    Visualization.plot2(eg_rewards, ts_rewards, optimal)
    Visualization.plot3(ts_snapshots, BANDIT_REWARDS)

    # ---- Side-by-side numeric summary
    eg_total = float(eg_rewards.sum())
    ts_total = float(ts_rewards.sum())
    eg_regret = optimal * NUM_TRIALS - eg_total
    ts_regret = optimal * NUM_TRIALS - ts_total

    logger.info("=" * 60)
    logger.info("SIDE-BY-SIDE COMPARISON")
    logger.info("=" * 60)
    logger.info(f"{'Metric':<25}{'E-Greedy':>15}{'Thompson':>15}")
    logger.info(f"{'Cumulative reward':<25}{eg_total:>15,.2f}{ts_total:>15,.2f}")
    logger.info(f"{'Cumulative regret':<25}{eg_regret:>15,.2f}{ts_regret:>15,.2f}")
    winner = "Thompson Sampling" if ts_total > eg_total else "Epsilon-Greedy"
    logger.info(f"Winner by cumulative reward : {winner}")
    logger.info(f"Rewards saved to            : {CSV_PATH}")




