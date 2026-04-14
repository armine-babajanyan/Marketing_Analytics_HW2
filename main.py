"""
main.py
=======

Running this file executes the full pipeline:

1. Runs the Epsilon-Greedy experiment (20,000 trials).
2. Runs the Thompson Sampling experiment (20,000 trials).
3. Saves all per-pull records to ``bandit_rewards.csv``.
4. Produces three plots:
     - ``plot1_learning_process.png``        — learning curves (linear + log).
     - ``plot2_comparison.png``              — cumulative reward and regret.
     - ``plot3_posterior_evolution.png``     — Thompson posterior snapshots.
5. Logs cumulative reward and cumulative regret for each algorithm.

Usage
-----
::

    python main.py
"""

from loguru import logger

from Bandit import comparison


if __name__ == "__main__":
    # Demo of the five log levels used throughout the project.
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")

    # Run the full experiment pipeline.
    comparison()
