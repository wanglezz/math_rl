"""
Curriculum-driven difficulty scheduling for RL training.

Innovation Point 2: Dynamically adjusts training problem difficulty
based on model's current pass rate, maximizing the learning signal
by focusing on problems in the "zone of proximal development".
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# MATH dataset difficulty levels
DIFFICULTY_MAP = {
    "Level 1": 1,
    "Level 2": 2,
    "Level 3": 3,
    "Level 4": 4,
    "Level 5": 5,
    "gsm8k": 0,
}


@dataclass
class CurriculumConfig:
    """Configuration for curriculum scheduling."""

    enabled: bool = True
    warmup_steps: int = 200
    passrate_lower: float = 0.2
    passrate_upper: float = 0.8
    ema_alpha: float = 0.3
    include_gsm8k_in_warmup: bool = True
    max_warmup_level: int = 3  # include levels <= this in warmup


class CurriculumScheduler:
    """
    Dynamic curriculum scheduler that selects training problems
    based on the model's current ability.

    Phases:
    1. Warmup (steps <= warmup_steps):
       Only easy problems (Level 1-3 + GSM8K).

    2. Adaptive (steps > warmup_steps):
       Select problems where model's pass@G is in [lower, upper].
       This maximizes learning signal — problems that are too easy
       or too hard provide minimal gradient information.

    3. Exploration:
       Mix in unseen problems to keep expanding coverage.
    """

    def __init__(
        self,
        all_problems: list[dict],
        config: Optional[CurriculumConfig] = None,
    ):
        self.all_problems = all_problems
        self.config = config or CurriculumConfig()
        self.current_step = 0
        self.problem_pass_rates: dict[str, float] = {}  # pid -> EMA pass rate
        self.rng = np.random.default_rng(42)

        # Pre-categorize problems by difficulty
        self.easy_problems = [
            p for p in all_problems
            if DIFFICULTY_MAP.get(p.get("level", ""), 5) <= self.config.max_warmup_level
        ]
        logger.info(
            f"CurriculumScheduler initialized: {len(all_problems)} total, "
            f"{len(self.easy_problems)} easy (level <= {self.config.max_warmup_level})"
        )

    def get_problem_id(self, problem: dict) -> str:
        """Get a unique identifier for a problem."""
        if "id" in problem:
            return str(problem["id"])
        # Hash the problem text as fallback
        return str(hash(problem.get("problem", problem.get("question", ""))))

    def get_batch(self, batch_size: int) -> list[dict]:
        """
        Select a batch of training problems based on current phase.

        Args:
            batch_size: Number of problems to select.

        Returns:
            List of problem dicts.
        """
        self.current_step += 1

        if not self.config.enabled:
            return self._sample(self.all_problems, batch_size)

        # Phase 1: Warmup with easy problems
        if self.current_step <= self.config.warmup_steps:
            candidates = self.easy_problems
            if len(candidates) == 0:
                candidates = self.all_problems
            selected = self._sample(candidates, batch_size)
            if self.current_step % 100 == 0:
                logger.info(
                    f"Step {self.current_step}: Warmup phase, "
                    f"using {len(candidates)} easy problems"
                )
            return selected

        # Phase 2: Adaptive difficulty selection
        in_range = []
        no_stats = []

        for p in self.all_problems:
            pid = self.get_problem_id(p)
            if pid in self.problem_pass_rates:
                pr = self.problem_pass_rates[pid]
                if self.config.passrate_lower <= pr <= self.config.passrate_upper:
                    in_range.append(p)
            else:
                no_stats.append(p)

        # Mix: 70% from in-range problems, 30% from unseen (exploration)
        n_in_range = min(int(batch_size * 0.7), len(in_range))
        n_explore = batch_size - n_in_range

        batch = []
        if n_in_range > 0 and in_range:
            batch.extend(self._sample(in_range, n_in_range))
        if n_explore > 0:
            explore_pool = no_stats if no_stats else self.all_problems
            batch.extend(self._sample(explore_pool, n_explore))

        if self.current_step % 100 == 0:
            logger.info(
                f"Step {self.current_step}: Adaptive phase, "
                f"{len(in_range)} problems in target range, "
                f"{len(no_stats)} unseen problems"
            )

        return batch[:batch_size]

    def update_pass_rates(self, results: dict[str, float]):
        """
        Update pass rate estimates using exponential moving average.

        Args:
            results: Dict mapping problem_id -> pass rate from current batch.
        """
        alpha = self.config.ema_alpha
        for pid, rate in results.items():
            if pid in self.problem_pass_rates:
                self.problem_pass_rates[pid] = (
                    alpha * rate + (1 - alpha) * self.problem_pass_rates[pid]
                )
            else:
                self.problem_pass_rates[pid] = rate

    def get_stats(self) -> dict:
        """Get current curriculum statistics."""
        if not self.problem_pass_rates:
            return {"tracked_problems": 0}

        rates = list(self.problem_pass_rates.values())
        in_range = sum(
            1 for r in rates
            if self.config.passrate_lower <= r <= self.config.passrate_upper
        )
        return {
            "current_step": self.current_step,
            "tracked_problems": len(rates),
            "in_target_range": in_range,
            "mean_pass_rate": float(np.mean(rates)),
            "median_pass_rate": float(np.median(rates)),
            "phase": "warmup" if self.current_step <= self.config.warmup_steps else "adaptive",
        }

    def _sample(self, candidates: list[dict], n: int) -> list[dict]:
        """Sample n items from candidates without replacement."""
        if len(candidates) <= n:
            return list(candidates)
        indices = self.rng.choice(len(candidates), n, replace=False)
        return [candidates[i] for i in indices]
