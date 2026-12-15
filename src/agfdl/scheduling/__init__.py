from .base import Scheduler, SelectionContext
from .fuzzy import FuzzyScheduler, GreenFuzzySystem, MamdaniFIS
from .greedy import GreedyCarbonScheduler
from .random_sched import RandomScheduler


def build_scheduler(cfg: dict) -> Scheduler:
    name = cfg["name"]
    if name == "random":
        return RandomScheduler()
    if name == "greedy":
        return GreedyCarbonScheduler(max_staleness=cfg.get("max_staleness", 10), cooldown=cfg.get("cooldown", 0))
    if name == "fuzzy":
        return FuzzyScheduler(staleness_scale=cfg.get("staleness_scale", 1.0), mf_params=cfg.get("mf_params"))
    raise ValueError(f"unknown scheduler {name}")


__all__ = ["Scheduler", "SelectionContext", "RandomScheduler", "GreedyCarbonScheduler",
           "FuzzyScheduler", "GreenFuzzySystem", "MamdaniFIS", "build_scheduler"]
