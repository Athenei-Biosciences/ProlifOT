"""prolifot: forecasting proliferating cell populations with optimal transport.

Built on atheneiot. Wasserstein-Fisher-Rao geometry, Schrodinger bridges, and
the ProlifOT prediction engine for bioreactor runs: where the cell population
is heading in state space, how fast it grows, and when growth will stall.
"""
from .bridge import SchrodingerBridge
from .model import Forecast, ProlifOT
from .wfr import wfr_cost, wfr_distance, wfr_plan

__version__ = "0.1.0"

__all__ = ["Forecast", "ProlifOT", "SchrodingerBridge", "wfr_cost", "wfr_distance", "wfr_plan"]
