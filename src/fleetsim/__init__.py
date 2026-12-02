"""fleetsim — multi-robot warehouse fleet simulator.

Task allocation (greedy / Hungarian) + multi-agent path finding (prioritized
space-time A*, Conflict-Based Search) with battery management and an independent
collision checker.
"""

from .sim import SimConfig, SimResult, Simulator, run
from .warehouse import Warehouse, make_warehouse

__all__ = ["SimConfig", "SimResult", "Simulator", "Warehouse", "make_warehouse", "run"]
__version__ = "0.1.0"
