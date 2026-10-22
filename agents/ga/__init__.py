"""Adaptive GA planner with Progressive Lower Bound Evaluation.

Receding-horizon planning baseline (SAA or analytic-belief fitness) and
clairvoyant solver; design in DESIGN.md / ANALYTICAL_DESIGN.md / CLAIRVOYANT_DESIGN.md,
entry point
:class:`GAPlannerAgent` (agent_type ``'ga'``).
"""
from agents.ga.config import GAConfig
from agents.ga.agent import GAPlannerAgent

__all__ = ['GAConfig', 'GAPlannerAgent']
