"""Adaptive GA planner with Progressive Lower Bound Evaluation.

Receding-horizon SAA planning baseline; design in DESIGN.md, entry point
:class:`GAPlannerAgent` (agent_type ``'ga'``).
"""
from agents.ga.config import GAConfig
from agents.ga.agent import GAPlannerAgent

__all__ = ['GAConfig', 'GAPlannerAgent']
