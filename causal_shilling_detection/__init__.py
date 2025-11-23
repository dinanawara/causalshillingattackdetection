"""
Causal Multi-Agent Intent-Aware Shilling Attack Detection Package.

This package provides a comprehensive framework for detecting shilling attacks
in recommendation systems using multi-agent detection, intent recognition,
and causal inference.
"""

__version__ = "0.1.0"
__author__ = "Research Team"

from . import config
from . import detection
from . import intent
from . import causality
from . import evaluation
from . import experiments

__all__ = [
    "config",
    "detection",
    "intent",
    "causality",
    "evaluation",
    "experiments",
]

