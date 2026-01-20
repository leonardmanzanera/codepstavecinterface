"""
PIV Analyzer V3 - Core Package
==============================
Core components for incremental statistics and streaming data processing.
"""

from .accumulators import WelfordAccumulator, GridAccumulator
from .streaming import PIVStreamProcessor
