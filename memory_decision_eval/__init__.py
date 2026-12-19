"""Offline scoring for memory decisions and observed tool calls."""

from .benchmark import CASES, Decision, Evaluation, Prediction, ToolCall, evaluate

__version__ = "0.2.0"
__all__ = ["CASES", "Decision", "Evaluation", "Prediction", "ToolCall", "evaluate"]

from .suites import SUITES, inputs
from .report import diagnostics

__all__ += ["SUITES", "inputs", "diagnostics"]
