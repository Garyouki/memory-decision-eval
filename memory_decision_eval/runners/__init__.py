"""Runners that drive real agent frameworks and memory layers through the benchmark.

Each runner takes the unlabeled case export, runs one case at a time with
fresh memory, and emits prediction rows the offline scorer accepts.
"""
from .base import RUNNERS, MissingDependency, Runner, load_runner
from .protocol import PROTOCOL_VERSION

__all__ = ["RUNNERS", "MissingDependency", "Runner", "load_runner", "PROTOCOL_VERSION"]
