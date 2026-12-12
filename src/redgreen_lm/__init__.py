"""A project to build LoRA adapters that diagnose failed CI jobs and kill surviving mutants."""

from importlib.metadata import version

__all__ = ["__version__"]

__version__: str = version("redgreen-lm")
