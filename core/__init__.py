"""Core numerical linear algebra solvers for Ordinary Least Squares."""

from __future__ import annotations

__all__ = ["LeastSquaresRegression", "Lest_Square_Regression"]


def __getattr__(name: str):
    if name in __all__:
        from core import regression_model

        return getattr(regression_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
