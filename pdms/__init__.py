"""Reference NumPy implementation of discrete Mumford-Shah (D-MS) denoising.

This is a self-contained re-implementation written from the model in the README,
not the authors' original ``tools_dms`` library. See ``pdms/solver.py``.
"""
from .solver import DMSResult, dms, energy, grad, grad_adjoint, jaccard, psnr, true_edges

__all__ = ["DMSResult", "dms", "energy", "grad", "grad_adjoint", "jaccard", "psnr", "true_edges"]
