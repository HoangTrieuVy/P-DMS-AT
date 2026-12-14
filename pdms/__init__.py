"""Reference NumPy implementation of discrete Mumford-Shah (D-MS) denoising.

A self-contained re-implementation of the model in Le, Foare & Pustelnik (IEEE SPL
2022), written from the paper. It is not the authors' original ``tools_dms`` library. See ``pdms/solver.py``.
"""
from .search import SearchResult, golden_grid_search, grid_search
from .solver import (DMSResult, curl, curl_adjoint, dms, energy, grad, grad_adjoint, jaccard,
                     psnr, true_edges)

__all__ = ["DMSResult", "SearchResult", "curl", "curl_adjoint", "dms", "energy", "golden_grid_search",
           "grad", "grad_adjoint", "grid_search", "jaccard", "psnr", "true_edges"]
