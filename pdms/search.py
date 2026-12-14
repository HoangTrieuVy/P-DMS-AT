"""Hyper-parameter search: plain grid and multiresolution Golden-grid (Algorithm 3)."""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SearchResult:
    best: tuple                 # (beta, lambda)
    best_score: float
    levels: list = field(default_factory=list)  # per level: (betas, lambdas, scores)


def grid_search(score, betas, lambdas):
    """Evaluate score(beta, lambda) on a full grid; higher is better."""
    scores = np.array([[score(b, l) for l in lambdas] for b in betas])
    i, j = np.unravel_index(np.argmax(scores), scores.shape)
    return SearchResult((betas[i], lambdas[j]), scores[i, j], [(betas, lambdas, scores)])


def golden_grid_search(score, beta_range, lamb_range, n_levels=4, n=5):
    """Multiresolution Golden-grid search (Algorithm 3 of the paper).

    At each level, evaluate an n x n equally spaced grid, keep the best pair, then
    re-centre the bounds on it with half the width. Grids are equally spaced in
    log10(beta) and log10(lambda); ``beta_range`` and ``lamb_range`` are (low, high)
    in natural units.
    """
    lo_b, hi_b = np.log10(beta_range)
    lo_l, hi_l = np.log10(lamb_range)
    result = SearchResult(None, -np.inf)
    for _ in range(n_levels):
        betas, lambdas = np.logspace(lo_b, hi_b, n), np.logspace(lo_l, hi_l, n)
        level = grid_search(score, betas, lambdas)
        result.levels.append(level.levels[0])
        if level.best_score > result.best_score:
            result.best, result.best_score = level.best, level.best_score
        cb, cl = np.log10(result.best)
        half_b, half_l = (hi_b - lo_b) / 4, (hi_l - lo_l) / 4
        lo_b, hi_b, lo_l, hi_l = cb - half_b, cb + half_b, cl - half_l, cl + half_l
    return result
