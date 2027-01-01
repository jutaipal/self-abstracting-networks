"""Opt-in H-ASA symbolic worker for noiseless integer tensor grids."""
from __future__ import annotations

from itertools import product
from math import prod

import numpy as np

from .polynomial_graph import compile_polynomial, decode_written, interpolate_grid
from .polynomial_codec import _nat
from .types import PillarProposal


class PolynomialGraphWorker:
    """Write a graph from training observations and submit it to normal Tier 0.

    The caller declares the grid shape before seeing responses. One immutable
    predictor is produced per dispatch. The worker never receives confirm labels.
    """

    role = "2A_symbolic_asa"

    def __init__(self, shape, *, graph_weight=1.0, math_weight=1.0,
                 temperature=0.0, sample_seed=None, max_bits=None,
                 language="learn", max_orders=24, search_splits=True,
                 definition_weight=1., max_definitions=2, beam_width=8):
        self.shape = tuple(_nat(k) for k in shape)
        if (not 1 <= len(self.shape) <= 16 or not all(1 <= k <= 32 for k in self.shape)
                or prod(self.shape) > 4096):
            raise ValueError("invalid grid shape")
        self.options = dict(graph_weight=graph_weight, math_weight=math_weight,
                            temperature=temperature, sample_seed=sample_seed,
                            max_bits=max_bits, language=language,
                            max_orders=max_orders, search_splits=search_splits)
        if language == "hierarchy" or (definition_weight, max_definitions, beam_width) != (1, 2, 8):
            self.options.update(definition_weight=definition_weight,
                                max_definitions=max_definitions, beam_width=beam_width)
        self.last_compilation = None

    def write_graph(self, X_train, y_train):
        """Interpolate an exactly represented, complete grid, in any row order."""
        self.last_compilation = None
        X, y = np.asarray(X_train), np.asarray(y_train)
        size, d = prod(self.shape), len(self.shape)
        if X.shape != (size, d) or y.shape != (size,):
            raise ValueError("incomplete grid or mismatched labels")
        for a in (X, y):
            if (a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                    or np.any(a >= 2**53) or np.any(a <= -2**53)
                    or np.any(a != np.floor(a))):
                raise ValueError("worker requires exactly representable small integer observations")
        rows = {tuple(map(int, x)): int(v) for x, v in zip(X, y)}
        grid = list(product(*map(range, self.shape)))
        if rows.keys() != set(grid):
            raise ValueError("missing, duplicated or out-of-domain training point")
        poly = interpolate_grid(self.shape, (rows[x] for x in grid))
        result = compile_polynomial(poly, d, **self.options)
        self.last_compilation = result
        return result

    def run(self, X_train, y_train, X_screen, y_screen, X_confirm, *, cycle_idx):
        result = self.write_graph(X_train, y_train)
        # Decode separately so changing the inspection copy cannot change the submission.
        frozen = decode_written(result.code, result.language)

        def predict(X):
            x = np.atleast_2d(np.asarray(X, dtype=float))
            if x.ndim != 2 or x.shape[1] != frozen.n_inputs or not np.isfinite(x).all():
                raise ValueError("invalid predictor input")
            with np.errstate(over="raise", invalid="raise"):
                return frozen.eval_batch(x)

        m = result.chosen
        return PillarProposal(
            name=f"polynomial_c{cycle_idx}", role=self.role,
            pred_screen=predict(X_screen), pred_confirm=predict(X_confirm),
            predictor_fn=predict, n_params=0, struct_bits=len(result.code),
            n_candidates_searched=result.candidates,
            provenance=dict(source="polynomial_grid", grid=list(self.shape),
                            code=result.code, method=m.method, graph_bits=m.graph_bits,
                            math_bits=m.math_bits, definition_bits=m.definition_bits,
                            calls=m.calls, search_score=m.score, **self.options),
        )
