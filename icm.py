"""Contextualizacao espacial ICM para o modelo de Potts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class ICMResult:
    classification: np.ndarray
    beta_history: tuple[float, ...]
    change_percent_history: tuple[float, ...]
    iterations: int


def _neighbor_counts(labels: np.ndarray, n_classes: int, nodata_label: int) -> np.ndarray:
    """Conta, para cada pixel, vizinhos de cada classe em uma janela 3 x 3."""
    rows, cols = labels.shape
    counts = np.zeros((rows, cols, n_classes), dtype=np.int16)
    padded = np.pad(labels, 1, mode="constant", constant_values=nodata_label)
    for dr in range(3):
        for dc in range(3):
            if dr == 1 and dc == 1:
                continue
            neighbor = padded[dr : dr + rows, dc : dc + cols]
            for class_id in range(n_classes):
                counts[:, :, class_id] += neighbor == class_id
    return counts


def estimate_beta(
    labels: np.ndarray,
    n_classes: int,
    *,
    nodata_label: int = 255,
    previous_beta: float = 0.1,
) -> float:
    """Estima beta por pseudoverossimilhanca do modelo de Potts.

    Esta e a forma numericamente explicita da estimacao feita por
    ``Icm_Win_Config``, ``Icm_dbet`` e ``Broyden`` no IDL.
    """
    neighbor_counts = _neighbor_counts(labels, n_classes, nodata_label)
    interior = np.zeros(labels.shape, dtype=bool)
    if labels.shape[0] > 2 and labels.shape[1] > 2:
        interior[1:-1, 1:-1] = True
    valid = interior & (labels != nodata_label)
    if not np.any(valid):
        return previous_beta

    counts = neighbor_counts[valid].astype(np.float64)
    observed = counts[np.arange(counts.shape[0]), labels[valid].astype(np.int64)]

    def score(beta: float) -> float:
        logits = beta * counts
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        expected = np.sum(weights * counts, axis=1) / np.sum(weights, axis=1)
        return float(np.sum(observed - expected))

    lower, upper = 0.0, 10.0
    score_lower, score_upper = score(lower), score(upper)
    if np.isclose(score_lower, 0.0):
        return max(previous_beta, lower)
    if score_lower * score_upper < 0:
        estimate = float(brentq(score, lower, upper, maxiter=100))
    else:
        estimate = lower if abs(score_lower) < abs(score_upper) else upper
    return max(float(previous_beta), estimate)


def iterative_conditional_modes(
    classification: np.ndarray,
    density: np.ndarray,
    *,
    max_changes_percent: float = 1.0,
    max_iterations: int = 10,
    nodata_label: int = 255,
    estimate_spatial_beta: bool = True,
    beta: float = 0.1,
    force_homogeneous_neighbors: bool = True,
) -> ICMResult:
    """Aplica ICM usando vizinhanca de oito pixels e atualizacao checkerboard."""
    labels = np.asarray(classification).copy()
    density = np.asarray(density, dtype=np.float64)
    if labels.ndim != 2 or density.shape[:2] != labels.shape:
        raise ValueError("classification e density possuem formas incompativeis")
    n_classes = density.shape[2]
    if n_classes < 2:
        raise ValueError("density precisa conter ao menos duas classes")
    if max_changes_percent < 0 or max_iterations < 1:
        raise ValueError("Parametros de parada invalidos")

    log_density = np.log(np.maximum(density, np.finfo(np.float64).tiny))
    valid = labels != nodata_label
    beta_history: list[float] = []
    changes_history: list[float] = []

    for _iteration in range(max_iterations):
        if estimate_spatial_beta:
            beta = estimate_beta(labels, n_classes, nodata_label=nodata_label, previous_beta=beta)
        beta_history.append(float(beta))
        changes = 0

        # Corresponde aos quatro lacos iini/jini do IDL.
        for row_parity in (0, 1):
            for col_parity in (0, 1):
                counts = _neighbor_counts(labels, n_classes, nodata_label)
                rows = np.arange(labels.shape[0])[:, None]
                cols = np.arange(labels.shape[1])[None, :]
                selected = (
                    valid
                    & (rows % 2 == row_parity)
                    & (cols % 2 == col_parity)
                )
                # O IDL descarta a borda de um pixel.
                selected[0, :] = selected[-1, :] = False
                selected[:, 0] = selected[:, -1] = False
                if not np.any(selected):
                    continue

                old = labels[selected].copy()
                local_counts = counts[selected]
                scores = log_density[selected] + beta * local_counts
                new = np.argmax(scores, axis=1).astype(labels.dtype)

                if force_homogeneous_neighbors:
                    homogeneous = local_counts.max(axis=1) == 8
                    homogeneous_class = np.argmax(local_counts, axis=1).astype(labels.dtype)
                    new[homogeneous] = homogeneous_class[homogeneous]

                labels[selected] = new
                changes += int(np.count_nonzero(new != old))

        change_percent = 100.0 * changes / max(1, labels.size)
        changes_history.append(change_percent)
        if change_percent <= max_changes_percent:
            break

    return ICMResult(
        classification=labels,
        beta_history=tuple(beta_history),
        change_percent_history=tuple(changes_history),
        iterations=len(changes_history),
    )

