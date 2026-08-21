"""Geracao de pseudorrotulos a partir de extremos persistentes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .statistics import best_bounding_box, temporal_median


@dataclass(frozen=True)
class PseudoLabelResult:
    labels: np.ndarray
    consistent_change: np.ndarray
    candidate_change: np.ndarray
    extreme_counts: np.ndarray
    temporal_median: np.ndarray
    band_thresholds: np.ndarray
    count_threshold: int


def _spatially_consistent(mask: np.ndarray, rho: int) -> np.ndarray:
    """Reproduz a marcacao de blocos ``rho x rho`` inteiramente positivos."""
    if rho < 1 or rho % 2 == 0:
        raise ValueError("rho deve ser um numero inteiro impar e positivo")
    mask = np.asarray(mask, dtype=bool)
    if rho == 1:
        return mask.copy()
    if rho > min(mask.shape):
        return np.zeros_like(mask, dtype=bool)

    full_windows = sliding_window_view(mask, (rho, rho)).all(axis=(-2, -1))
    result = np.zeros_like(mask, dtype=bool)
    rows, cols = np.nonzero(full_windows)
    for row, col in zip(rows, cols, strict=True):
        result[row : row + rho, col : col + rho] = True
    return result


def generate_pseudo_labels(
    image: np.ndarray,
    *,
    xi: float = 0.75,
    rho: int = 3,
    valid_mask: np.ndarray | None = None,
) -> PseudoLabelResult:
    """Cria classes 0 (nao mudanca) e 1 (mudanca) sem dados de referencia."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 3:
        raise ValueError("image deve possuir forma (tempo, linhas, colunas)")
    if not 0.0 <= xi < 1.0:
        raise ValueError("xi deve pertencer ao intervalo [0, 1)")

    finite = np.all(np.isfinite(image), axis=0)
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape != image.shape[1:]:
            raise ValueError("valid_mask deve ter a mesma forma espacial da imagem")
        finite &= valid_mask
    if not np.any(finite):
        raise ValueError("A imagem nao possui pixels validos em todos os tempos")

    median_image = temporal_median(image)
    deviations = np.abs(image - median_image[None, :, :])
    extreme_counts = np.zeros(image.shape[1:], dtype=np.int32)
    thresholds = np.full(image.shape[0], np.nan, dtype=np.float64)

    for band in range(image.shape[0]):
        values = deviations[band][finite]
        above_mean = values[values > values.mean()]
        if above_mean.size < 2:
            continue
        threshold = float(best_bounding_box(above_mean).limits[1])
        thresholds[band] = threshold
        extreme_counts += ((deviations[band] > threshold) & finite).astype(np.int32)

    sorted_counts = np.sort(extreme_counts[finite])
    threshold_index = min(sorted_counts.size - 1, int(np.ceil(sorted_counts.size * xi)))
    # Um limiar zero faria ``mask >= 0`` selecionar toda a imagem, uma
    # fragilidade do programa original em cenas com poucos extremos.
    count_threshold = max(1, int(sorted_counts[threshold_index]))
    candidate_change = (extreme_counts >= count_threshold) & finite
    consistent_change = _spatially_consistent(candidate_change, rho) & finite

    labels = np.zeros(image.shape[1:], dtype=np.uint8)
    labels[consistent_change] = 1
    labels[~finite] = 255
    return PseudoLabelResult(
        labels=labels,
        consistent_change=consistent_change,
        candidate_change=candidate_change,
        extreme_counts=extreme_counts,
        temporal_median=median_image,
        band_thresholds=thresholds,
        count_threshold=count_threshold,
    )
