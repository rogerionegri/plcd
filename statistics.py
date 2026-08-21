"""Funcoes estatisticas convertidas de ``calc_ts_median.pro``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundingBoxResult:
    """Particao de duas caixas usada para separar os valores extremos."""

    limits: np.ndarray
    configuration: np.ndarray
    cost: float
    bin_size: float


def temporal_median(image: np.ndarray) -> np.ndarray:
    """Calcula a mediana no eixo temporal/bandas.

    Parameters
    ----------
    image:
        Cubo com forma ``(tempo, linhas, colunas)``.
    """
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError("image deve possuir forma (tempo, linhas, colunas)")
    return np.nanmedian(image, axis=0)


def interquartile_range(data: np.ndarray) -> float:
    """Retorna Q75 - Q25 ignorando valores nao finitos."""
    values = np.asarray(data, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Nao ha valores finitos para calcular o IQR")
    q25, q75 = np.percentile(values, [25.0, 75.0])
    return float(q75 - q25)


def best_bounding_box(data: np.ndarray) -> BoundingBoxResult:
    """Encontra a melhor divisao do histograma em duas caixas.

    A rotina reproduz o objetivo de ``best_bouding_box`` do IDL. O codigo
    original testa 10.000 particoes aleatorias. Aqui todas as particoes
    internas sao avaliadas, tornando o resultado deterministico.
    """
    values = np.asarray(data, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size < 2:
        raise ValueError("Sao necessarios ao menos dois valores finitos")

    data_min = float(values.min())
    data_max = float(values.max())
    if np.isclose(data_min, data_max):
        limits = np.array([data_min, data_min, data_max], dtype=np.float64)
        return BoundingBoxResult(limits, np.array([0, 0, 0]), 0.0, 0.0)

    # Mantem o fator 0.5 empregado no IDL, embora a regra de
    # Freedman-Diaconis convencional utilize o fator 2.
    bin_size = 0.5 * interquartile_range(values) * values.size ** (-1.0 / 3.0)
    if not np.isfinite(bin_size) or bin_size <= 0:
        bin_size = (data_max - data_min) / max(2, int(np.sqrt(values.size)))

    # Evita alocacoes excessivas quando o IQR e muito pequeno em relacao a
    # poucos valores atipicos.
    n_bins = min(65_536, max(2, int(np.ceil((data_max - data_min) / bin_size))))
    counts, edges = np.histogram(values, bins=n_bins, range=(data_min, data_max))
    locations = edges[:-1]

    cumulative = np.cumsum(counts, dtype=np.float64)
    total = cumulative[-1]
    low_candidates = np.flatnonzero(cumulative / total < 0.01)
    high_candidates = np.flatnonzero(cumulative / total > 0.99)
    start = int(low_candidates[-1]) if low_candidates.size else 0
    stop = int(high_candidates[0]) if high_candidates.size else counts.size - 1
    if stop - start < 2:
        start, stop = 0, counts.size - 1

    y = counts[start : stop + 1].astype(np.float64)
    x = locations[start : stop + 1].astype(np.float64)
    if x.size < 3:
        split = max(0, x.size // 2)
        limits = np.array([x[0], x[split], x[-1]], dtype=np.float64)
        return BoundingBoxResult(limits, np.array([0, split, x.size - 1]), 0.0, bin_size)

    dx = float(np.median(np.diff(x)))
    best_cost = np.inf
    best_split = 1
    for split in range(1, x.size - 1):
        lower_box = y[: split + 1].max() * (x[split] - x[0])
        lower_area = np.sum(y[: split + 1]) * dx
        upper_box = y[split:].max() * (x[-1] - x[split])
        upper_area = np.sum(y[split:]) * dx
        cost = (lower_box - lower_area) + (upper_box - upper_area)
        if cost < best_cost:
            best_cost = float(cost)
            best_split = split

    configuration = np.array([0, best_split, x.size - 1], dtype=np.int64)
    return BoundingBoxResult(x[configuration], configuration, best_cost, bin_size)
