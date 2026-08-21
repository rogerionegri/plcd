"""Classificador gaussiano de maxima verossimilhanca convertido de ``ML.pro``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


@dataclass(frozen=True)
class MaximumLikelihoodResult:
    classification: np.ndarray
    density: np.ndarray
    log_likelihood: np.ndarray
    class_means: np.ndarray
    class_covariances: np.ndarray


def _fit_gaussian(samples: np.ndarray, regularization: float) -> tuple[np.ndarray, np.ndarray]:
    mean = samples.mean(axis=0)
    centered = samples - mean
    covariance = centered.T @ centered / float(samples.shape[0])
    scale = float(np.trace(covariance) / max(1, covariance.shape[0]))
    ridge = regularization * max(scale, 1.0)
    covariance = covariance + np.eye(covariance.shape[0]) * ridge
    return mean, covariance


def _logpdf(data: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Densidade normal multivariada em log com fatoracao de Cholesky."""
    try:
        chol = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        floor = max(np.finfo(np.float64).eps, eigenvalues.max() * 1e-10)
        covariance = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
        chol = np.linalg.cholesky(covariance)

    delta = (data - mean).T
    whitened = solve_triangular(chol, delta, lower=True, check_finite=False)
    mahalanobis = np.sum(whitened * whitened, axis=0)
    log_determinant = 2.0 * np.log(np.diag(chol)).sum()
    dimensions = mean.size
    return -0.5 * (dimensions * np.log(2.0 * np.pi) + log_determinant + mahalanobis)


def maximum_likelihood_classification(
    image: np.ndarray,
    training_labels: np.ndarray,
    *,
    covariance_regularization: float = 1e-6,
    nodata_label: int = 255,
) -> MaximumLikelihoodResult:
    """Treina e aplica o classificador ML a todos os pixels do cubo.

    ``density`` contem verossimilhancas relativas por pixel. A normalizacao
    pelo maior logaritmo local nao altera a classe escolhida nem a atualizacao
    do ICM e evita subfluxo numerico em series temporais longas.
    """
    image = np.asarray(image, dtype=np.float64)
    labels = np.asarray(training_labels)
    if image.ndim != 3 or labels.shape != image.shape[1:]:
        raise ValueError("Formas esperadas: image=(tempo, linhas, colunas) e labels=(linhas, colunas)")
    if covariance_regularization <= 0:
        raise ValueError("covariance_regularization deve ser positiva")

    class_ids = np.unique(labels[labels != nodata_label]).astype(np.int64)
    if class_ids.size < 2:
        raise ValueError("O treinamento precisa conter ao menos duas classes")

    data = np.moveaxis(image, 0, -1).reshape(-1, image.shape[0])
    flat_labels = labels.ravel()
    valid_data = np.all(np.isfinite(data), axis=1) & (flat_labels != nodata_label)

    means: list[np.ndarray] = []
    covariances: list[np.ndarray] = []
    for class_id in class_ids:
        samples = data[valid_data & (flat_labels == class_id)]
        if samples.shape[0] < 2:
            raise ValueError(f"A classe {class_id} possui menos de duas amostras")
        mean, covariance = _fit_gaussian(samples, covariance_regularization)
        means.append(mean)
        covariances.append(covariance)

    means_array = np.stack(means)
    covariances_array = np.stack(covariances)
    log_likelihood = np.full((data.shape[0], class_ids.size), -np.inf, dtype=np.float64)
    finite_pixels = np.all(np.isfinite(data), axis=1)
    for index, (mean, covariance) in enumerate(zip(means_array, covariances_array, strict=True)):
        log_likelihood[finite_pixels, index] = _logpdf(data[finite_pixels], mean, covariance)

    winners = np.argmax(log_likelihood, axis=1)
    classification = class_ids[winners].astype(np.uint8)
    classification[~finite_pixels] = nodata_label

    row_max = np.max(log_likelihood, axis=1, keepdims=True)
    density = np.zeros_like(log_likelihood)
    density[finite_pixels] = np.exp(log_likelihood[finite_pixels] - row_max[finite_pixels])

    rows, cols = labels.shape
    return MaximumLikelihoodResult(
        classification=classification.reshape(rows, cols),
        density=density.reshape(rows, cols, class_ids.size),
        log_likelihood=log_likelihood.reshape(rows, cols, class_ids.size),
        class_means=means_array,
        class_covariances=covariances_array,
    )

