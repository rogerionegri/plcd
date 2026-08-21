"""Orquestracao do fluxo TimeSeriesChangeDetection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .icm import ICMResult, iterative_conditional_modes
from .io import read_time_series, write_classification
from .maximum_likelihood import MaximumLikelihoodResult, maximum_likelihood_classification
from .pseudo_labels import PseudoLabelResult, generate_pseudo_labels


@dataclass(frozen=True)
class ChangeDetectionConfig:
    """Parametros antes fixos no programa IDL principal."""

    xi: float = 0.75
    rho: int = 3
    max_changes_percent: float = 1.0
    max_iterations: int = 10
    covariance_regularization: float = 1e-6
    estimate_spatial_beta: bool = True
    initial_beta: float = 0.1
    nodata_label: int = 255


@dataclass(frozen=True)
class ChangeDetectionResult:
    image_out: Path
    image_out_ml: Path | None
    diagnostics_out: Path | None
    pseudo_labels: PseudoLabelResult
    maximum_likelihood: MaximumLikelihoodResult
    icm: ICMResult


def _diagnostics(
    config: ChangeDetectionConfig,
    pseudo: PseudoLabelResult,
    ml: MaximumLikelihoodResult,
    icm: ICMResult,
) -> dict[str, object]:
    labels = pseudo.labels
    return {
        "config": asdict(config),
        "input_shape": [int(v) for v in ml.log_likelihood.shape[:2]]
        + [int(ml.class_means.shape[1])],
        "pseudo_labels": {
            "count_threshold": int(pseudo.count_threshold),
            "candidate_change_pixels": int(np.count_nonzero(pseudo.candidate_change)),
            "consistent_change_pixels": int(np.count_nonzero(pseudo.consistent_change)),
            "non_change_training_pixels": int(np.count_nonzero(labels == 0)),
            "change_training_pixels": int(np.count_nonzero(labels == 1)),
            "band_thresholds": [
                None if not np.isfinite(value) else float(value)
                for value in pseudo.band_thresholds
            ],
        },
        "maximum_likelihood": {
            "non_change_pixels": int(np.count_nonzero(ml.classification == 0)),
            "change_pixels": int(np.count_nonzero(ml.classification == 1)),
        },
        "icm": {
            "iterations": int(icm.iterations),
            "beta_history": [float(v) for v in icm.beta_history],
            "change_percent_history": [float(v) for v in icm.change_percent_history],
            "non_change_pixels": int(np.count_nonzero(icm.classification == 0)),
            "change_pixels": int(np.count_nonzero(icm.classification == 1)),
        },
    }


def run_change_detection(
    image_in: str | Path,
    image_out: str | Path,
    *,
    image_out_ml: str | Path | None = None,
    diagnostics_out: str | Path | None = None,
    config: ChangeDetectionConfig | None = None,
) -> ChangeDetectionResult:
    """Executa a deteccao de mudancas.

    Parameters
    ----------
    image_in:
        GeoTIFF multibanda. Cada banda representa um instante da serie.
    image_out:
        GeoTIFF final, depois da contextualizacao ICM.
    image_out_ml:
        Saida opcional da classificacao ML antes do ICM.
    diagnostics_out:
        JSON opcional com limiares, numero de amostras e convergencia.
    config:
        Parametros do algoritmo.
    """
    config = config or ChangeDetectionConfig()
    raster = read_time_series(image_in)

    pseudo = generate_pseudo_labels(
        raster.image,
        xi=config.xi,
        rho=config.rho,
        valid_mask=raster.valid_mask,
    )
    if np.count_nonzero(pseudo.labels == 1) < 2:
        raise ValueError(
            "A pseudorrotulagem produziu menos de duas amostras de mudanca. "
            "Tente reduzir xi ou rho."
        )

    ml = maximum_likelihood_classification(
        raster.image,
        pseudo.labels,
        covariance_regularization=config.covariance_regularization,
        nodata_label=config.nodata_label,
    )
    icm = iterative_conditional_modes(
        ml.classification,
        ml.density,
        max_changes_percent=config.max_changes_percent,
        max_iterations=config.max_iterations,
        nodata_label=config.nodata_label,
        estimate_spatial_beta=config.estimate_spatial_beta,
        beta=config.initial_beta,
    )

    final_path = write_classification(
        image_out,
        icm.classification,
        raster.profile,
        nodata_label=config.nodata_label,
    )
    ml_path = None
    if image_out_ml is not None:
        ml_path = write_classification(
            image_out_ml,
            ml.classification,
            raster.profile,
            nodata_label=config.nodata_label,
        )

    diagnostics_path = None
    if diagnostics_out is not None:
        diagnostics_path = Path(diagnostics_out)
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        diagnostics_path.write_text(
            json.dumps(_diagnostics(config, pseudo, ml, icm), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return ChangeDetectionResult(
        image_out=final_path,
        image_out_ml=ml_path,
        diagnostics_out=diagnostics_path,
        pseudo_labels=pseudo,
        maximum_likelihood=ml,
        icm=icm,
    )

