"""Leitura e escrita de rasters mantendo os metadados espaciais."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RasterData:
    image: np.ndarray
    valid_mask: np.ndarray
    profile: dict[str, Any]


def _rasterio():
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError(
            "rasterio nao esta instalado. Execute 'pip install -e .' no diretorio do projeto."
        ) from exc
    return rasterio


def read_time_series(image_in: str | Path) -> RasterData:
    """Le um GeoTIFF multibanda como ``(tempo, linhas, colunas)``."""
    rasterio = _rasterio()
    image_in = Path(image_in)
    if not image_in.is_file():
        raise FileNotFoundError(f"Imagem de entrada nao encontrada: {image_in}")

    with rasterio.open(image_in) as source:
        masked = source.read(masked=True).astype(np.float64)
        mask_array = np.ma.getmaskarray(masked)
        valid_mask = ~np.any(mask_array, axis=0)
        image = masked.filled(np.nan)
        profile = source.profile.copy()
    if image.ndim != 3 or image.shape[0] < 2:
        raise ValueError("A entrada deve ser um GeoTIFF com ao menos duas bandas temporais")
    return RasterData(image=image, valid_mask=valid_mask, profile=profile)


def write_classification(
    image_out: str | Path,
    classification: np.ndarray,
    reference_profile: dict[str, Any],
    *,
    nodata_label: int = 255,
) -> Path:
    """Grava uma classificacao de uma banda com o georreferenciamento de entrada."""
    rasterio = _rasterio()
    image_out = Path(image_out)
    image_out.parent.mkdir(parents=True, exist_ok=True)
    classification = np.asarray(classification, dtype=np.uint8)

    profile = reference_profile.copy()
    profile.update(
        count=1,
        height=classification.shape[0],
        width=classification.shape[1],
        dtype="uint8",
        nodata=nodata_label,
        compress="deflate",
    )
    with rasterio.open(image_out, "w", **profile) as destination:
        destination.write(classification, 1)
        destination.update_tags(
            CLASS_0="non-change",
            CLASS_1="change",
            ALGORITHM="Time Series Change Detection (ML + ICM)",
        )
    return image_out

