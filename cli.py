"""Interface de linha de comando."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import ChangeDetectionConfig, run_change_detection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tscd",
        description="Deteccao nao supervisionada de mudancas em serie temporal GeoTIFF.",
    )
    parser.add_argument("--image-in", required=True, type=Path, help="GeoTIFF multibanda de entrada")
    parser.add_argument("--image-out", required=True, type=Path, help="resultado final ML + ICM")
    parser.add_argument("--image-out-ml", type=Path, help="resultado intermediario somente ML")
    parser.add_argument("--diagnostics-out", type=Path, help="arquivo JSON opcional de diagnostico")
    parser.add_argument("--xi", type=float, default=0.75, help="quantil das contagens extremas")
    parser.add_argument("--rho", type=int, default=3, help="lado impar do bloco de consistencia")
    parser.add_argument("--max-changes-percent", type=float, default=1.0)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--covariance-regularization", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.1, help="beta inicial ou fixo do ICM")
    parser.add_argument(
        "--fixed-beta",
        action="store_true",
        help="nao reestimar beta durante as iteracoes do ICM",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = ChangeDetectionConfig(
        xi=args.xi,
        rho=args.rho,
        max_changes_percent=args.max_changes_percent,
        max_iterations=args.max_iterations,
        covariance_regularization=args.covariance_regularization,
        estimate_spatial_beta=not args.fixed_beta,
        initial_beta=args.beta,
    )
    result = run_change_detection(
        image_in=args.image_in,
        image_out=args.image_out,
        image_out_ml=args.image_out_ml,
        diagnostics_out=args.diagnostics_out,
        config=config,
    )
    print(f"Resultado final: {result.image_out}")
    if result.image_out_ml:
        print(f"Resultado ML: {result.image_out_ml}")
    if result.diagnostics_out:
        print(f"Diagnostico: {result.diagnostics_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

