#!/usr/bin/env python3
"""Band Gap Prediction CLI & Python API.

Predict electronic band gaps of inorganic materials from chemical composition
using pre-trained ML models (XGBoost / Random Forest) with Magpie descriptors.

Usage:
    # CLI — single or batch prediction
    python predict.py SrTiO3
    python predict.py GaN ZnO CdTe Si3N4
    python predict.py --format json GaN ZnO
    python predict.py --model rf GaN  # Use Random Forest instead of XGBoost

    # Python API
    from predict import BandGapPredictor
    predictor = BandGapPredictor()
    gap = predictor.predict("SrTiO3")
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from pymatgen.core import Composition

# Suppress sklearn feature-name warnings for array-based inference
warnings.filterwarnings("ignore", message="X does not have valid feature names")


# ─── Configuration ────────────────────────────────────────────────────────────

MODEL_DIR = Path(__file__).parent / "models"
DEFAULT_MODEL = "xgb_model.joblib"
AVAILABLE_MODELS = {
    "xgb": "xgb_model.joblib",
    "rf": "rf_model.joblib",
}


# ─── Predictor Class ─────────────────────────────────────────────────────────


class BandGapPredictor:
    """Predict band gaps from chemical formulas using pre-trained models.

    Attributes:
        model_name: Name of the loaded model ('xgb' or 'rf').
        n_features: Number of Magpie features expected by the model.
    """

    def __init__(self, model: str = "xgb", model_dir: Optional[Path] = None) -> None:
        """Initialize the predictor by loading model artifacts.

        Args:
            model: Model key ('xgb' for XGBoost, 'rf' for Random Forest).
            model_dir: Path to directory containing model files.
                       Defaults to the `models/` directory in the project root.

        Raises:
            FileNotFoundError: If model artifacts are not found.
            ValueError: If the model key is not recognized.
        """
        if model not in AVAILABLE_MODELS:
            raise ValueError(
                f"Unknown model '{model}'. Available: {list(AVAILABLE_MODELS.keys())}"
            )

        self.model_name = model
        model_path = (model_dir or MODEL_DIR) / AVAILABLE_MODELS[model]
        scaler_path = (model_dir or MODEL_DIR) / "scaler.joblib"
        featurizer_path = (model_dir or MODEL_DIR) / "featurizer.joblib"

        # Validate all required files exist before loading
        for path, name in [
            (model_path, "model"),
            (scaler_path, "scaler"),
            (featurizer_path, "featurizer"),
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"{name.capitalize()} not found at '{path}'.\n"
                    f"Run the notebook first to train and save models:\n"
                    f"  jupyter nbconvert --execute bandgap_prediction.ipynb"
                )

        self._model = joblib.load(model_path)
        self._scaler = joblib.load(scaler_path)
        self._featurizer = joblib.load(featurizer_path)
        self.n_features = len(self._featurizer.feature_labels())

    def predict(self, formula: str) -> Optional[float]:
        """Predict band gap for a single chemical formula.

        Args:
            formula: Chemical formula string (e.g., 'SrTiO3', 'GaN', 'ZnO').

        Returns:
            Predicted band gap in eV, or None if the formula is invalid.
        """
        try:
            comp = Composition(formula)
        except Exception:
            print(f"Error: '{formula}' is not a valid chemical formula.")
            return None

        try:
            # Generate Magpie descriptors
            features = self._featurizer.featurize(comp)
            feature_array = np.array(features).reshape(1, -1)

            # Scale features
            feature_scaled = self._scaler.transform(feature_array)

            # Predict
            prediction = self._model.predict(feature_scaled)[0]

            # Band gap must be non-negative
            return max(0.0, float(prediction))

        except Exception as e:
            print(f"Error featurizing '{formula}': {e}")
            return None

    def predict_batch(self, formulas: list[str]) -> dict[str, Optional[float]]:
        """Predict band gaps for multiple formulas.

        Args:
            formulas: List of chemical formula strings.

        Returns:
            Dictionary mapping formula -> predicted band gap (eV).
            Returns None for formulas that failed.
        """
        results = {}
        for formula in formulas:
            results[formula] = self.predict(formula)
        return results


# ─── CLI ──────────────────────────────────────────────────────────────────────


def _format_table(results: dict[str, Optional[float]]) -> str:
    """Format prediction results as an aligned text table."""
    lines = []
    header = f"{'Formula':<20} {'Predicted Band Gap (eV)'}"
    separator = "\u2500" * 45
    lines.append(header)
    lines.append(separator)

    for formula, gap in results.items():
        if gap is not None:
            lines.append(f"{formula:<20} {gap:.3f}")
        else:
            lines.append(f"{formula:<20} {'ERROR (invalid formula)'}")

    return "\n".join(lines)


def _format_json(results: dict[str, Optional[float]]) -> str:
    """Format prediction results as JSON."""
    output = {
        "predictions": [
            {"formula": f, "band_gap_eV": round(g, 4) if g is not None else None}
            for f, g in results.items()
        ]
    }
    return json.dumps(output, indent=2)


def main() -> None:
    """CLI entrypoint for band gap prediction."""
    parser = argparse.ArgumentParser(
        description="Predict band gaps of inorganic materials from chemical composition.",
        epilog="Examples:\n"
        "  python predict.py SrTiO3\n"
        "  python predict.py GaN ZnO CdTe\n"
        "  python predict.py --format json GaN ZnO\n"
        "  python predict.py --model rf GaN\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "formulas",
        nargs="+",
        help="One or more chemical formulas to predict (e.g., SrTiO3 GaN ZnO)",
    )
    parser.add_argument(
        "--model",
        choices=list(AVAILABLE_MODELS.keys()),
        default="xgb",
        help="Model to use for prediction (default: xgb)",
    )
    parser.add_argument(
        "--format",
        choices=["table", "json"],
        default="table",
        dest="output_format",
        help="Output format (default: table)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to directory containing model artifacts",
    )

    args = parser.parse_args()

    # Load model
    try:
        predictor = BandGapPredictor(model=args.model, model_dir=args.model_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Run predictions
    results = predictor.predict_batch(args.formulas)

    # Format output
    if args.output_format == "json":
        print(_format_json(results))
    else:
        print(_format_table(results))

    # Exit with error code if any predictions failed
    if any(v is None for v in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
