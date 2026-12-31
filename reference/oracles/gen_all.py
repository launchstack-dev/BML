"""Regenerate Stage 1 and Wave P0 conformance fixtures under reference/fixtures/."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
from pathlib import Path

ORACLES_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ORACLES_DIR.parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import FIXTURES_DIR, write_module_fixtures  # noqa: E402

EXPECTED_PINS = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "scikit-learn": "1.10.0",
}
MODULES = ["array", "preprocessing", "linear", "logistic", "metrics", "selection", "pipeline", "linalg", "sci", "ml"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=FIXTURES_DIR,
        help="output fixtures directory (default: reference/fixtures)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run reference/check_fixtures.py after generating",
    )
    args = parser.parse_args(argv)

    for dist, expected in EXPECTED_PINS.items():
        actual = importlib.metadata.version(dist)
        if actual != expected:
            raise SystemExit(
                f"installed {dist}=={actual} does not match Stage 1 pin {expected}; "
                "install reference/requirements-stage1.lock first"
            )

    import gen_array
    import gen_linalg_array_ext
    import gen_linear
    import gen_logistic
    import gen_metrics
    import gen_ml_wave2
    import gen_ml_wave3
    import gen_numeric_core
    import gen_p0_v2
    import gen_p1_v2
    import gen_pipeline
    import gen_preprocessing
    import gen_sci_ext
    import gen_selection

    builders = {
        "array": lambda: (
            gen_array.build()
            + gen_numeric_core.array_fancy_fixtures()
            + gen_linalg_array_ext.array_ext_fixtures()
            + gen_p0_v2.array_p0_fixtures()
            + gen_p1_v2.array_p1_fixtures()
        ),
        "preprocessing": gen_preprocessing.build,
        "linear": gen_linear.build,
        "logistic": gen_logistic.build,
        "metrics": gen_metrics.build,
        "selection": gen_selection.build,
        "pipeline": lambda: gen_pipeline.build() + gen_p0_v2.pipeline_p0_fixtures(),
        "linalg": lambda: (
            gen_numeric_core.linalg_fixtures()
            + gen_linalg_array_ext.linalg_ext_fixtures()
            + gen_p0_v2.linalg_p0_fixtures()
            + gen_p1_v2.linalg_p1_fixtures()
        ),
        "sci": lambda: (
            gen_numeric_core.sci_fixtures()
            + gen_sci_ext.sci_ext_fixtures()
            + gen_p0_v2.sci_p0_fixtures()
            + gen_p1_v2.sci_p1_fixtures()
        ),
        "ml": lambda: (
            gen_ml_wave2.build()
            + gen_ml_wave3.build()
            + gen_p0_v2.ml_p0_fixtures()
            + gen_p1_v2.ml_p1_fixtures()
        ),
    }
    if list(builders) != MODULES:
        raise SystemExit("module order mismatch")

    total = 0
    for module in MODULES:
        fixtures = builders[module]()
        count = write_module_fixtures(module, fixtures, fixtures_dir=args.fixtures_dir)
        total += count
        print(f"[{module}] {count} fixtures")
    print(f"TOTAL {total} fixtures written to {args.fixtures_dir}")

    if args.check:
        if str(REFERENCE_DIR) not in sys.path:
            sys.path.insert(0, str(REFERENCE_DIR))
        import check_fixtures
        return check_fixtures.main(["--fixtures", str(args.fixtures_dir)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
