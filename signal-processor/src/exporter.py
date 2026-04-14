"""Export recorded BCI sessions to research-friendly formats.

Reads JSONL session files (produced by SessionRecorder) and exports them as:
- CSV: for analysis in pandas, R, Excel, etc. (no extra dependencies)
- EDF+: European Data Format, the de facto standard for EEG in research
        (requires pyedflib, install with pip install ".[export]")

Usage:
    python -m src.exporter session.jsonl --format csv --output session.csv
    python -m src.exporter session.jsonl --format edf --output session.edf
"""

import argparse
import csv
import json
import logging
import sys
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

# Column order for CSV export. Flat schema for easy analysis.
CSV_COLUMNS = (
    "timestamp_unix_ms",
    "session_id",
    "device_id",
    "primary_state",
    "state_confidence",
    "attention",
    "relaxation",
    "cognitive_load",
    "delta",
    "theta",
    "alpha",
    "beta",
    "gamma",
    "signal_quality",
    "artifact_probability",
)

# EDF+ signal definitions. One signal per derived metric.
# EDF+ requires physical_min < physical_max, so we clamp/scale appropriately.
EDF_SIGNAL_LABELS = (
    "attention",
    "relaxation",
    "cognitive_load",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "signal_quality",
    "artifact_prob",
)


def _iter_session(file_path: str) -> Iterator[dict[str, Any]]:
    """Yield BCIState dicts from a JSONL session file.

    Args:
        file_path: Path to the JSONL session file.

    Yields:
        One BCIState dict per non-empty line.
    """
    with open(file_path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping invalid JSON at %s:%d", file_path, line_num)
                continue


def _row_from_state(state: dict[str, Any]) -> dict[str, Any]:
    """Flatten a BCIState dict into a CSV row dict."""
    band_powers = state.get("band_powers") or {}
    scores = state.get("scores") or {}
    state_obj = state.get("state") or {}
    return {
        "timestamp_unix_ms": state.get("timestamp_unix_ms", 0),
        "session_id": state.get("session_id", ""),
        "device_id": state.get("device_id", ""),
        "primary_state": state_obj.get("primary", "unknown"),
        "state_confidence": state_obj.get("confidence", 0.0),
        "attention": scores.get("attention", 0.0),
        "relaxation": scores.get("relaxation", 0.0),
        "cognitive_load": scores.get("cognitive_load", 0.0),
        "delta": band_powers.get("delta", 0.0),
        "theta": band_powers.get("theta", 0.0),
        "alpha": band_powers.get("alpha", 0.0),
        "beta": band_powers.get("beta", 0.0),
        "gamma": band_powers.get("gamma", 0.0),
        "signal_quality": state.get("signal_quality", 0.0),
        "artifact_probability": state.get("artifact_probability", 0.0),
    }


def export_csv(jsonl_path: str, output_path: str) -> int:
    """Export a JSONL session to CSV.

    Args:
        jsonl_path: Input JSONL session file.
        output_path: Output CSV path.

    Returns:
        Number of rows written.
    """
    count = 0
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for state in _iter_session(jsonl_path):
            writer.writerow(_row_from_state(state))
            count += 1
    logger.info("Wrote %d rows to %s", count, output_path)
    return count


def export_edf(jsonl_path: str, output_path: str) -> int:
    """Export a JSONL session to EDF+ (European Data Format Plus).

    Exports 10 derived signals (scores, band powers, quality metrics) at the
    session's effective sample rate, with primary state as annotations.

    Args:
        jsonl_path: Input JSONL session file.
        output_path: Output EDF+ path.

    Returns:
        Number of samples written.

    Raises:
        ImportError: if pyedflib is not installed. Install with pip install ".[export]".
    """
    try:
        import pyedflib  # type: ignore
    except ImportError as e:
        raise ImportError(
            'pyedflib is required for EDF+ export. Install with: pip install ".[export]"'
        ) from e

    # Collect all samples from the session
    states = list(_iter_session(jsonl_path))
    if not states:
        logger.error("No valid states in %s", jsonl_path)
        return 0

    # Infer effective sample rate from timestamps
    n_samples = len(states)
    first_ts = states[0].get("timestamp_unix_ms", 0)
    last_ts = states[-1].get("timestamp_unix_ms", 0)
    duration_s = max((last_ts - first_ts) / 1000.0, 1.0)
    sample_rate = max(int(round(n_samples / duration_s)), 1)

    # Build per-signal arrays (all 0-1 or small positive values)
    signals: list[list[float]] = [[] for _ in EDF_SIGNAL_LABELS]
    annotations: list[tuple[float, float, str]] = []
    last_primary: str | None = None

    for i, state in enumerate(states):
        scores = state.get("scores") or {}
        band_powers = state.get("band_powers") or {}
        signals[0].append(float(scores.get("attention", 0.0)))
        signals[1].append(float(scores.get("relaxation", 0.0)))
        signals[2].append(float(scores.get("cognitive_load", 0.0)))
        signals[3].append(float(band_powers.get("delta", 0.0)))
        signals[4].append(float(band_powers.get("theta", 0.0)))
        signals[5].append(float(band_powers.get("alpha", 0.0)))
        signals[6].append(float(band_powers.get("beta", 0.0)))
        signals[7].append(float(band_powers.get("gamma", 0.0)))
        signals[8].append(float(state.get("signal_quality", 0.0)))
        signals[9].append(float(state.get("artifact_probability", 0.0)))

        primary = (state.get("state") or {}).get("primary", "unknown")
        if primary != last_primary:
            onset_s = i / sample_rate
            annotations.append((onset_s, -1.0, f"state={primary}"))
            last_primary = primary

    # Write EDF+ file
    writer = pyedflib.EdfWriter(
        output_path,
        len(EDF_SIGNAL_LABELS),
        file_type=pyedflib.FILETYPE_EDFPLUS,
    )
    try:
        signal_headers = []
        for label in EDF_SIGNAL_LABELS:
            # Band powers can exceed 1, scores are 0-1
            is_score = label in {
                "attention",
                "relaxation",
                "cognitive_load",
                "signal_quality",
                "artifact_prob",
            }
            # EDF+ physical_max field is limited to 8 chars in the header.
            # Use 99999.9 for band powers so it fits as "99999.90".
            signal_headers.append(
                {
                    "label": label,
                    "dimension": "uV^2/Hz" if not is_score else "",
                    "sample_frequency": sample_rate,
                    "physical_min": 0.0,
                    "physical_max": 1.0 if is_score else 99999.9,
                    "digital_min": -32768,
                    "digital_max": 32767,
                    "transducer": "",
                    "prefilter": "",
                }
            )
        writer.setSignalHeaders(signal_headers)

        import numpy as np  # numpy is a main dependency

        writer.writeSamples([np.array(s, dtype=np.float64) for s in signals])

        for onset, duration, description in annotations:
            writer.writeAnnotation(onset, duration, description)
    finally:
        writer.close()

    logger.info(
        "Wrote EDF+ file with %d samples at %d Hz to %s",
        n_samples,
        sample_rate,
        output_path,
    )
    return n_samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export recorded BCI sessions to CSV or EDF+ format.",
    )
    parser.add_argument("input", help="Input JSONL session file")
    parser.add_argument(
        "--format",
        choices=["csv", "edf"],
        default="csv",
        help="Output format (default: csv)",
    )
    parser.add_argument("--output", required=True, help="Output file path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.format == "csv":
        export_csv(args.input, args.output)
    elif args.format == "edf":
        try:
            export_edf(args.input, args.output)
        except ImportError as e:
            logger.error("%s", e)
            sys.exit(1)


if __name__ == "__main__":
    main()
