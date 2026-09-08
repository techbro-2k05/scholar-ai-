#!/usr/bin/env python3

"""
Scholar AI - Dataset Relabeling through the local Django REST API.

Expected directory layout:

    project/
    ├── dataset/
    │   ├── paper1.pdf
    │   ├── paper2.pdf
    │   └── ...
    │
    └── dataset_label/
        └── relabel_dataset_ollama.py

Run this script from dataset_label/:

    python relabel_dataset_ollama.py

The script sends each PDF to:

    http://127.0.0.1:8000/api/dataset/evaluate/

The endpoint should be the separate DatasetEvaluationView that calls
your existing get_llm_provider().run_full_analysis(...).

No existing API or database record is modified by this script.

IMPORTANT:
- WORKERS defaults to 1 to keep RAM/VRAM usage low.
- MAX_PAPERS controls how many papers are processed.
- MAX_PAPERS = None means process the complete dataset.
- RETRIES is the number of retries AFTER the first attempt.
- Results are written immediately after each successful paper.
- The script resumes automatically by skipping papers already in the CSV.
- Papers that still fail after all retries go into the failures CSV.
"""


import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


# =============================================================================
# CONFIGURATION - CHANGE THESE
# =============================================================================

# ---------------------------------------------------------------------------
# How many papers should be processed?
#
# For testing:
#     MAX_PAPERS = 5
#
# For the complete dataset:
#     MAX_PAPERS = None
# ---------------------------------------------------------------------------
MAX_PAPERS = None


# ---------------------------------------------------------------------------
# Number of simultaneous workers.
#
# IMPORTANT FOR OLLAMA:
# Keep this at 1 if you want to minimize RAM/VRAM usage.
#
# Increase only if you intentionally want multiple papers evaluated at once.
# ---------------------------------------------------------------------------
WORKERS = 5


# ---------------------------------------------------------------------------
# Number of retries AFTER the first attempt.
#
# RETRIES = 4 means:
#
#     Attempt 1
#     Retry 1
#     Retry 2
#     Retry 3
#     Retry 4
#
# = 5 total attempts.
# ---------------------------------------------------------------------------
RETRIES = 0


# Django endpoint created specifically for dataset evaluation.
API_URL = "http://127.0.0.1:8000/api/dataset/evaluate/"


# ---------------------------------------------------------------------------
# Directory layout:
#
#     project/
#     ├── dataset/
#     └── dataset_label/
#
# This script is inside dataset_label/, so dataset is ../dataset.
# ---------------------------------------------------------------------------
DATASET_DIR = Path("../dataset")


# Output files are created in dataset_label/.
OUTPUT_CSV = Path("dataset_result_ollama.csv")
FAILURES_CSV = Path("dataset_result_ollama_failures.csv")


# Maximum time for one API request.
# Large PDFs + Ollama can take a while.
REQUEST_TIMEOUT = 1200


# Small pause between papers.
PAUSE_BETWEEN_PAPERS = 1


# Initial retry wait.
# Actual waits grow with each retry.
RETRY_WAIT = 10


# =============================================================================
# CSV COLUMNS
# =============================================================================

OUTPUT_FIELDS = [
    "filepath",
    "status",

    "provider",
    "model",

    "quantity_score",
    "quality_score",
    "relevance_score",
    "manner_score",

    "overall_quality_score",
    "bias_score",

    "technical_correctness_score",
    "methodology_score",
    "experimental_evaluation_score",
    "novelty_score",
    "clarity_score",
    "reproducibility_score",

    "bias_summary",
    "quality_feedback",

    "grice_evaluation_json",
    "statistical_score_justification_json",
    "diagnostic_evaluation_json",
    "claim_audits_json",
    "viva_questions_json",
    "bias_detections_json",
    "analysis_report_json",

    # Complete output returned by the API.
    "full_result_json",
]


FAILURE_FIELDS = [
    "filepath",
    "attempts",
    "error",
]


# =============================================================================
# HELPERS
# =============================================================================

def get_score(value):
    """Extract a score from a dictionary containing a 'score' field."""
    if isinstance(value, dict):
        return value.get("score")
    return None


def json_string(value):
    """Serialize nested dictionaries/lists into one CSV cell."""
    return json.dumps(
        value if value is not None else {},
        ensure_ascii=False,
    )


def discover_pdfs(dataset_dir):
    """
    Find all PDFs recursively and sort them deterministically.
    """
    return sorted(
        (
            path
            for path in dataset_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() == ".pdf"
        ),
        key=lambda p: str(p).lower(),
    )


def csv_filepath(pdf_path):
    """
    Return the dataset-relative path that should be stored in CSV.

    Example:

        ../dataset/102673633.pdf

    becomes:

        dataset/102673633.pdf

    This intentionally removes the machine-specific absolute path.

    For nested files:

        ../dataset/conference/a/paper.pdf

    becomes:

        dataset/conference/a/paper.pdf

    Therefore the filepath is NOT merely the filename.
    """
    try:
        relative_to_dataset = pdf_path.resolve().relative_to(
            DATASET_DIR.resolve()
        )
        return str(Path("dataset") / relative_to_dataset)
    except ValueError:
        # Fallback, though normally the PDF will always be inside dataset/.
        return str(pdf_path)


def load_processed(output_path):
    """
    Load papers already successfully written to the results CSV.

    The stored path is dataset-relative, e.g.:

        dataset/102673633.pdf
    """
    processed = set()

    if not output_path.exists():
        return processed

    try:
        with output_path.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as f:
            reader = csv.DictReader(f)

            for row in reader:
                filepath = row.get("filepath")

                if filepath:
                    processed.add(filepath)

    except Exception as exc:
        print(
            f"WARNING: Could not read existing output CSV: {exc}"
        )

    return processed


def ensure_csv_header(path, fieldnames):
    """Create the CSV and header if it does not already exist."""
    if path.exists() and path.stat().st_size > 0:
        return

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()


def make_output_row(pdf_path, api_response):
    """
    Convert the complete API response into a convenient CSV row.

    Individual scores are extracted for easy analysis, while all nested
    structures are also preserved as JSON.
    """

    result = api_response.get("result", {})

    if not isinstance(result, dict):
        raise ValueError(
            "API returned an invalid result object."
        )

    analysis_report = result.get("analysis_report") or {}

    if not isinstance(analysis_report, dict):
        analysis_report = {}

    grice = analysis_report.get("grice_evaluation") or {}

    if not isinstance(grice, dict):
        grice = {}

    diagnostics = result.get("diagnostic_evaluation") or {}

    if not isinstance(diagnostics, dict):
        diagnostics = {}

    return {
        # IMPORTANT:
        # Store dataset/<relative path>, NOT the absolute Mac path.
        "filepath": csv_filepath(pdf_path),

        "status": "success",

        "provider": api_response.get("provider"),
        "model": api_response.get("model"),

        "quantity_score": get_score(
            grice.get("quantity")
        ),
        "quality_score": get_score(
            grice.get("quality")
        ),
        "relevance_score": get_score(
            grice.get("relevance")
        ),
        "manner_score": get_score(
            grice.get("manner")
        ),

        "overall_quality_score": result.get(
            "quality_score"
        ),
        "bias_score": result.get(
            "bias_score"
        ),

        "technical_correctness_score": get_score(
            diagnostics.get("technical_correctness")
        ),
        "methodology_score": get_score(
            diagnostics.get("methodology")
        ),
        "experimental_evaluation_score": get_score(
            diagnostics.get("experimental_evaluation")
        ),
        "novelty_score": get_score(
            diagnostics.get("novelty")
        ),
        "clarity_score": get_score(
            diagnostics.get("clarity")
        ),
        "reproducibility_score": get_score(
            diagnostics.get("reproducibility")
        ),

        "bias_summary": result.get(
            "bias_summary",
            "",
        ),

        "quality_feedback": result.get(
            "quality_feedback",
            "",
        ),

        "grice_evaluation_json": json_string(
            grice
        ),

        "statistical_score_justification_json": json_string(
            analysis_report.get(
                "statistical_score_justification"
            )
        ),

        "diagnostic_evaluation_json": json_string(
            diagnostics
        ),

        "claim_audits_json": json_string(
            result.get("claim_audits", [])
        ),

        "viva_questions_json": json_string(
            result.get("viva_questions", [])
        ),

        "bias_detections_json": json_string(
            result.get("bias_detections", [])
        ),

        "analysis_report_json": json_string(
            analysis_report
        ),

        # Preserve the complete result exactly as returned by Django.
        "full_result_json": json_string(
            result
        ),
    }


# =============================================================================
# API REQUEST
# =============================================================================

class NonRetryableError(Exception):
    """Used for HTTP 4xx errors where retrying is generally pointless."""


def evaluate_pdf(
    pdf_path,
    retries=RETRIES,
    timeout=REQUEST_TIMEOUT,
):
    """
    Send one PDF to the Django evaluation endpoint.

    Retries:
    - connection errors
    - timeouts
    - HTTP 5xx
    - invalid JSON
    - API status != success
    - malformed successful responses

    A paper is considered failed only after ALL attempts fail.
    """

    total_attempts = retries + 1
    last_error = None

    session = requests.Session()

    for attempt in range(1, total_attempts + 1):

        try:
            print(
                f"      Attempt {attempt}/{total_attempts}"
            )

            with pdf_path.open("rb") as pdf_file:
                response = session.post(
                    API_URL,
                    files={
                        "pdf_file": (
                            pdf_path.name,
                            pdf_file,
                            "application/pdf",
                        )
                    },
                    timeout=timeout,
                )

            # HTTP 5xx is retryable.
            # Your DatasetEvaluationView returns 500 when the evaluation
            # pipeline/Ollama raises an exception.
            if response.status_code >= 500:
                try:
                    body = response.json()
                except Exception:
                    body = response.text[:2000]

                raise RuntimeError(
                    f"HTTP {response.status_code}: {body}"
                )

            # HTTP 4xx is generally a bad request and retrying is unlikely
            # to fix it.
            if response.status_code >= 400:
                try:
                    body = response.json()
                except Exception:
                    body = response.text[:2000]

                raise NonRetryableError(
                    f"HTTP {response.status_code}: {body}"
                )

            try:
                data = response.json()
            except Exception as exc:
                raise RuntimeError(
                    f"Django returned invalid JSON: {exc}"
                ) from exc

            if data.get("status") != "success":
                raise RuntimeError(
                    data.get("error")
                    or "API returned status != success"
                )

            if not isinstance(
                data.get("result"),
                dict,
            ):
                raise RuntimeError(
                    "API returned success but result is not a dictionary."
                )

            if not data.get("model"):
                raise RuntimeError(
                    "API response did not contain a model name."
                )

            return data, attempt

        except NonRetryableError:
            raise

        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            last_error = exc

        except Exception as exc:
            last_error = exc

        if attempt < total_attempts:
            wait = min(
                RETRY_WAIT * attempt,
                60,
            )

            print(
                f"      Failed: {last_error}"
            )
            print(
                f"      Waiting {wait}s before retry..."
            )

            time.sleep(wait)

    raise RuntimeError(
        f"Failed after {total_attempts} attempts: "
        f"{last_error}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    dataset_dir = DATASET_DIR.resolve()
    output_path = OUTPUT_CSV.resolve()
    failures_path = FAILURES_CSV.resolve()

    if not dataset_dir.exists():
        raise SystemExit(
            f"Dataset directory does not exist:\n"
            f"  {dataset_dir}\n\n"
            f"Expected:\n"
            f"  project/\n"
            f"  ├── dataset/\n"
            f"  └── dataset_label/\n"
        )

    if WORKERS < 1:
        raise SystemExit(
            "WORKERS must be at least 1."
        )

    if MAX_PAPERS is not None and MAX_PAPERS < 1:
        raise SystemExit(
            "MAX_PAPERS must be None or >= 1."
        )

    if RETRIES < 0:
        raise SystemExit(
            "RETRIES cannot be negative."
        )

    pdfs = discover_pdfs(dataset_dir)

    total_found = len(pdfs)

    # Apply global paper limit.
    if MAX_PAPERS is not None:
        pdfs = pdfs[:MAX_PAPERS]

    processed = load_processed(output_path)

    # Compare using the SAME dataset-relative filepath that is stored in CSV.
    remaining = [
        pdf
        for pdf in pdfs
        if csv_filepath(pdf) not in processed
    ]

    ensure_csv_header(
        output_path,
        OUTPUT_FIELDS,
    )

    ensure_csv_header(
        failures_path,
        FAILURE_FIELDS,
    )

    print()
    print("=" * 80)
    print("Scholar AI - Ollama Dataset Relabeling")
    print("=" * 80)
    print(f"API:               {API_URL}")
    print(f"Dataset:           {dataset_dir}")
    print(f"Total PDFs found:  {total_found}")
    print(f"MAX_PAPERS:        {MAX_PAPERS}")
    print(f"Selected:          {len(pdfs)}")
    print(f"Already processed: {len(processed)}")
    print(f"Remaining:         {len(remaining)}")
    print(f"WORKERS:           {WORKERS}")
    print(f"RETRIES:           {RETRIES}")
    print(f"Total attempts:    {RETRIES + 1}")
    print(f"Output:            {output_path}")
    print(f"Failures:          {failures_path}")
    print("=" * 80)
    print()

    if not remaining:
        print("Nothing to process.")
        return

    success_count = 0
    failure_count = 0

    # =========================================================================
    # WORKERS = 1
    #
    # Recommended for Ollama on your Mac.
    # =========================================================================
    if WORKERS == 1:

        with output_path.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as output_file, failures_path.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as failure_file:

            output_writer = csv.DictWriter(
                output_file,
                fieldnames=OUTPUT_FIELDS,
            )

            failure_writer = csv.DictWriter(
                failure_file,
                fieldnames=FAILURE_FIELDS,
            )

            for index, pdf_path in enumerate(
                remaining,
                start=1,
            ):

                print(
                    f"[{index}/{len(remaining)}] "
                    f"RUN: {csv_filepath(pdf_path)}"
                )

                start_time = time.time()

                try:
                    api_response, attempts = evaluate_pdf(
                        pdf_path
                    )

                    row = make_output_row(
                        pdf_path,
                        api_response,
                    )

                    # Write immediately so progress survives interruption.
                    output_writer.writerow(row)
                    output_file.flush()

                    success_count += 1

                    elapsed = time.time() - start_time

                    print(
                        f"      SUCCESS"
                        f" | model={row['model']}"
                        f" | score={row['overall_quality_score']}"
                        f" | bias={row['bias_score']}"
                        f" | attempts={attempts}"
                        f" | time={elapsed:.1f}s"
                    )

                except Exception as exc:

                    failure_count += 1

                    failure_writer.writerow({
                        "filepath": csv_filepath(pdf_path),
                        "attempts": RETRIES + 1,
                        "error": str(exc),
                    })

                    failure_file.flush()

                    print(
                        f"      FAILED AFTER ALL RETRIES:"
                        f" {exc}"
                    )

                time.sleep(
                    PAUSE_BETWEEN_PAPERS
                )

    # =========================================================================
    # WORKERS > 1
    #
    # Available because WORKERS is a global configuration variable.
    #
    # WARNING:
    # Multiple simultaneous Ollama requests can substantially increase
    # RAM/VRAM usage. Keep WORKERS = 1 for your current use case.
    # =========================================================================
    else:

        with output_path.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as output_file, failures_path.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as failure_file:

            output_writer = csv.DictWriter(
                output_file,
                fieldnames=OUTPUT_FIELDS,
            )

            failure_writer = csv.DictWriter(
                failure_file,
                fieldnames=FAILURE_FIELDS,
            )

            with ThreadPoolExecutor(
                max_workers=WORKERS
            ) as executor:

                futures = {
                    executor.submit(
                        evaluate_pdf,
                        pdf_path,
                    ): pdf_path
                    for pdf_path in remaining
                }

                completed = 0

                for future in as_completed(futures):

                    pdf_path = futures[future]
                    completed += 1

                    print(
                        f"[{completed}/{len(remaining)}] "
                        f"FINISHED: {csv_filepath(pdf_path)}"
                    )

                    try:
                        api_response, attempts = future.result()

                        row = make_output_row(
                            pdf_path,
                            api_response,
                        )

                        output_writer.writerow(row)
                        output_file.flush()

                        success_count += 1

                        print(
                            f"      SUCCESS"
                            f" | model={row['model']}"
                            f" | score={row['overall_quality_score']}"
                            f" | bias={row['bias_score']}"
                            f" | attempts={attempts}"
                        )

                    except Exception as exc:

                        failure_count += 1

                        failure_writer.writerow({
                            "filepath": csv_filepath(pdf_path),
                            "attempts": RETRIES + 1,
                            "error": str(exc),
                        })

                        failure_file.flush()

                        print(
                            f"      FAILED AFTER ALL RETRIES:"
                            f" {exc}"
                        )

    print()
    print("=" * 80)
    print("RELABELING FINISHED")
    print("=" * 80)
    print(f"Successful: {success_count}")
    print(f"Failed:     {failure_count}")
    print(f"Skipped:    {len(pdfs) - len(remaining)}")
    print()
    print(f"Results CSV:  {output_path}")
    print(f"Failures CSV: {failures_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
