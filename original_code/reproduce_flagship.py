"""Reproduce Gen4 Pure Ensemble (0.3993262605208566 Public LB, 100% own-dev)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_env, "2")

ARCHIVE_ROOT = Path(__file__).resolve().parent.parent
LEVEL3_DIR = ARCHIVE_ROOT / "code" / "level3"
if str(LEVEL3_DIR) not in sys.path:
    sys.path.insert(0, str(LEVEL3_DIR))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import build_level3_submission_0712 as l3  # noqa: E402

PINNED_LAYOUT_SHA = 'f791ce2490c126af122c5ddab539223564616d6ef44c138319dfbd6552c2deb8'
PINNED_ORTH7_SHA = '1ffdeac2bd5e5e340a1d766f8d78cd61d9da35186ead0e0d23e09ff8c131ddd0'
EXPECTED_PARQUET_SHA = "33be9a1826cf3c869392568d42c556460fddccb322802be9a4758715e38791c6"
DEFAULT_LOCAL_SAMPLE = ARCHIVE_ROOT / "sample_submission.parquet"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while ch := f.read(8 << 20):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-parquet", type=Path, default=None, help="Optional output parquet path")
    ap.add_argument("--sample-submission", type=Path, default=None, help="Optional competition sample_submission.parquet for exact row ordering")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional evaluation report JSON path")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    l3.c.nb.set_num_threads(args.threads)
    layout_dir = ARCHIVE_ROOT / "layout"
    models_dir = ARCHIVE_ROOT / "models"
    orth7_dir = models_dir / "orth7_sealed"

    tmp_sample_ctx = None
    sample_path = args.sample_submission
    exact_sample_order = False
    if args.export_parquet is not None:
        if sample_path is not None:
            exact_sample_order = True
        elif DEFAULT_LOCAL_SAMPLE.is_file():
            sample_path = DEFAULT_LOCAL_SAMPLE
            exact_sample_order = True
        else:
            tmp_sample_ctx = tempfile.TemporaryDirectory(prefix="avito-repro-sample-")
            sample_path = Path(tmp_sample_ctx.name) / "canonical_sample.parquet"
            with np.load(layout_dir / "layout_test.npz", allow_pickle=False) as d:
                pl.DataFrame({"feed_id": d["feed_id"], "item_id": d["item_id"], "score": np.zeros(len(d["feed_id"]), np.float32)}).write_parquet(sample_path)
            print("NOTE: sample_submission.parquet not provided; exporting in canonical (feed_id, item_id) order.", flush=True)

    try:
        ns = SimpleNamespace(
            layout_dir=layout_dir,
            layout_sha=PINNED_LAYOUT_SHA,
            seal_orth7_dir=None,
            orth7_dir=orth7_dir,
            orth7_sha=PINNED_ORTH7_SHA,
            pillar=[],
            nested_orth7=None,
            nested_pillar=[],
            fixed_kind="full_replace",
            replace_slot=[
                f"S21={models_dir / 'Gen3_CLEAN_s21'}",
                f"V4ep1={models_dir / 'M2CFv3_ValFT_3seed'}",
            ],
            split_slot=[
                f"S23v2=.50:{models_dir / 'Gen3_CLEAN_s23_k48'}",
                f"S20v2=.50:{models_dir / 'Gen3_CLEAN_s20'}",
                f"ValFT3=.50:{models_dir / 'M1v3_ValFT_2seed'}",
            ],
            slot_temperature=[
                "S21=.45",
                "S23v2=.45",
                "S20v2=.55",
                "V4ep1=.50",
                "ValFT3=.45",
            ],
            length_temp_beta=0.30,
            n47=False,
            n47_scale=1.0,
            target_0404=False,
            bootstrap=int(args.bootstrap),
            threads=int(args.threads),
            sample_submission=sample_path,
            write_parquet=args.export_parquet,
            export_mode="fixed_swap",
            apply_test_only=False,
            out=args.out_json,
        )
        res = l3.run(ns, fixture=False)
        metrics = res["methods"]["fixed_swap"]["metrics"]
        print("REPRO_METRICS:", json.dumps(metrics, indent=2), flush=True)
        for k, v in (("M_len", 0.39785951), ("A_disjoint", 0.40469630), ("Oracle_B", 0.40430433), ("LU50", 0.35392713)):
            assert abs(float(metrics[k]) - v) <= 1e-6, f"{k} mismatch: {metrics[k]} vs {v}"
        if args.export_parquet is not None:
            got_sha = sha256_file(args.export_parquet)
            print(f"EXPORT_PARQUET={args.export_parquet} sha256={got_sha} exact_sample_order={exact_sample_order}", flush=True)
            if exact_sample_order:
                assert got_sha == EXPECTED_PARQUET_SHA, f"Parquet SHA mismatch: {got_sha} != {EXPECTED_PARQUET_SHA}"
                print("BITWISE_PARQUET_MATCH=OK", flush=True)
    finally:
        if tmp_sample_ctx is not None:
            tmp_sample_ctx.cleanup()


if __name__ == "__main__":
    main()
