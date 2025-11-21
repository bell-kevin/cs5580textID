"""Single entry point to run Parts 1 and 2 back-to-back.

This script keeps the existing behavior of the individual workflows but
lets you trigger everything with one command. It intentionally skips
PDF generation; Part 1 still emits the LaTeX source file so you can
compile it separately.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import part1_workflow
import part2_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run both text ID workflows")
    parser.add_argument(
        "--skip-part1",
        action="store_true",
        help="Run only Part 2 pipeline",
    )
    parser.add_argument(
        "--skip-part2",
        action="store_true",
        help="Run only Part 1 workflow",
    )
    parser.add_argument(
        "--part1-training-dir",
        type=Path,
        default=part1_workflow.TRAINING_ROOT,
        help="Location of Part 1 training texts",
    )
    parser.add_argument(
        "--part1-test-dir",
        type=Path,
        default=part1_workflow.TEST_ROOT,
        help="Where to download/store Part 1 test books",
    )
    parser.add_argument(
        "--part1-report-dir",
        type=Path,
        default=part1_workflow.REPORT_ROOT,
        help="Where to place Part 1 outputs",
    )
    parser.add_argument(
        "--part2-data-dir",
        type=Path,
        default=part2_pipeline.DATA_ROOT,
        help="Where to download/store Part 2 corpus",
    )
    parser.add_argument(
        "--part2-report-dir",
        type=Path,
        default=part2_pipeline.REPORT_ROOT,
        help="Where to place Part 2 outputs",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Redownload all Part 2 texts even if cached",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.skip_part1:
        print("Running Part 1 workflow...\n")
        part1_workflow.run_workflow(
            training_root=args.part1_training_dir,
            test_root=args.part1_test_dir,
            report_root=args.part1_report_dir,
        )
        print("\nCompleted Part 1.\n")

    if not args.skip_part2:
        print("Running Part 2 pipeline...\n")
        part2_pipeline.run_pipeline(
            data_dir=args.part2_data_dir,
            report_dir=args.part2_report_dir,
            force_download=args.force_download,
        )
        print("\nCompleted Part 2.")


if __name__ == "__main__":
    main()
