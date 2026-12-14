"""Render quantitative figures from the supplied CSVs, optionally including a local EEG trace."""

import argparse
from pathlib import Path

from style import FONT, ROOT
from comparison import comparison
from results import operating, recovery
from utility import utility
from waveform import waveform

DEFAULT_WAVEFORM = ROOT / "outputs" / "fixed" / "round2_waveform.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--waveform",
        type=Path,
        nargs="?",
        const=DEFAULT_WAVEFORM,
        metavar="CSV",
        help="Include Figure 7 using outputs/fixed/round2_waveform.csv or a specified local CSV.",
    )
    args = parser.parse_args()
    if args.waveform is not None and not args.waveform.is_file():
        parser.error(
            f"Missing waveform CSV {args.waveform}. "
            "After preparing BCI2a, run python scripts/evaluate_fixed.py --dataset bci2a --waveform "
            "or omit --waveform to render Figures 4, 5, 6 and 8."
        )

    print(f"Rendering to outputs/figures/ using {FONT}")
    recovery()
    comparison()
    operating()
    if args.waveform is not None:
        waveform(args.waveform)
    utility()


if __name__ == "__main__":
    main()
