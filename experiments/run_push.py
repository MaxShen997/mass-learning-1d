"""Run the eight-command task from the measured state and mass prior."""

import argparse
from pathlib import Path

from pusher_learning.episode import run_episode

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", choices=[0.0, 0.03, 0.1], type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="Recover the committed execution prefix in --output"
    )
    args = parser.parse_args()
    run_episode(args.output, args.weight, args.resume)
