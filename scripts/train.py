#!/usr/bin/env python3
"""Train the recombinase retrieval model, or evaluate test explicitly.

Examples:
  python scripts/train.py --set run_name=baseline
  python scripts/train.py --set protein_group=esm2 --set protein_pooling=seg_mean_concat
  python scripts/train.py --config my_config.json --set main_loss=infonce

Test evaluation is a separate, explicit step (never run during training):
  python scripts/train.py --eval-test --set run_name=baseline
  python scripts/train.py --eval-test --checkpoint runs/baseline/best_primary.pt

--eval-test loads the best_primary checkpoint (val-selected), evaluates
test queries against the train+val library with coverage denominator, and
exports no-match scores computed from those best weights.

On Kaggle, mount datasets recombinase / recombinase-embeddings /
recombinase-clusters; paths are auto-discovered under /kaggle/input.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from recombinase_model.config import load_config
from recombinase_model.train import main, main_test

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="", help="JSON config file")
    parser.add_argument("--set", action="append", default=[],
                        dest="overrides", help="key=value override (repeatable)")
    parser.add_argument("--eval-test", action="store_true",
                        help="evaluate test from best checkpoint, no training")
    parser.add_argument("--checkpoint", default="",
                        help="checkpoint for --eval-test "
                             "(default runs/<run_name>/best_primary.pt)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    if args.eval_test:
        main_test(cfg, args.checkpoint)
    else:
        main(cfg)
