"""Experiment entry point.

Usage (from the project root):
    python3 code/src/run.py --config experiments/configs/EXP01.yaml [--seeds 0 1]
Reads the YAML config (resolving `inherit:`), dispatches on its `id`, writes outputs under results/ (paths in the config).
`--seeds` overrides the config seeds for quick checks only; paper numbers use the config seeds (>= 5).
"""
import argparse
import importlib
import sys
from pathlib import Path

import yaml

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))

EXPERIMENTS = {
    "EXP01": "exp01.static_vs_naive",
    "EXP02": "exp02.drift_eval",
    "EXP03": "exp03.drift_aware_moe",
    "EXP04": "exp04.detector_eval",
    "EXP05": "exp05.edge_cost",
    "RQ1CHK": "diagnostics.rq1_checks",
    "EXP07": "exp07.ablation",
    "EXP08": "exp08.lambda_sensitivity",
    "EXP09": "exp09.arimax_causal",
    "EXP10": "exp10.pooling_target",
    "EXP11": "exp11.pooled_online",
    "EXP12": "exp12.margin_decision",
}


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    """YAML config; `inherit: OTHER.yaml` (same folder) is loaded first and overridden key by key."""
    cfg = yaml.safe_load(path.read_text())
    parent = cfg.pop("inherit", None)
    return _merge(load_config(path.parent / parent), cfg) if parent else cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="path to experiments/configs/EXPnn.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", help="override config seeds (quick checks only)")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path) if (Path.cwd() / cfg_path).exists() else ROOT / cfg_path
    cfg = load_config(cfg_path)
    exp_id = cfg["id"]
    if exp_id not in EXPERIMENTS:
        sys.exit(f"{exp_id} has no implementation yet (known: {', '.join(EXPERIMENTS)})")
    seeds = args.seeds if args.seeds else cfg["seeds"]
    if not args.seeds and len(seeds) < 5:
        sys.exit(f"{exp_id}: config lists {len(seeds)} seeds; CLAUDE.md rule 7 requires >= 5")
    importlib.import_module(EXPERIMENTS[exp_id]).run(cfg, ROOT, seeds)


if __name__ == "__main__":
    main()
