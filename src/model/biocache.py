"""Load one BioCache baseline in the Python environment selected by the caller."""

import json
import sys
from pathlib import Path

BASELINES = ("DSCache", "InfiniPot-V", "LiveVLM", "MuKV", "StreamingTOM", "StreamForest")
BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE_ROOT = BENCHMARK_ROOT.parents[1] / "Baseline-for-BioCache"


def load_baseline(args):
    repo = args.baseline_root.resolve() / args.model_name
    entry = repo / "biocache_adapt" / "streamingbench.py"
    if not entry.is_file():
        raise FileNotFoundError(f"Missing baseline adapter at {entry}. Initialize the corresponding submodule.")
    config = {}
    if args.adapter_config:
        config = json.loads(args.adapter_config.read_text())
        if not isinstance(config, dict):
            raise ValueError("--adapter_config must contain a JSON object")
    sys.path.insert(0, str(repo))
    from biocache_adapt.streamingbench import load

    return load(
        model_path=args.model_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        config=config,
    )
