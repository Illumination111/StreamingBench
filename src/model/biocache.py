"""Load a BioCache streaming model in the environment selected by the caller."""

import json
import sys
from pathlib import Path

BASELINES = ("DSCache", "InfiniPot-V", "LiveVLM", "MuKV", "StreamingTOM", "StreamForest")
QUADRA_LIF = "BioCache-Quadra-LIF"
NATIVE_KV = "Qwen2.5-VL-NativeKV"
STREAMING_MODELS = (*BASELINES, QUADRA_LIF, NATIVE_KV)
BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE_ROOT = BENCHMARK_ROOT.parents[1] / "Baseline-for-BioCache"
DEFAULT_BIOCACHE_ROOT = BENCHMARK_ROOT.parents[1] / "BioCache-fourier-quadra-kv-LIF"


def load_streaming_model(args):
    config = {}
    if args.adapter_config:
        config = json.loads(args.adapter_config.read_text())
        if not isinstance(config, dict):
            raise ValueError("--adapter_config must contain a JSON object")
    if args.model_name in (QUADRA_LIF, NATIVE_KV):
        src = args.biocache_root.resolve() / "src"
        entry = src / "biocache" / "adapters" / "streamingbench.py"
        if not entry.is_file():
            raise FileNotFoundError(f"Missing BioCache adapter at {entry}. Set --biocache_root to its checkout.")
        sys.path.insert(0, str(src))
        from biocache.adapters import streamingbench

        load = streamingbench.load if args.model_name == QUADRA_LIF else streamingbench.load_native
    else:
        repo = args.baseline_root.resolve() / args.model_name
        entry = repo / "biocache_adapt" / "streamingbench.py"
        if not entry.is_file():
            raise FileNotFoundError(f"Missing baseline adapter at {entry}. Initialize the corresponding submodule.")
        sys.path.insert(0, str(repo))
        from biocache_adapt.streamingbench import load

    model = load(
        model_path=args.model_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        config=config,
    )
    if args.model_name == QUADRA_LIF:
        print(f"{args.model_name} encoder={model.config.encoder}", flush=True)
    return model
