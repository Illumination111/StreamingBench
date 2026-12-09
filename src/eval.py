import argparse
from pathlib import Path

from utils.data_execution import load_data
from model.modelclass import Model
from model.biocache import BENCHMARK_ROOT, DEFAULT_BASELINE_ROOT, DEFAULT_BIOCACHE_ROOT, STREAMING_MODELS
from benchmark.Benchmark import Benchmark

def main(args):
    data = load_data(args.data_file)

    ####### BENCHMARK #######

    benchmark = Benchmark(data)

    if args.benchmark_name == "Streaming":
        from benchmark.StreamingBench import StreamingBench
        benchmark = StreamingBench(data)
    if args.benchmark_name == "StreamingProactive":
        from benchmark.StreamingBenchProactive import StreamingBenchProactive
        benchmark = StreamingBenchProactive(data)
    if args.benchmark_name == "StreamingSQA":
        from benchmark.StreamingBenchSQA import StreamingBenchSQA
        benchmark = StreamingBenchSQA(data)
    if args.benchmark_name == "StreamingOpenStreamText":
        from benchmark.StreamingOpenStreamText import StreamingOpenStreamText
        benchmark = StreamingOpenStreamText(data)

    ##########################

    ####### MODEL ############

    model = Model()
 
    if args.model_name == "MiniCPM-V":
        from model.MiniCPMV import MiniCPMV
        model = MiniCPMV()
    if args.model_name == "MiniCPMo":
        print("MiniCPMo loaded")
        from model.MiniCPMo import MiniCPMo
        model = MiniCPMo()

    ######################

    benchmark.eval(data, model, args.output_file, args.context_time)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=Path, help="Path to the question manifest")
    parser.add_argument("--model_name", choices=("MiniCPM-V", "MiniCPMo", *STREAMING_MODELS))
    parser.add_argument("--benchmark_name", default="Streaming",
                        choices=("Streaming", "StreamingOpenStreamText", "StreamingSQA", "StreamingProactive"))
    parser.add_argument("--output_file", type=Path, help="Path to the output file")
    parser.add_argument("--context_time", type=int, help="Seconds before the query, or -1 for all history")
    parser.add_argument("--data_root", type=Path, default=BENCHMARK_ROOT / "data")
    parser.add_argument("--baseline_root", type=Path, default=DEFAULT_BASELINE_ROOT)
    parser.add_argument("--biocache_root", type=Path, default=DEFAULT_BIOCACHE_ROOT,
                        help="Path to the BioCache quadra-kv-LIF checkout")
    parser.add_argument("--model_path", type=Path, help="Override the local checkpoint directory")
    parser.add_argument("--adapter_config", type=Path,
                        help='JSON model settings. Set {"encoder": "quadra_lif"} to use eager four LIF.')
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frame_fps", type=float, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--limit_questions", type=int, help="Use the first N questions from the manifest")
    parser.add_argument("--check_data", action="store_true", help="Check video paths without loading a model")
    parser.add_argument("--resume", action="store_true", help="Resume an existing BioCache result file")
    args = parser.parse_args()
    if args.model_name in STREAMING_MODELS or args.check_data:
        if args.benchmark_name not in ("Streaming", "StreamingOpenStreamText"):
            parser.error("BioCache adapters support real-time visual QA in Streaming and StreamingOpenStreamText")
        online = args.benchmark_name == "StreamingOpenStreamText"
        if args.data_file is None:
            name = "questions_real_stream.json" if online else "questions_real.json"
            args.data_file = BENCHMARK_ROOT / "src" / "data" / name
        if args.context_time is None:
            args.context_time = -1 if online else 60
        if args.max_new_tokens < 1:
            parser.error("--max_new_tokens must be positive")
        from benchmark.BioCacheStreaming import run

        run(args, parser)
    else:
        if args.data_file is None or args.model_name is None or args.output_file is None or args.context_time is None:
            parser.error("--data_file, --model_name, --output_file and --context_time are required")
        main(args)
