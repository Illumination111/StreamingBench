# StreamingBench: Assessing the Gap for MLLMs to Achieve Streaming Video Understanding

<div align="center">
  <img src="./figs/icon.png" width="100%" alt="StreamingBench Banner">

  <div style="margin: 30px 0">
    <a href="https://streamingbench.github.io/" style="margin: 0 10px">🏠 Project Page</a> |
    <a href="https://arxiv.org/abs/2411.03628" style="margin: 0 10px">📄 arXiv Paper</a> |
    <a href="https://huggingface.co/datasets/mjuicem/StreamingBench" style="margin: 0 10px">📦 Dataset</a> |
    <a href="https://streamingbench.github.io/#leaderboard" style="margin: 0 10px">🏅Leaderboard</a>
  </div>
</div>

**StreamingBench** evaluates **Multimodal Large Language Models (MLLMs)** in real-time, streaming video understanding tasks. 🌟




------

[**NEW!** 2025.05.15] 🔥: [Seed1.5-VL](https://github.com/ByteDance-Seed/Seed1.5-VL) achieved ALL model SOTA with a score of 82.80 on the Proactive Output.

[**NEW!** 2025.03.17] ⭐: [ViSpeeker](https://arxiv.org/abs/2503.12769) achieved Open-Source SOTA with a score of 61.60 on the Omni-Source Understanding.

[**NEW!** 2025.01.14] 🚀: [MiniCPM-o 2.6](https://github.com/OpenBMB/MiniCPM-o) achieved Streaming SOTA with a score of 66.01 on the Overall benchmark.

[**NEW!** 2025.01.06] 🏆: [Dispider](https://github.com/Mark12Ding/Dispider) achieved Streaming SOTA with a score of 53.12 on the Overall benchmark.

[**NEW!** 2024.12.09] 🎉: [InternLM-XComposer2.5-OmniLive](https://github.com/InternLM/InternLM-XComposer) achieved 73.79 on Real-Time Visual Understanding.

------

## 🎞️ Overview

As MLLMs continue to advance, they remain largely focused on offline video comprehension, where all frames are pre-loaded before making queries. However, this is far from the human ability to process and respond to video streams in real-time, capturing the dynamic nature of multimedia content. To bridge this gap, **StreamingBench** introduces the first comprehensive benchmark for streaming video understanding in MLLMs.

### Key Evaluation Aspects
- 🎯 **Real-time Visual Understanding**: Can the model process and respond to visual changes in real-time?
- 🔊 **Omni-source Understanding**: Does the model integrate visual and audio inputs synchronously in real-time video streams?
- 🎬 **Contextual Understanding**: Can the model comprehend the broader context within video streams?

### Dataset Statistics
- 📊 **900** diverse videos
- 📝 **4,500** human-annotated QA pairs
- ⏱️ Five questions per video at different timestamps
#### 🎬 Video Categories
<div align="center">
  <img src="./figs/StreamingBench_Video.png" width="80%" alt="Video Categories">
</div>

#### 🔍 Task Taxonomy
<div align="center">
  <img src="./figs/task_taxonomy.png" width="80%" alt="Task Taxonomy">
</div>

## 📐 Dataset Examples
https://github.com/user-attachments/assets/e6d1655d-ab3f-47a7-973a-8fd6c8962307
<div align="center">
  <video width="100%" controls>
    <source src="./figs/example.video" type="video/mp4">
    Your browser does not support the video tag.
  </video>
</div>

## 🔮 Evaluation Pipeline

### Requirements

- Python 3.x
- ffmpeg-python

### Data Preparation

1. **Download Dataset**: Retrieve all necessary files from the [StreamingBench Dataset](https://huggingface.co/datasets/mjuicem/StreamingBench).
   
2. **Decompress Files**: Extract the downloaded files and organize them in the `./data` directory as follows:

   ```
   StreamingBench/
   ├── data/
   │   ├── real/               # Unzip Real Time Visual Understanding_*.zip into this folder
   │   ├── omni/               # Unzip other .zip files into this folder
   │   ├── sqa/                # Unzip Sequential Question Answering_*.zip into this folder
   │   └── proactive/          # Unzip Proactive Output_*.zip into this folder
   ```

3. **Preprocess Data**: Run the following command to preprocess the data:

   ```bash
   cd ./scripts
   bash preprocess.sh
   ```

### Model Preparation

Prepare your own model for evaluation by following the instructions provided [here](./docs/model_guide.md). This guide will help you set up and configure your model to ensure it is ready for testing against the dataset.

### Evaluation

Now you can run the benchmark:

```sh
bash eval.sh
```

This will run the benchmark and save the results to the specified output file. Then you can calculate the metrics using the following command:
```sh
bash stats.sh
```

### BioCache and baselines

The Real-Time Visual Understanding split supports DSCache, InfiniPot-V, LiveVLM, MuKV,
StreamingTOM, and BioCache-Quadra-LIF through `src/eval.py`. Keep the extracted videos in
`data/real/sample_N/video.mp4`. The evaluator reads the official manifests directly.
It interprets the malformed `sample_132` timestamp `00:12450` as `00:12:45`.

```bash
python src/eval.py --check_data
python src/eval.py --check_data --benchmark_name StreamingOpenStreamText
```

The five Qwen adapters can share the local DSCache Python environment with
Transformers 4.57.3 and the Qwen2.5-VL-7B checkpoint.

```bash
PY=~/.conda/envs/biocache-baseline-DSCache/bin/python
CUDA_VISIBLE_DEVICES=0 "$PY" src/eval.py --model_name DSCache \
  --context_time 60 --output_file outputs/real/DSCache.json
```

- `Streaming` uses the 60 seconds before each question by default. Set `--context_time -1` to use the entire prefix.
- `--benchmark_name StreamingOpenStreamText` uses the official online manifest and advances one session per video in timestamp order. Questions use text instructions.
- `--frame_fps` sets the sampling rate, which defaults to 1 frame per second. `--limit_questions 2` runs a smoke test. Use `--resume` with the same model and settings to resume a result file.
- `--baseline_root` locates the baseline repositories and defaults to the sibling `Baseline-for-BioCache` checkout. `--adapter_config` accepts a JSON file with model-specific settings, such as `{"cache_tokens": 6000}` for InfiniPot-V.

Run the Quadra-LIF branch in the BioCache environment with the Qwen2.5-VL-7B checkpoint and 1 FPS input.
On supported CUDA inputs, `BioCache-Quadra-LIF` defaults to the accelerated `triton_quadra_lif` encoder.
The evaluator logs the selected encoder. Use an `--adapter_config` JSON file with
`{"encoder": "quadra_lif"}` to reproduce eager runs.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ~/.conda/envs/biocache/bin/python src/eval.py \
  --model_name BioCache-Quadra-LIF --benchmark_name StreamingOpenStreamText \
  --limit_questions 2 --output_file outputs/streamingbench-smoke/online/BioCache-Quadra-LIF.json
```

`--biocache_root` defaults to the `BioCache-fourier-quadra-kv-LIF` checkout next to `Benchmark-for-BioCache`.
Quadra-LIF defaults to 64-token blocks, four coefficients each for K and V per head, pre-RoPE
visual keys, FP16 coefficient states, and all-block retrieval. Its `--adapter_config` accepts
`max_pixels` and `FourierConfig` fields, for example `{"keep_k": 4, "keep_v": 4, "spectral_budget_bytes": 314572800}`.

Use `--model_name Qwen2.5-VL-NativeKV` on the same question manifest for a paired
comparison with the model's original, uncompressed KV cache stored in CPU memory.

The original scorer accepts the output JSON from either track. Run the following from the
benchmark root to keep the score files beside the predictions.

```bash
cd outputs/real
python ../../src/data/count.py --task real --model DSCache --src DSCache.json
```

## 🔬 Experimental Results

### Performance of Various MLLMs on StreamingBench
- 60 seconds of context preceding the query time (Main)
<div align="center">
  <img src="./figs/result_2.png" width="80%" alt="Task Taxonomy">
</div>

- All Context (+ Long Context)
<div align="center">
  <img src="./figs/result_1.png" width="80%" alt="Task Taxonomy">
</div>



- Comparison of Main Experiment vs. 60 Seconds of Video Context
- <div align="center">
  <img src="./figs/heatmap.png" width="80%" alt="Task Taxonomy">
</div>

### Performance of Different MLLMs on the Proactive Output Task
*"≤ xs" means that the answer is considered correct if the actual output time is within x seconds of the ground truth.*
<div align="center">
  <img src="./figs/po.png" width="80%" alt="Task Taxonomy">
</div>


## 📝 Citation
```bibtex
@article{lin2024streaming,
  title={StreamingBench: Assessing the Gap for MLLMs to Achieve Streaming Video Understanding},
  author={Junming Lin and Zheng Fang and Chi Chen and Zihao Wan and Fuwen Luo and Peng Li and Yang Liu and Maosong Sun},
  journal={arXiv preprint arXiv:2411.03628},
  year={2024}
}
```
