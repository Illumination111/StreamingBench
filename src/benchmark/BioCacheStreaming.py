"""Evaluate visual QA with timestamped frames pulled from the original videos."""

import json
import math
import re
import tempfile
from contextlib import closing
from itertools import islice
from pathlib import Path


def load_questions(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def resolve_video(name, data_file, data_root):
    path = Path(name)
    candidates = [data_file.parent / path, path]
    match = re.fullmatch(r"(sample_\d+)_real\.mp4", path.name)
    if match:
        candidates.append(data_root / "real" / match[1] / "video.mp4")
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size:
            return candidate.resolve()
    raise FileNotFoundError(f"{name} ({', '.join(map(str, candidates))})")


def prepare(data, data_file, data_root, limit):
    """Resolve every selected video before loading weights."""
    paths = {}
    missing = {}
    groups = []
    remaining = limit
    for subset in data:
        questions = subset["questions"][:remaining]
        if not questions:
            continue
        for question in questions:
            question_time(question)
        name = subset["video_path"]
        if name not in paths and name not in missing:
            try:
                paths[name] = resolve_video(name, data_file, data_root)
            except FileNotFoundError as exc:
                missing[name] = str(exc)
        if name in paths:
            groups.append((paths[name], questions))
        if remaining is not None:
            remaining -= len(questions)
            if remaining == 0:
                break
    if missing:
        first = next(iter(missing.values()))
        raise FileNotFoundError(f"{len(missing)} video path(s) unresolved. First missing: {first}")
    if not groups:
        raise ValueError("The input contains no questions")
    return groups


def video_frames(path, start, fps):
    """Sample by presentation timestamp, with the sampling grid anchored at start."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        if start:
            container.seek(origin + int(start / stream.time_base), stream=stream, backward=True)
        sample_index = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            timestamp = float((frame.pts - origin) * stream.time_base)
            if timestamp < start + sample_index / fps:
                continue
            yield timestamp, frame
            sample_index = max(sample_index, math.floor((timestamp - start) * fps)) + 1


class FrameCursor:
    def __init__(self, frames):
        self.frames = frames
        self.next_frame = next(frames, None)
        self.count = 0

    def before(self, end):
        while self.next_frame is not None and self.next_frame[0] < end:
            timestamp, frame = self.next_frame
            self.count += 1
            yield timestamp, frame.to_image()
            self.next_frame = next(self.frames, None)


def question_time(question):
    stamp = question["time_stamp"]
    if stamp == "00:12450":
        # Both manifests have this typo in sample_132, in the 12:00–13:00 interval.
        stamp = "00:12:45"
    if not re.fullmatch(r"(?:\d+:)?[0-5]?\d:[0-5]?\d(?:\.\d+)?", stamp):
        raise ValueError(f"Invalid StreamingBench question timestamp: {stamp}")
    parts = reversed(stamp.split(":"))
    return sum(float(part) * 60 ** i for i, part in enumerate(parts))


def answer_question(model, cursor, question, timestamp):
    from benchmark.StreamingBench import PROMPT_TEMPLATE, PROMPT_TEMPLATE_WITHOUT_OPTIONS

    frames = cursor.before(timestamp)
    while batch := list(islice(frames, 8)):
        model.push_frames(batch, visible_until=timestamp)
    if cursor.count == 0:
        raise ValueError(f"No video frames in the context ending at {timestamp:g}s")
    options = question.get("options")
    text = question["question"]
    if options:
        choices = options if options[0].startswith("A.") else [
            f"{letter}. {option}" for letter, option in zip("ABCD", options, strict=True)
        ]
        prompt = PROMPT_TEMPLATE.format(text, *choices) + "\n\nThe best option is:"
    else:
        prompt = PROMPT_TEMPLATE_WITHOUT_OPTIONS.format(text) + "\n\nAnswer:"
    raw = model.answer({"question": text, "prompt": prompt, "query_time": timestamp, "options": options})
    if options:
        match = re.match(r"^\s*(?:\*\*|\()?([A-D])\b", raw, re.IGNORECASE)
        return (match[1].upper() if match else "?"), raw
    return raw.strip() or "?", raw


def save_output(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        pending = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def restore(path, data, model_name):
    previous = load_questions(path)
    if len(previous) != len(data):
        raise ValueError("Resume output does not match the input dataset")
    for old_group, group in zip(previous, data):
        for key in old_group.keys() | group.keys():
            if key != "questions" and old_group.get(key) != group.get(key):
                raise ValueError("Resume output does not match the input dataset")
        if len(old_group["questions"]) != len(group["questions"]):
            raise ValueError("Resume output does not match the input dataset")
        for old, question in zip(old_group["questions"], group["questions"]):
            raw_key = f"{model_name}_raw"
            predictions = {model_name, raw_key}
            if {k: v for k, v in old.items() if k not in predictions} != {
                k: v for k, v in question.items() if k not in predictions
            }:
                raise ValueError("Resume output does not match the input dataset")
            question.update({k: old[k] for k in predictions if k in old})


def run(args, parser):
    from model.biocache import load_streaming_model

    online = args.benchmark_name == "StreamingOpenStreamText"
    if online and args.context_time > 0:
        parser.error("StreamingOpenStreamText uses all frames observed so far. Use --context_time -1.")
    if args.frame_fps <= 0 or not math.isfinite(args.frame_fps):
        parser.error("--frame_fps must be positive and finite")
    if args.limit_questions is not None and args.limit_questions < 1:
        parser.error("--limit_questions must be positive")
    data = load_questions(args.data_file)
    groups = prepare(data, args.data_file, args.data_root, args.limit_questions)
    count = sum(len(questions) for _, questions in groups)
    print(f"{count} questions across {len({path for path, _ in groups})} videos")
    if args.check_data:
        return
    if args.output_file is None:
        parser.error("--output_file is required for evaluation")
    if args.output_file.resolve() == args.data_file.resolve():
        parser.error("Use an output file distinct from the question manifest")
    if args.output_file.exists():
        if not args.resume:
            parser.error("Output already exists. Use --resume or choose a new output file.")
        restore(args.output_file, data, args.model_name)

    from tqdm import tqdm

    name = args.model_name
    pending = [(path, [q for q in questions if not q.get(name)]) for path, questions in groups]
    if all(not questions for _, questions in pending):
        return

    model = load_streaming_model(args)
    try:
        with tqdm(total=count, initial=count - sum(len(q) for _, q in pending), unit="question") as progress:
            for path, questions in pending:
                sessions = [sorted(questions, key=question_time)] if online else [[q] for q in questions]
                for session in sessions:
                    if not session:
                        continue
                    start = 0
                    if args.context_time > 0:
                        start = max(0, question_time(session[0]) - args.context_time)
                    model.open_stream(path.stem)
                    try:
                        with closing(video_frames(path, start, args.frame_fps)) as frames:
                            cursor = FrameCursor(frames)
                            for question in session:
                                question[name], question[f"{name}_raw"] = answer_question(
                                    model, cursor, question, question_time(question)
                                )
                                save_output(args.output_file, data)
                                progress.update()
                    finally:
                        model.close_stream()
    finally:
        model.dispose()
