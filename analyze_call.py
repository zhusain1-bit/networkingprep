#!/usr/bin/env python3
"""
analyze_call.py — Networking Call Analyzer

Transcribes an audio recording locally with Whisper, extracts acoustic metrics
with librosa, and sends everything to a local Ollama model in a single call for
AI-powered coaching feedback. Zero API cost.

Usage:
    python analyze_call.py recording.mp3
    python analyze_call.py recording.mp3 --model llama3.2 --whisper base
    python analyze_call.py recording.mp3 --output my_report.md
"""

import argparse
import pathlib
import re
import sys
import shutil
from datetime import datetime, timedelta

SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
FILLER_WORDS = [
    "you know",
    "sort of",
    "kind of",
    "i mean",
    "um",
    "uh",
    "like",
    "basically",
    "literally",
    "honestly",
    "actually",
    "right",
    "so",
]
MIN_DURATION_SECONDS = 5
NOTABLE_MOMENTS_CAP = 20
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TIMEOUT = 300
PROMPTS_FILE = pathlib.Path(__file__).parent / "prompts" / "analysis_prompt.txt"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a networking call recording and get AI coaching feedback."
    )
    parser.add_argument("audio_file", help="Path to the audio file to analyze")
    parser.add_argument(
        "--model",
        default="llama3.2",
        help="Ollama model name (default: llama3.2)",
    )
    parser.add_argument(
        "--whisper",
        default="base",
        help="Whisper model size: tiny, base, small, medium, large (default: base)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override the output report file path",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_audio_file(path: str) -> pathlib.Path:
    p = pathlib.Path(path).resolve()
    if not p.exists():
        _fatal(f"File not found: {path}. Check the path and try again.")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        exts = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        _fatal(f"Unsupported format '{p.suffix}'. Supported: {exts}")
    return p


# ---------------------------------------------------------------------------
# Audio metrics (librosa)
# ---------------------------------------------------------------------------

def extract_audio_metrics(path: pathlib.Path) -> dict:
    try:
        import librosa
        import numpy as np
    except ImportError:
        _fatal("librosa is not installed. Run: pip install -r requirements.txt")

    _progress("Loading audio and extracting metrics...")
    try:
        y, sr = librosa.load(str(path), sr=None, mono=True)
    except Exception as e:
        _fatal(f"Could not load audio file: {e}")

    duration = librosa.get_duration(y=y, sr=sr)
    if duration < MIN_DURATION_SECONDS:
        _fatal(f"Recording is only {duration:.1f}s long. Minimum is {MIN_DURATION_SECONDS} seconds.")

    # Pauses: detect silent frames using RMS energy
    frame_length = int(sr * 0.02)   # 20ms frames
    hop_length = frame_length // 2
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    silence_threshold = np.percentile(rms, 20)  # bottom 20% energy = silence
    silent_frames = rms < silence_threshold
    frame_duration = hop_length / sr

    pause_count = 0
    pause_durations = []
    in_pause = False
    pause_start = 0

    for i, is_silent in enumerate(silent_frames):
        if is_silent and not in_pause:
            in_pause = True
            pause_start = i
        elif not is_silent and in_pause:
            in_pause = False
            pause_len = (i - pause_start) * frame_duration
            if pause_len >= 0.5:
                pause_count += 1
                pause_durations.append(pause_len)

    avg_pause_duration = float(np.mean(pause_durations)) if pause_durations else 0.0

    # Volume variance: std dev of RMS energy, normalized to 0-1
    rms_norm = rms / (rms.max() + 1e-9)
    volume_variance = float(np.std(rms_norm))

    # Pitch (fundamental frequency) via pyin
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else f0
        voiced_f0 = voiced_f0[~np.isnan(voiced_f0)] if voiced_f0 is not None else np.array([])
        pitch_variance = float(np.std(voiced_f0)) if len(voiced_f0) > 0 else 0.0
        pitch_mean_hz = float(np.mean(voiced_f0)) if len(voiced_f0) > 0 else 0.0
    except Exception:
        pitch_variance = 0.0
        pitch_mean_hz = 0.0

    return {
        "duration_seconds": duration,
        "speaking_rate_wpm": 0.0,   # patched after transcription
        "pause_count": pause_count,
        "avg_pause_duration": avg_pause_duration,
        "volume_variance": volume_variance,
        "pitch_variance": pitch_variance,
        "pitch_mean_hz": pitch_mean_hz,
    }


# ---------------------------------------------------------------------------
# Transcription (Whisper)
# ---------------------------------------------------------------------------

def transcribe_audio(path: pathlib.Path, whisper_model: str = "base") -> dict:
    if shutil.which("ffmpeg") is None:
        _fatal(
            "ffmpeg is required but not found on PATH.\n"
            "  macOS:  brew install ffmpeg\n"
            "  Linux:  apt install ffmpeg"
        )

    try:
        import whisper
    except ImportError:
        _fatal("openai-whisper is not installed. Run: pip install -r requirements.txt")

    _progress(f"[2/4] Loading Whisper model '{whisper_model}' (downloads on first run)...")
    try:
        model = whisper.load_model(whisper_model)
    except Exception as e:
        _fatal(
            f"Could not load Whisper model '{whisper_model}': {e}\n"
            "Check your internet connection for first-time model download."
        )

    _progress("[2/4] Transcribing audio (this may take a while)...")
    try:
        result = model.transcribe(str(path), word_timestamps=True)
    except Exception as e:
        _fatal(f"Transcription failed: {e}")

    full_text = result.get("text", "").strip()
    segments = result.get("segments", [])
    word_count = len(full_text.split()) if full_text else 0

    return {
        "full_text": full_text,
        "segments": segments,
        "language": result.get("language", "unknown"),
        "word_count": word_count,
    }


# ---------------------------------------------------------------------------
# Speaking rate
# ---------------------------------------------------------------------------

def compute_speaking_rate(word_count: int, duration_seconds: float) -> float:
    if duration_seconds <= 0:
        return 0.0
    return round((word_count / duration_seconds) * 60, 1)


# ---------------------------------------------------------------------------
# Filler words
# ---------------------------------------------------------------------------

def count_filler_words(full_text: str) -> dict:
    text_lower = full_text.lower()
    word_count = len(full_text.split())
    counts = {}

    # Sort by length descending so multi-word fillers match before single words
    for filler in sorted(FILLER_WORDS, key=len, reverse=True):
        pattern = r"\b" + re.escape(filler) + r"\b"
        matches = re.findall(pattern, text_lower)
        counts[filler] = len(matches)

    total = sum(counts.values())
    rate = round((total / word_count * 100), 1) if word_count > 0 else 0.0
    return {"counts": counts, "total_fillers": total, "filler_rate": rate}


# ---------------------------------------------------------------------------
# Notable filler moments (word-level timestamps)
# ---------------------------------------------------------------------------

def extract_notable_moments(segments: list) -> list:
    moments = []
    filler_set = set(FILLER_WORDS)

    for segment in segments:
        words = segment.get("words", [])
        for word_info in words:
            word = word_info.get("word", "").strip().lower().strip(".,!?;:'\"")
            start = word_info.get("start", 0.0)

            # Check single words
            if word in filler_set:
                moments.append({
                    "timestamp_str": format_timestamp(start),
                    "word": word,
                })
                if len(moments) >= NOTABLE_MOMENTS_CAP:
                    return moments

    # Also check two-word combinations ("you know", "sort of", etc.)
    multi_fillers = [f for f in FILLER_WORDS if " " in f]
    for segment in segments:
        words = segment.get("words", [])
        for i in range(len(words) - 1):
            w1 = words[i].get("word", "").strip().lower().strip(".,!?;:'\"")
            w2 = words[i + 1].get("word", "").strip().lower().strip(".,!?;:'\"")
            bigram = f"{w1} {w2}"
            if bigram in multi_fillers:
                start = words[i].get("start", 0.0)
                moments.append({
                    "timestamp_str": format_timestamp(start),
                    "word": bigram,
                })
                if len(moments) >= NOTABLE_MOMENTS_CAP:
                    return moments

    return moments


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_ollama_prompt(
    transcript: dict,
    audio_metrics: dict,
    filler_data: dict,
) -> str:
    duration_str = str(timedelta(seconds=int(audio_metrics["duration_seconds"])))[2:]  # MM:SS or H:MM:SS
    if audio_metrics["duration_seconds"] >= 3600:
        duration_str = str(timedelta(seconds=int(audio_metrics["duration_seconds"])))

    filler_breakdown_lines = "\n".join(
        f"  {word}: {count}"
        for word, count in sorted(filler_data["counts"].items(), key=lambda x: -x[1])
        if count > 0
    ) or "  (none detected)"

    notable = extract_notable_moments(transcript["segments"])
    if notable:
        notable_moments_lines = "\n".join(
            f"  [{m['timestamp_str']}] \"{m['word']}\""
            for m in notable
        )
    else:
        notable_moments_lines = "  (none detected)"

    template_vars = {
        "duration_str": duration_str,
        "language": transcript["language"],
        "word_count": transcript["word_count"],
        "speaking_rate_wpm": audio_metrics["speaking_rate_wpm"],
        "pause_count": audio_metrics["pause_count"],
        "avg_pause_duration": f"{audio_metrics['avg_pause_duration']:.2f}",
        "volume_variance": f"{audio_metrics['volume_variance']:.3f}",
        "pitch_variance": f"{audio_metrics['pitch_variance']:.1f}",
        "pitch_mean_hz": f"{audio_metrics['pitch_mean_hz']:.1f}",
        "total_fillers": filler_data["total_fillers"],
        "filler_rate": filler_data["filler_rate"],
        "filler_breakdown_lines": filler_breakdown_lines,
        "notable_moments_lines": notable_moments_lines,
        "full_transcript": transcript["full_text"],
    }

    if PROMPTS_FILE.exists():
        template = PROMPTS_FILE.read_text(encoding="utf-8")
        try:
            return template.format_map(template_vars)
        except KeyError as e:
            _fatal(
                f"Unknown placeholder {e} in {PROMPTS_FILE}.\n"
                f"Valid placeholders: {', '.join('{' + k + '}' for k in template_vars)}"
            )
    else:
        # Inline default (identical to prompts/analysis_prompt.txt)
        return _default_prompt_template().format_map(template_vars)


def _default_prompt_template() -> str:
    return """\
You are an expert communication coach and professional networking strategist.
Your task is to analyze a recorded networking call and produce a structured,
actionable diagnosis. Be direct, specific, and cite exact quotes with timestamps.

=== CALL METADATA ===
Duration: {duration_str}
Detected Language: {language}
Word Count: {word_count}
Speaking Rate: {speaking_rate_wpm} words/minute
  (Ideal range: 120-160 wpm. Below 110 = too slow. Above 180 = too fast.)

=== AUDIO METRICS ===
Pause Count (>0.5s silences): {pause_count}
Average Pause Duration: {avg_pause_duration}s
Volume Variance (0-1 scale): {volume_variance}
  (Low <0.05 = monotone energy. High >0.3 = erratic.)
Pitch Variance: {pitch_variance} Hz
Pitch Mean: {pitch_mean_hz} Hz
  (Low pitch variance <20 Hz suggests monotone delivery.)

=== FILLER WORD COUNTS ===
Total fillers: {total_fillers} ({filler_rate} per 100 words)
Breakdown:
{filler_breakdown_lines}

=== NOTABLE FILLER MOMENTS (with timestamps) ===
{notable_moments_lines}

=== FULL TRANSCRIPT ===
{full_transcript}

=== YOUR ANALYSIS TASK ===

Produce a markdown report with EXACTLY these five sections, using these headers:

## Summary
2-3 sentence overall impression. State the single biggest strength and
single biggest weakness up front.

## Communication Style
Evaluate each dimension with a rating (Excellent / Good / Needs Work / Poor):
- **Filler Words**: Reference exact count and rate. Quote the worst offending sentence.
- **Tone & Energy**: Reference volume variance and pitch variance numbers.
  Describe what the listener likely experienced.
- **Pacing**: Reference wpm. Was it rushed, measured, or sluggish?
- **Clarity**: Were sentences complete? Did the speaker trail off or use vague language?
- **Confidence**: Based on hesitation patterns, filler density, and pitch drops.

## Networking Strategy
Evaluate with specific evidence from the transcript:
- **Question Quality**: Did the speaker ask open-ended, thoughtful questions?
  Quote one good question and one weak/missed opportunity.
- **Rapport Building**: Were there moments of genuine connection?
  Quote any personal acknowledgment or mirroring.
- **Conversation Structure**: Was there a clear opening, value exchange, and close/ask?
- **Pitch / Value Proposition**: Did the speaker clearly articulate who they are
  and what they want? Quote the moment they did (or note the absence).
- **Active Listening Signals**: Evidence of listening (referencing what the other
  person said) vs. monologuing.

## Specific Mistakes
List 3-7 concrete mistakes. For each:
- **Mistake N**: [Short label]
  - Timestamp: [MM:SS]
  - Quote: "[exact words from transcript]"
  - Why it hurts: [1 sentence]
  - Fix: [1 sentence, specific rewrite or tactic]

## Action Items
Numbered list of 5 prioritized, concrete next steps.
Each must be actionable within the next networking call.
Format: "**N. [Action]**: [One sentence explaining how to execute it]"

Do not add any sections beyond these five.
Do not use phrases like "Great job!" or generic praise.
Be a direct coach, not a cheerleader.
"""


# ---------------------------------------------------------------------------
# Ollama call
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, model: str = "llama3.2") -> str:
    try:
        import requests
    except ImportError:
        _fatal("requests is not installed. Run: pip install -r requirements.txt")

    _progress(f"[3/4] Sending transcript to Ollama model '{model}' (this may take several minutes)...")

    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT)
    except requests.exceptions.ConnectionError:
        _fatal(
            "Cannot reach Ollama at localhost:11434.\n"
            "Start it with: ollama serve\n"
            "Then pull your model: ollama pull " + model
        )
    except requests.exceptions.Timeout:
        _fatal(
            f"Ollama timed out after {OLLAMA_TIMEOUT}s.\n"
            "Try a smaller model with: --model llama3.2:1b"
        )

    if resp.status_code != 200:
        body = resp.text[:500]
        if "model" in body.lower() and ("not found" in body.lower() or "pull" in body.lower()):
            _fatal(f"Model '{model}' not found in Ollama. Pull it first: ollama pull {model}")
        _fatal(f"Ollama returned HTTP {resp.status_code}: {body}")

    try:
        data = resp.json()
        return data["response"]
    except Exception as e:
        _fatal(f"Could not parse Ollama response: {e}\nRaw: {resp.text[:500]}")


# ---------------------------------------------------------------------------
# Report saving
# ---------------------------------------------------------------------------

def save_report(
    llm_response: str,
    audio_metrics: dict,
    filler_data: dict,
    transcript: dict,
    audio_path: pathlib.Path,
    ollama_model: str,
    whisper_model: str,
    output_path: pathlib.Path | None = None,
) -> pathlib.Path:
    if output_path is None:
        reports_dir = pathlib.Path(__file__).parent / "reports"
        reports_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        output_path = reports_dir / f"{timestamp}_analysis.md"

    duration_str = str(timedelta(seconds=int(audio_metrics["duration_seconds"])))[2:]

    filler_table_rows = "\n".join(
        f"| {word} | {count} |"
        for word, count in sorted(filler_data["counts"].items(), key=lambda x: -x[1])
        if count > 0
    )
    if not filler_table_rows:
        filler_table_rows = "| (none) | 0 |"

    report = f"""# Networking Call Analysis

**File analyzed:** {audio_path.name}
**Analyzed on:** {datetime.now().strftime("%Y-%m-%d %H:%M")}
**Ollama model:** {ollama_model}
**Whisper model:** {whisper_model}

---

## Raw Metrics

| Metric | Value |
|--------|-------|
| Duration | {duration_str} |
| Word count | {transcript["word_count"]:,} |
| Speaking rate | {audio_metrics["speaking_rate_wpm"]} wpm |
| Total filler words | {filler_data["total_fillers"]} ({filler_data["filler_rate"]}/100w) |
| Pauses (>0.5s) | {audio_metrics["pause_count"]} |
| Avg pause duration | {audio_metrics["avg_pause_duration"]:.2f}s |
| Volume variance | {audio_metrics["volume_variance"]:.3f} |
| Pitch variance | {audio_metrics["pitch_variance"]:.1f} Hz |
| Pitch mean | {audio_metrics["pitch_mean_hz"]:.1f} Hz |

## Filler Word Breakdown

| Word | Count |
|------|-------|
{filler_table_rows}

---

{llm_response}

---

## Full Transcript

{transcript["full_text"]}
"""

    try:
        output_path.write_text(report, encoding="utf-8")
    except OSError as e:
        _fatal(f"Cannot write report to {output_path}: {e}")

    return output_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    minutes = total // 60
    secs = total % 60
    return f"{minutes:02d}:{secs:02d}"


def _progress(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _fatal(msg: str) -> None:
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    output_path = pathlib.Path(args.output).resolve() if args.output else None

    # Step 1: Validate
    audio_path = validate_audio_file(args.audio_file)
    _progress(f"[1/4] Analyzing: {audio_path.name}")

    # Step 2: Audio metrics
    audio_metrics = extract_audio_metrics(audio_path)

    # Step 3: Transcribe
    _progress("[2/4] Transcribing audio...")
    transcript = transcribe_audio(audio_path, args.whisper)

    # Patch speaking rate now that we have word count
    audio_metrics["speaking_rate_wpm"] = compute_speaking_rate(
        transcript["word_count"], audio_metrics["duration_seconds"]
    )

    # Step 4: Filler words
    filler_data = count_filler_words(transcript["full_text"])

    # Step 5: Build prompt and call Ollama
    prompt = build_ollama_prompt(transcript, audio_metrics, filler_data)
    llm_response = call_ollama(prompt, args.model)

    # Step 6: Save report
    _progress("[4/4] Saving report...")
    report_path = save_report(
        llm_response=llm_response,
        audio_metrics=audio_metrics,
        filler_data=filler_data,
        transcript=transcript,
        audio_path=audio_path,
        ollama_model=args.model,
        whisper_model=args.whisper,
        output_path=output_path,
    )

    print(str(report_path))
    _progress(f"\nDone! Report saved to: {report_path}")


if __name__ == "__main__":
    main()
