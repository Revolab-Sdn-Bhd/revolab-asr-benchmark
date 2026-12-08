#!/usr/bin/env python3
"""
Draw the README leaderboard bar chart (WER per model) as an SVG.

Reads results/public/leaderboard.csv and plots every model that also has a
manifest in results/public/, so the chart always matches the README table.
No third-party dependencies.

Usage:
    python scripts/summarize_results.py --results-dir results/public --csv results/public/leaderboard.csv
    python scripts/plot_leaderboard.py            # writes results/public/leaderboard.svg

    # Private set (maintainers only: private manifests are not in this repo)
    python scripts/summarize_results.py --results-dir results/private --csv results/private/leaderboard.csv
    python scripts/plot_leaderboard.py --csv results/private/leaderboard.csv --results-dir results/private \
        --out results/leaderboard-private.svg \
        --title "Word error rate on Revolab/ASR-Benchmark-Private" \
        --subtitle "1,079 held-out Malaysian clips · lower is better"
"""

from __future__ import annotations

import argparse
import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Display name for each model id: company + model, as on the interactive leaderboard.
# Ids not listed here are shown as-is.
DISPLAY_NAMES = {
    "scribe_v2": "ElevenLabs Scribe v2",
    "scribe_v3": "ElevenLabs Scribe v3",
    "scribe_v2_realtime": "ElevenLabs Scribe v2 Realtime (streaming)",
    "scribe_v3_live": "ElevenLabs Scribe v3 Live (streaming)",
    "nova-3": "Deepgram Nova-3",
    "universal-2": "AssemblyAI Universal-2",
    "universal-3-5-pro": "AssemblyAI Universal 3.5 Pro",
    "openai/whisper-large-v3": "OpenAI Whisper large-v3",
    "Qwen/Qwen3-ASR-1.7B": "Alibaba Qwen3-ASR 1.7B",
    "Qwen/Qwen3-ASR-0.6B": "Alibaba Qwen3-ASR 0.6B",
    "qwen-audio-3.0-asr-flash": "Alibaba Qwen Audio 3.0 ASR Flash",
    "gemini-2.5-pro": "Google Gemini 2.5 Pro",
    "gemini-2.5-flash": "Google Gemini 2.5 Flash",
    "gemini-3.5-transcribe": "Google Gemini 3.5 Transcribe",
    "gemini-3.6-flash": "Google Gemini 3.6 Flash",
    "gemini-3.8-flash": "Google Gemini 3.8 Flash",
    "transcribe-1-pro": "Fish Audio Transcribe 1 Pro",
    "inworld/inworld-stt-1": "Inworld STT-1",
    "aisyah-1.0-pro": "Revolab Aisyah 1.0 Pro",
    "aisyah-1.0-flash": "Revolab Aisyah 1.0 Flash",
    "ilmu-asr-v4.2": "YTL ILMU ASR v4.2",
    "scicom-tiny-malaysian-stt-transducer": "Scicom Tiny Malaysian STT Transducer",
}

ROW_H, BAR_H = 26, 16
LABEL_W, CHART_W, PAD = 320, 420, 20
COLOR = "#3b6fd4"


def load_rows(csv_path: Path, manifest_dir: Path) -> list[tuple[str, float]]:
    with_manifest = {
        json.loads(f.open().readline())["model_id"] for f in manifest_dir.glob("*.jsonl")
    }
    rows = [
        (r["model_id"], float(r["overall_wer"]))
        for r in csv.DictReader(csv_path.open())
        if r["model_id"] in with_manifest
    ]
    return sorted(rows, key=lambda r: r[1])


def render(rows: list[tuple[str, float]], title: str, subtitle: str) -> str:
    top = 56
    height = top + ROW_H * len(rows) + 44
    width = LABEL_W + CHART_W + 70
    max_wer = max(w for _, w in rows)
    scale_max = (int(max_wer // 5) + 1) * 5  # round the axis up to a multiple of 5
    x0 = LABEL_W

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{PAD}" y="26" font-size="16" font-weight="600" fill="#1f2328">{escape(title)}</text>',
        f'<text x="{PAD}" y="44" font-size="12" fill="#59636e">{escape(subtitle)}</text>',
    ]
    # Vertical grid lines every 5 points
    for tick in range(0, scale_max + 1, 5):
        x = x0 + CHART_W * tick / scale_max
        out.append(f'<line x1="{x:.1f}" y1="{top - 4}" x2="{x:.1f}" y2="{top + ROW_H * len(rows)}" '
                   f'stroke="#d1d9e0" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{top + ROW_H * len(rows) + 18}" font-size="11" '
                   f'fill="#59636e" text-anchor="middle">{tick}%</text>')

    for i, (model, wer) in enumerate(rows):
        y = top + i * ROW_H
        label = DISPLAY_NAMES.get(model, model)
        bar_w = CHART_W * wer / scale_max
        out.append(f'<text x="{x0 - 10}" y="{y + BAR_H - 3}" font-size="12.5" fill="#1f2328" '
                   f'text-anchor="end">{i + 1}. {escape(label)}</text>')
        out.append(f'<rect x="{x0}" y="{y}" width="{bar_w:.1f}" height="{BAR_H}" rx="2" fill="{COLOR}"/>')
        out.append(f'<text x="{x0 + bar_w + 6:.1f}" y="{y + BAR_H - 3}" font-size="12" '
                   f'fill="#1f2328">{wer:.2f}%</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=ROOT / "results/public/leaderboard.csv", type=Path)
    p.add_argument("--results-dir", default=ROOT / "results/public", type=Path)
    p.add_argument("--out", default=ROOT / "results/public/leaderboard.svg", type=Path)
    p.add_argument("--title", default="Word error rate on Revolab/ASR-Benchmark-Public")
    p.add_argument("--subtitle", default="820 Malaysian clips · lower is better")
    args = p.parse_args()

    rows = load_rows(args.csv, args.results_dir)
    args.out.write_text(render(rows, args.title, args.subtitle))
    print(f"Wrote {args.out} ({len(rows)} models)")


if __name__ == "__main__":
    main()
