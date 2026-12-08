#!/usr/bin/env python3
"""
Draw the README leaderboard bar chart (WER per model) as an SVG.

Reads results/public/leaderboard.csv and plots every model that also has a
manifest in results/public/, so the chart always matches the README table.
No third-party dependencies.

Usage:
    python scripts/summarize_results.py --results-dir results/public --csv results/public/leaderboard.csv
    python scripts/plot_leaderboard.py            # writes results/public/leaderboard.svg
"""

from __future__ import annotations

import argparse
import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Provider shown after the model id, as in the README table.
PROVIDERS = {
    "scribe_v2": "ElevenLabs", "scribe_v3": "ElevenLabs",
    "scribe_v2_realtime": "ElevenLabs, streaming", "scribe_v3_live": "ElevenLabs, streaming",
    "aisyah-1.0-pro": "Revolab", "aisyah-1.0-flash": "Revolab",
    "transcribe-1-pro": "Fish Audio", "universal-2": "AssemblyAI", "universal-3-5-pro": "AssemblyAI",
    "inworld/inworld-stt-1": "Inworld", "nova-3": "Deepgram",
}

ROW_H, BAR_H = 26, 16
LABEL_W, CHART_W, PAD = 300, 420, 20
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


def render(rows: list[tuple[str, float]]) -> str:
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
        f'<text x="{PAD}" y="26" font-size="16" font-weight="600" fill="#1f2328">'
        f'Word error rate on Revolab/ASR-Benchmark-Public</text>',
        f'<text x="{PAD}" y="44" font-size="12" fill="#59636e">'
        f'820 Malaysian clips · lower is better</text>',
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
        label = model + (f" ({PROVIDERS[model]})" if model in PROVIDERS else "")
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
    args = p.parse_args()

    rows = load_rows(args.csv, args.results_dir)
    args.out.write_text(render(rows))
    print(f"Wrote {args.out} ({len(rows)} models)")


if __name__ == "__main__":
    main()
