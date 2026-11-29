"""Two small SVG charts for the README, drawn from results/exit_signal.json. No plotting
library needed; colors read on both GitHub light and dark backgrounds."""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
INK, MUTED, GRID = "#8b949e", "#8b949e", "#8b949e55"
COL = {"Base rate": "#8b949e", "Industry rate": "#8b949e", "Clean model": "#2a78d6", "Leaky model": "#eb6834"}
FONT = 'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif"'


def auc_chart(r) -> str:
    rows = r["main"]["rows"]
    W, ml, mr, rh, top = 640, 170, 70, 34, 30
    H = top + rh * len(rows) + 34
    x = lambda v: ml + (v - 0.45) / (0.70 - 0.45) * (W - ml - mr)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" {FONT} font-size="13">',
         f'<text x="{ml}" y="16" fill="{INK}" font-weight="600">AUC on 2015-2018 cohorts, 95% bootstrap interval</text>']
    for v in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
        s.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top}" y2="{H - 26}" stroke="{GRID}" stroke-dasharray="2 3"/>')
        s.append(f'<text x="{x(v):.1f}" y="{H - 10}" fill="{MUTED}" text-anchor="middle" font-size="11">{v:.2f}</text>')
    for i, row in enumerate(rows):
        y = top + rh * i + rh / 2
        c = COL[row["model"]]
        s.append(f'<text x="{ml - 12}" y="{y + 4}" fill="{INK}" text-anchor="end">{row["model"]}</text>')
        lo, hi = row["auc_95"]
        s.append(f'<line x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="2.5" stroke-linecap="round"/>')
        s.append(f'<circle cx="{x(row["auc"]):.1f}" cy="{y}" r="5.5" fill="{c}"/>')
        s.append(f'<text x="{x(hi) + 10:.1f}" y="{y + 4}" fill="{INK}" font-size="12">{row["auc"]:.3f}</text>')
    s.append("</svg>")
    return "\n".join(s)


def calibration_chart(r) -> str:
    cal = r["main"]["calibration"]
    W, H, ml, mb, mt = 640, 260, 50, 40, 30
    x = lambda q: ml + (q - 0.5) / 5 * (W - ml - 20)
    y = lambda v: mt + (1 - v / 0.6) * (H - mt - mb)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" {FONT} font-size="13">',
         f'<text x="{ml}" y="16" fill="{INK}" font-weight="600">Clean model by score quintile: predicted vs actual exit rate</text>']
    for v in (0, 0.2, 0.4, 0.6):
        s.append(f'<line x1="{ml}" x2="{W - 20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-dasharray="2 3"/>')
        s.append(f'<text x="{ml - 8}" y="{y(v) + 4:.1f}" fill="{MUTED}" text-anchor="end" font-size="11">{v:.0%}</text>')
    for c in cal:
        q = c["quintile"]
        s.append(f'<line x1="{x(q):.1f}" x2="{x(q):.1f}" y1="{y(c["predicted"]):.1f}" y2="{y(c["actual"]):.1f}" stroke="{GRID}" stroke-width="2"/>')
        s.append(f'<circle cx="{x(q):.1f}" cy="{y(c["predicted"]):.1f}" r="6" fill="#eb6834"/>')
        s.append(f'<circle cx="{x(q):.1f}" cy="{y(c["actual"]):.1f}" r="6" fill="#2a78d6"/>')
        s.append(f'<text x="{x(q):.1f}" y="{H - 12}" fill="{MUTED}" text-anchor="middle" font-size="11">Q{q}</text>')
    lx = W - 230
    s.append(f'<circle cx="{lx}" cy="40" r="5" fill="#eb6834"/><text x="{lx + 10}" y="44" fill="{INK}" font-size="12">predicted</text>')
    s.append(f'<circle cx="{lx + 90}" cy="40" r="5" fill="#2a78d6"/><text x="{lx + 100}" y="44" fill="{INK}" font-size="12">actual</text>')
    s.append("</svg>")
    return "\n".join(s)


def main():
    r = json.load(open(RES / "exit_signal.json"))
    (RES / "auc.svg").write_text(auc_chart(r))
    (RES / "calibration.svg").write_text(calibration_chart(r))
    print("wrote results/auc.svg, results/calibration.svg")


if __name__ == "__main__":
    main()
