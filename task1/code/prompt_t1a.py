"""Paper-aligned RFBench prompt templates; no service client code."""

from __future__ import annotations

import json



SYSTEM_PROMPT = 'You generate RF/microstrip-inspired layout primitives for benchmark inference.\nReturn only primitive lines. Do not include SVG wrappers, Markdown fences, explanations, comments, or extra text.'

TASK1_USER_PROMPT = 'Task: Generate one RF/microstrip-inspired layout from the target RF/S-parameter specification below.\n\nThe specification is a structured RF/S-parameter analysis JSON. It may include\nresponse type, key transmission extrema, passband summaries, frequency windows,\nsparse S-parameter sample points, and grouped point sets. Use it as the target\nresponse signature for the layout.\n\nOutput format:\n- Return primitive lines only, one element per line.\n- Do not return a complete <svg> wrapper.\n- Use rect primitives for transmission-line or metal regions:\n  rect x="..." y="..." width="..." height="..."\n- Use circle primitives for port markers:\n  circle id="port1" cx="..." cy="..." r="..."\n  circle id="port2" cx="..." cy="..." r="..."\n- You may include one canvas/background rect as the first line.\n- Do not include fill, stroke, class, style, or transform attributes.\n- Choose the canvas, port positions, and trace geometry according to the target RF/S-parameter specification.\n- Keep the layout concise, but avoid returning the same generic through-line for different RF/S-parameter specifications; meaningfully different RF signatures should generally produce different primitive arrangements.\n- Prefer simple axis-aligned rect geometry and grid-like coordinates when appropriate.\n\nTarget RF/S-parameter specification:\n{spec}\n'

def build_prompt(spec: str) -> str:
    return TASK1_USER_PROMPT.format(spec=spec.strip())
