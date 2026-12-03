"""Paper-aligned RFBench prompt templates; no service client code."""

from __future__ import annotations

import json



SYSTEM_PROMPT = 'You generate RF/microstrip-inspired layout primitives for benchmark inference.\nReturn only primitive lines. Do not include SVG wrappers, Markdown fences, explanations, comments, or extra text.'

CATEGORY_REQUIREMENTS = {'edge_connected_random': 'The layout is an edge-connected random design: metal regions form a feed-to-feed connected random-walk-like structure with random fill or noise-like texture.', 'microstrip_primitives': 'The layout is built from microstrip-inspired primitives: it has a clear RF-style center trace and may include intentional stub or resonator-like features.', 'rot180': 'The layout must have 180-degree rotational symmetry about (0, 0). For every rect at (x, y) with width w and height h, there must be a corresponding rect at (-x - w, -y - h) with the same width and height.', 'symmetric_lr': 'The layout must be left-right (mirror) symmetric about x=0. For every rect at (x, y) with width w and height h, there must be a corresponding rect at (-x - w, y) with the same width and height.', 'symmetric_tb': 'The layout must be top-bottom (mirror) symmetric about y=0. For every rect at (x, y) with width w and height h, there must be a corresponding rect at (x, -y - h) with the same width and height.'}

T1B_USER_PROMPT = 'Task: Generate one RF/microstrip-inspired layout from the target RF/S-parameter specification below.\n\nThe specification is a structured RF/S-parameter analysis JSON. It may include\nresponse type, key transmission extrema, passband summaries, frequency windows,\nsparse S-parameter sample points, and grouped point sets. Use it as the target\nresponse signature for the layout.\n\nOutput format:\n- Return primitive lines only, one element per line.\n- Do not return a complete <svg> wrapper.\n- Use rect primitives for transmission-line or metal regions:\n  rect x="..." y="..." width="..." height="..."\n- Use circle primitives for port markers:\n  circle id="port1" cx="..." cy="..." r="..."\n  circle id="port2" cx="..." cy="..." r="..."\n- You may include one canvas/background rect as the first line.\n- Do not include fill, stroke, class, style, or transform attributes.\n- Choose the canvas, port positions, and trace geometry according to the target RF/S-parameter specification.\n- Keep the layout concise, but avoid returning the same generic through-line for different RF/S-parameter specifications; meaningfully different RF signatures should generally produce different primitive arrangements.\n- Prefer simple axis-aligned rect geometry and grid-like coordinates when appropriate.\n\nRequired category:\n{category}\n\nCategory requirement:\n{category_requirement}\n\nTarget RF/S-parameter specification:\n{spec}\n'

def build_prompt(spec: str, category: str, category_requirement: str) -> str:
    return T1B_USER_PROMPT.format(spec=spec.strip(), category=category.strip(), category_requirement=category_requirement.strip())
