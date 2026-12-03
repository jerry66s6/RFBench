"""Paper-aligned RFBench prompt templates; no service client code."""

from __future__ import annotations

import json



SYSTEM_PROMPT = 'You convert RF/microstrip layout primitive text into binary geometry tokens.\nReturn only the binary token grid. Do not include explanations, Markdown fences, spaces, row numbers, or labels.'

USER_PROMPT = 'Task: Convert the RF/microstrip rect/circle primitive layout into a binary geometry token.\n\nOutput requirements:\n- Return exactly {rows} rows.\n- Each row must contain exactly {cols} characters.\n- Use only 0 and 1.\n- 1 means the token cell is occupied by non-background layout geometry.\n- 0 means empty space or background.\n- Ignore the background/canvas.\n- Do not mark port markers as occupied cells.\n\nPrimitive input interpretation:\n- Rect primitives define the layout geometry.\n- Circle primitives are port markers only.\n- Ignore any first large rect that represents only the background canvas.\n- The default 16x16 grid uses 1.25-unit cells.\n- Columns go left to right from x=-10, -8.75, ..., 8.75.\n- Rows go top to bottom from y=8.75, 7.5, ..., -10.\n- A rect marks every grid cell covered by its x/y/width/height span.\n- Port-feed rects outside the grid that touch x=-10 or x=10 should mark the left or right edge cell at that row.\n\nPrimitive geometry input:\n{primitives}\n'

def build_prompt(primitives: str, rows: int, cols: int) -> str:
    return USER_PROMPT.format(primitives=primitives.strip(), rows=rows, cols=cols)
