"""Paper-aligned RFBench prompt templates; no service client code."""

from __future__ import annotations

import json



SYSTEM_PROMPT = 'You convert RF/microstrip layout images into binary geometry tokens.\nReturn only the binary token grid. Do not include explanations, Markdown fences, spaces, row numbers, or labels.'

IMAGE_PROMPT = 'Task: Convert the RF/microstrip layout image into a binary geometry token.\n\nOutput requirements:\n- Return exactly {rows} rows.\n- Each row must contain exactly {cols} characters.\n- Use only 0 and 1.\n- 1 means the token cell is occupied by non-background layout geometry.\n- 0 means empty space or background.\n- Ignore the background/canvas.\n- Do not mark port markers as occupied cells.\n\nImage input interpretation:\n- Use the visible non-background layout geometry in the image.\n- Ignore the white/background canvas.\n- Do not mark circle port markers as occupied cells.\n'

def build_image_prompt(rows: int, cols: int) -> str:
    return IMAGE_PROMPT.format(rows=rows, cols=cols)
