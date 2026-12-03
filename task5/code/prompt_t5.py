"""Paper-aligned Task 5 prompt without any hosted-service client."""

from __future__ import annotations


SYSTEM_PROMPT = """You judge and improve RF/microstrip-inspired layout primitives using measured or simulated S-parameter results and a target spec.
Return only JSON. Do not include Markdown fences, comments, or text outside JSON."""


USER_PROMPT = """Task: Decide whether the candidate layout needs improvement for the target RF/S-parameter specification. Only redesign it if improvement is needed.

Inputs:
- Current design: primitive geometry lines using rect elements for metal traces and circle elements for port markers.
- Current S-parameter result: measured, simulated, or predicted S-parameter text/JSON.
- Target RF/S-parameter specification: desired behavior.

Output requirements:
- Return one JSON object only.
- First decide whether the current design needs improvement.
- Use lowercase "yes" or "no" for needs_improvement.
- If needs_improvement is "no", set improved_design to [] and reasoning to "".
- If needs_improvement is "yes", provide an improved primitive design and a short reasoning string.
- Keep reasoning at {max_reasoning_words} words or fewer.
- Reasoning should explain why the proposed geometry helps satisfy the target RF/S-parameter spec.
- Keep the improved design in the same primitive format as the input.
- Keep the layout concise, but avoid returning the same generic through-line for different RF/S-parameter specifications; meaningfully different RF signatures should generally produce different primitive arrangements.
- Use rect primitives for transmission-line or metal regions:
  rect x="..." y="..." width="..." height="..."
- Use circle primitives for port markers:
  circle id="port1" cx="..." cy="..." r="..."
  circle id="port2" cx="..." cy="..." r="..."
- Do not include fill, stroke, class, style, or transform attributes.

JSON schema when no improvement is needed:
{{
  "needs_improvement": "no",
  "improved_design": [],
  "reasoning": ""
}}

JSON schema when improvement is needed:
{{
  "needs_improvement": "yes",
  "improved_design": [
    "rect x=\\"...\\" y=\\"...\\" width=\\"...\\" height=\\"...\\"",
    "circle id=\\"port1\\" cx=\\"...\\" cy=\\"...\\" r=\\"...\\""
  ],
  "reasoning": "brief explanation"
}}

Target RF/S-parameter specification:
{spec}

Current S-parameter result:
{sparameters}

Current design:
{design}
"""


def build_prompt(
    design: str,
    sparameters: str,
    spec: str,
    max_reasoning_words: int = 50,
) -> str:
    """Return the exact Task 5 user prompt."""

    return USER_PROMPT.format(
        design=str(design).strip(),
        sparameters=str(sparameters).strip(),
        spec=str(spec).strip(),
        max_reasoning_words=int(max_reasoning_words),
    )


def build_messages(
    design: str,
    sparameters: str,
    spec: str,
    max_reasoning_words: int = 50,
) -> list[dict[str, str]]:
    """Return the system/user message pair used by SFT/GRPO inference."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_prompt(
                design,
                sparameters,
                spec,
                max_reasoning_words=max_reasoning_words,
            ),
        },
    ]
