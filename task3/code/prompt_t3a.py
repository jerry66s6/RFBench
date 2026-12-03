"""Paper-aligned RFBench prompt templates; no service client code."""

from __future__ import annotations

import json



S_PARAMETER_NAMES = ('S11', 'S12', 'S21', 'S22')

DEFAULT_FREQUENCY_GHZ = [round(1.0 + 0.045 * index, 6) for index in range(201)]

RESPONSE_TYPES = ('broadband_through', 'broadband_attenuating', 'lowpass', 'bandpass', 'bandstop_notch', 'resonant_or_shaped')

RESPONSE_TYPE_DEFINITIONS = 'Allowed response_type labels:\n- broadband_through: S21 is mostly low-loss and smooth across the requested band, without a strong filter edge or localized rejection feature.\n- broadband_attenuating: S21 is weak/attenuated across most of the requested band, without one clear narrow passband or notch.\n- lowpass: lower frequencies transmit better than higher frequencies, with a rolloff or rejection trend toward the high end of the band.\n- bandpass: there is a localized passband or transmission peak, with weaker transmission on both lower and higher sides.\n- bandstop_notch: there is a localized S21 rejection notch, while surrounding frequencies transmit better.\n- resonant_or_shaped: S21 is non-flat or resonant, but does not cleanly match lowpass, bandpass, bandstop_notch, broadband_through, or broadband_attenuating.'

SYSTEM_PROMPT = 'You are an RF surrogate model for two-port microstrip-like layouts.\nEstimate raw S-parameter sweeps from primitive SVG-style geometry and requested frequency points.\nReturn only JSON. Do not include Markdown fences, comments, or text outside JSON.\nDo not run or claim to run EM simulation.'

RESPONSE_TYPE_PROMPT = 'Task: Classify the overall RF response type for this primitive design.\n\nFull requested frequency span in GHz:\n{frequency_ghz}\n\nInput:\nPrimitive geometry input:\n{primitives}\n\n{response_type_definitions}\n\nOutput requirements:\n- Return one JSON object only.\n- Classify the overall S21 response across the full requested frequency span.\n- Use exactly one response_type label.\n\nJSON schema:\n{{\n  "response_type": "broadband_through" | "broadband_attenuating" | "lowpass" | "bandpass" | "bandstop_notch" | "resonant_or_shaped"\n}}\n'

REAL_IMAG_PROMPT = 'Task: Predict one frequency segment of the real and imaginary S-parameter sweep for this primitive design.\n\nFull requested frequency span in GHz:\n{full_frequency_ghz}\n\nFrequency segment to predict in GHz:\n{frequency_ghz}\n\nThis segment contains exactly {frequency_count} frequency points.\n\nInput:\nPrimitive geometry input:\n{primitives}\n\n{response_type_definitions}\n\nGlobal response context:\nThe overall response_type is {response_type}. Predict this frequency segment consistently with that global response.\n\nOutput requirements:\n- Return one JSON object only.\n- Use exactly the frequency segment list and preserve its order.\n- Every S-parameter array must have exactly {frequency_count} numeric values.\n- Predict all four two-port S-parameters: S11, S12, S21, and S22.\n- Do not include response_type in this segment JSON. It is provided separately as global context.\n- s_real and s_imag are the real and imaginary components of the complex S-parameter.\n- Use numeric values only. Do not use null.\n- Round every s_real and s_imag value to 2 decimal places.\n- Do not include values for frequencies outside this segment.\n- Stop immediately after the closing JSON object.\n\nJSON schema:\n{{\n  "frequency_ghz": [number, ...],\n  "s_real": {{\n    "S11": [number, ...],\n    "S12": [number, ...],\n    "S21": [number, ...],\n    "S22": [number, ...]\n  }},\n  "s_imag": {{\n    "S11": [number, ...],\n    "S12": [number, ...],\n    "S21": [number, ...],\n    "S22": [number, ...]\n  }}\n}}\n'

def build_response_type_prompt(frequency_ghz: str, primitives: str) -> str:
    return RESPONSE_TYPE_PROMPT.format(frequency_ghz=frequency_ghz, primitives=primitives.strip(), response_type_definitions=RESPONSE_TYPE_DEFINITIONS)

def build_real_imag_prompt(full_frequency_ghz: str, frequency_ghz: str, primitives: str, response_type: str) -> str:
    return REAL_IMAG_PROMPT.format(full_frequency_ghz=full_frequency_ghz, frequency_ghz=frequency_ghz, frequency_count=len(json.loads(frequency_ghz)), primitives=primitives.strip(), response_type_definitions=RESPONSE_TYPE_DEFINITIONS, response_type=response_type)
