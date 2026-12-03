"""Paper-aligned RFBench prompt templates; no service client code."""

from __future__ import annotations

import json



RESPONSE_TYPES = ('broadband_through', 'broadband_attenuating', 'lowpass', 'bandpass', 'bandstop_notch', 'resonant_or_shaped')

RESPONSE_TYPE_DEFINITIONS = 'Allowed response_type labels:\n- broadband_through: S21 is mostly low-loss and smooth across the requested band, without a strong filter edge or localized rejection feature.\n- broadband_attenuating: S21 is weak/attenuated across most of the requested band, without one clear narrow passband or notch.\n- lowpass: lower frequencies transmit better than higher frequencies, with a rolloff or rejection trend toward the high end of the band.\n- bandpass: there is a localized passband or transmission peak, with weaker transmission on both lower and higher sides.\n- bandstop_notch: there is a localized S21 rejection notch, while surrounding frequencies transmit better.\n- resonant_or_shaped: S21 is non-flat or resonant, but does not cleanly match lowpass, bandpass, bandstop_notch, broadband_through, or broadband_attenuating.'

SYSTEM_PROMPT = 'You classify two-port RF S-parameter responses into benchmark response types.\nReturn only JSON. Do not include Markdown fences, comments, or text outside JSON.'

USER_PROMPT = 'Task: Classify the RF response type from the S-parameter data.\n\n{response_type_definitions}\n\nInput S-parameter data:\n{sparameters}\n\nReturn one JSON object only, using this schema:\n{{\n  "response_type": "broadband_through" | "broadband_attenuating" | "lowpass" | "bandpass" | "bandstop_notch" | "resonant_or_shaped"\n}}\n'

def build_prompt(sparameters: str) -> str:
    return USER_PROMPT.format(response_type_definitions=RESPONSE_TYPE_DEFINITIONS, sparameters=sparameters.strip())
