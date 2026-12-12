"""The first fenced python block of a model reply."""

import re


def code_of(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return m.group(1) if m else ""
