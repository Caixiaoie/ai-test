import json
import re
import os
from ml.backends import PROFILES, remote, LocalQwen
from ml.evidence import checked, rules


class LLMClient:
    def __init__(self, backend=None, transport=None):
        self.backend = (backend or os.getenv("LLM_BACKEND") or "mock").lower()
        if self.backend not in (*PROFILES, "mock", "gguf"):
            raise ValueError("不支持的 LLM_BACKEND")
        self.call = transport or (LocalQwen() if self.backend == "gguf"
                                  else lambda text: remote(self.backend, text))

    def moderate(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("需要非空正文")
        rule = rules(text)
        errors = []
        if self.backend != "mock":
            for attempt in range(1, 4):
                try:
                    raw = self.call(text)
                    raw = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", raw.strip())
                    pred = checked(text, json.loads(raw))
                    replace = rule["label"] != "normal" and rule["label"] != pred["label"]
                    result = rule if replace else pred
                    # Prefer the exact trigger over a model-selected topic prefix.
                    if rule["label"] == result["label"] != "normal":
                        result = dict(rule, confidence=result["confidence"])
                    if self.backend == "gguf" and not replace:
                        result["confidence"] = None
                    return dict(result, backend=self.backend, source="rule_correction" if replace else self.backend,
                                initial=pred["label"], attempts=attempt, errors=errors, degraded=False)
                except (ValueError, OSError, LookupError, TypeError, AttributeError, RuntimeError,
                        ImportError, OverflowError) as exc:
                    errors.append(type(exc).__name__)
        return dict(rule, backend=self.backend, source="fallback" if errors else "mock",
                    attempts=len(errors), errors=errors, initial=None, degraded=bool(errors))
