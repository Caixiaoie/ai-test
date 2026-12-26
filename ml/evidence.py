import math
import re
from ml.data import LABELS

PATTERNS = {
    "privacy": r"身份证|手机号|家庭住址|住址|钥匙|1[3-9]\d{9}",
    "ad": r"加微信|代写|刷单|返利|代理|低价出售|包过|扫码领",
    "abuse": r"脑子有问题|也配问|滚出去|没上过学|废物|蠢货",
}


def detect(text):
    for label, pattern in PATTERNS.items():
        match = re.search(pattern, text)
        if match:
            return label, match.group()
    return "normal", text[:28]


def checked(text, obj):
    if not isinstance(obj, dict) or obj.get("label") not in LABELS:
        raise ValueError("类别无效")
    conf, quote = obj.get("confidence"), obj.get("evidence")
    if type(conf) not in (int, float) or not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError("置信度无效")
    if not isinstance(quote, str) or not quote.strip() or quote not in text:
        raise ValueError("证据不在原文")
    start = text.index(quote)
    return dict(label=obj["label"], confidence=conf, evidence=quote,
                start=start, end=start + len(quote))


def rules(text):
    label, quote = detect(text)
    return checked(text, dict(label=label, confidence=.6, evidence=quote))
