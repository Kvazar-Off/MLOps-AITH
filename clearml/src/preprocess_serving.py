from typing import Any
import numpy as np


class Preprocess(object):
    def __init__(self):
        pass

    def preprocess(
        self, body: dict, state: dict, collect_custom_statistics_fn=None
    ) -> Any:
        text = body.get("text", None)
        if text is None:
            raise ValueError("Missing 'text' field in request body")
        return [text]

    def postprocess(
        self, data: Any, state: dict, collect_custom_statistics_fn=None
    ) -> dict:
        return dict(label=int(data[0]) if hasattr(data, "__len__") else int(data))
