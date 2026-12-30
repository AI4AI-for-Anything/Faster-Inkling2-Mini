#!/usr/bin/env python3
"""Lazy Arrow loader for local LLaVA-OneVision-1.5 multi-domain VLM dataset."""
from __future__ import annotations

import io
import json
from PIL import Image


def make_llava_ov15_local_dataset(
    path_or_dataset: str,
    split: str = "train",
    seed: int | None = 42,
    **kwargs,
):
    """Load a local HuggingFace Arrow dataset with `image_bytes` and `conversations_json` columns."""
    from datasets import load_from_disk

    ds = load_from_disk(path_or_dataset)
    if seed is not None:
        ds = ds.shuffle(seed=seed)

    def transform(batch):
        out_convs = []
        for img_bytes, conv_json in zip(batch["image_bytes"], batch["conversations_json"]):
            img = Image.open(io.BytesIO(img_bytes))
            raw_turns = json.loads(conv_json)
            nemo_conv = []
            img_inserted = False
            for turn in raw_turns:
                frm = (turn.get("from") or "").lower()
                role = "user" if frm in ("human", "user") else "assistant"
                txt = (turn.get("value") or "").replace("<image>", "").strip()
                items = []
                if role == "user" and not img_inserted:
                    items.append({"type": "image", "image": img})
                    img_inserted = True
                if txt:
                    items.append({"type": "text", "text": txt})
                if not items:
                    continue
                if nemo_conv and nemo_conv[-1]["role"] == role:
                    nemo_conv[-1]["content"].extend(items)
                else:
                    nemo_conv.append({"role": role, "content": items})
            while nemo_conv and nemo_conv[0]["role"] != "user":
                nemo_conv.pop(0)
            while nemo_conv and nemo_conv[-1]["role"] != "assistant":
                nemo_conv.pop()
            if not nemo_conv:
                nemo_conv = [
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": img}, {"type": "text", "text": "Describe this image."}],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": "An image."}]},
                ]
            elif not img_inserted:
                nemo_conv[0]["content"].insert(0, {"type": "image", "image": img})
            out_convs.append(nemo_conv)
        return {"conversation": out_convs}

    return ds.with_transform(transform)
