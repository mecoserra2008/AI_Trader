"""One-off model prep for the FOMC live pipeline (run once; outputs in data/models/fomc_live/).

- text: LorenzoAleCon29/finbert-fomc-hawkish-dovish and ProsusAI/finbert -> ONNX -> dynamic int8
  (~105 MB each; no torch needed at runtime, ~300 MB RSS for both)
- face detector: OpenCV YuNet 2023mar; emotion: HSEmotion enet_b0_8_va_mtl (~/.hsemotion, fetched by hsemotion-onnx)
- ASR: faster-whisper small.en / base.en (HF cache)
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data" / "models" / "fomc_live"
YUNET = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"


def main():
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    D.mkdir(parents=True, exist_ok=True)
    for key, name in (("hawk", "LorenzoAleCon29/finbert-fomc-hawkish-dovish"), ("tone", "ProsusAI/finbert")):
        tok = AutoTokenizer.from_pretrained(name)
        m = AutoModelForSequenceClassification.from_pretrained(name, dtype=torch.float32).eval()
        tok.backend_tokenizer.save(str(D / f"{key}_tokenizer.json"))
        json.dump({int(k): v.lower() for k, v in m.config.id2label.items()}, open(D / f"{key}_labels.json", "w"))
        enc = tok(["hello world test"], return_tensors="pt")
        fp32 = D / f"{key}_fp32.onnx"
        torch.onnx.export(m, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(fp32),
                          input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["logits"],
                          dynamic_axes={k: {0: "b", 1: "s"} for k in ("input_ids", "attention_mask", "token_type_ids")},
                          opset_version=17, dynamo=False)
        quantize_dynamic(str(fp32), str(D / f"{key}_int8.onnx"), weight_type=QuantType.QInt8)
        os.remove(fp32)
    if not (D / "face_detection_yunet_2023mar.onnx").exists():
        urllib.request.urlretrieve(YUNET, D / "face_detection_yunet_2023mar.onnx")
    from faster_whisper.utils import download_model
    from hsemotion_onnx.facial_emotions import get_model_path
    for s in ("small.en", "base.en"):
        download_model(s)
    get_model_path("enet_b0_8_va_mtl")


if __name__ == "__main__":
    main()
