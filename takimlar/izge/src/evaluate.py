"""Evaluate the posture subtask under the official jury contract."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from posture import POSTURE, evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-seti", dest="test_dir", help="Jury crop directory", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--cikti", dest="output_dir", help="Result directory", type=Path, required=True)
    p.add_argument("--tidl", type=Path)
    a = p.parse_args()
    if not a.model.is_file():
        p.error("Missing local durus.onnx. See README.md for setup.")
    if sha256(a.model.read_bytes()).hexdigest() != POSTURE:
        p.error("durus.onnx SHA-256 mismatch. Expected the released A0 posture model.")
    result, detail, providers = evaluate(a.test_dir, a.model, a.tidl)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in [("sonuc", result), ("denetim", dict(providers=providers, metrics=detail))]:
        (a.output_dir / (name + ".json")).write_text(
            json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
        )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
