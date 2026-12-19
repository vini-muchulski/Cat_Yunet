import sys
from pathlib import Path

import onnx
import torch

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent / "Cat Yunet - v1"))

from YuNet_n_detect import YuNetNDetector


def main():
    checkpoint_path = BASE_DIR / "best_yunet_n_detector.pt"
    output_path = checkpoint_path.with_suffix(".onnx")

    model = YuNetNDetector(num_classes=1, dropout_p=0.10)
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    output_names = [
        f"{kind}_{stride}"
        for kind in ("cls", "bbox", "obj")
        for stride in (8, 16, 32)
    ]

    with torch.no_grad():
        torch.onnx.export(
            model,
            torch.zeros(1, 3, 320, 320),
            str(output_path),
            input_names=["images"],
            output_names=output_names,
            opset_version=17,
            dynamo=False,
        )

    onnx.checker.check_model(str(output_path), full_check=True)
    print(f"Modelo exportado: {output_path}")


if __name__ == "__main__":
    main()