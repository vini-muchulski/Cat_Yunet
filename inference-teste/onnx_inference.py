import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
from matplotlib.patches import Rectangle
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR.parent / "Cat Yunet - v1"))

from YuNet_n_detect_utils import postprocess_yunet_outputs

IMG_SIZE = 320
SCORE_THRESHOLD = 0.20


def main():
    results_dir = BASE_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    session = ort.InferenceSession(
        str(BASE_DIR / "best_yunet_n_detector.onnx"),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_names = [
        f"{kind}_{stride}"
        for kind in ("cls", "bbox", "obj")
        for stride in (8, 16, 32)
    ]

    image_paths = sorted(
        path
        for path in (BASE_DIR / "images").iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )

    for image_path in image_paths:
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        width, height = image.size
        resized = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        pixels = np.asarray(resized, dtype=np.float32) / 255.0
        inputs = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])

        raw_outputs = session.run(output_names, {input_name: inputs})
        tensors = [torch.from_numpy(output) for output in raw_outputs]
        outputs = (tensors[:3], tensors[3:6], tensors[6:9])

        with torch.inference_mode():
            detections = postprocess_yunet_outputs(
                outputs,
                img_size=IMG_SIZE,
                score_threshold=SCORE_THRESHOLD,
                nms_iou_threshold=0.45,
            )[0]

        scale = torch.tensor([width / IMG_SIZE, height / IMG_SIZE] * 2)
        boxes = detections["boxes"] * scale

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(image)
        ax.set_title(image_path.name)
        ax.axis("off")

        for box, score in zip(boxes.tolist(), detections["scores"].tolist()):
            x1, y1, x2, y2 = box
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    fill=False,
                    edgecolor="red",
                    linewidth=2,
                )
            )
            ax.text(
                x1,
                y1,
                f"cat_head {score:.2f}",
                color="white",
                backgroundcolor="red",
            )

        fig.tight_layout()
        fig.savefig(results_dir / f"{image_path.name}.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
