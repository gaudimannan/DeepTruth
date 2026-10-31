"""Generate a single FaceForensics benchmark submission from the full model."""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.classification.model import DeepfakeDetector, compute_fft_magnitude


class BenchmarkZipDataset(Dataset):
    def __init__(self, archive_path, image_size=224):
        self.archive = zipfile.ZipFile(archive_path)
        self.members = sorted(
            name for name in self.archive.namelist()
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        )
        self.raw_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __len__(self):
        return len(self.members)

    def __getitem__(self, index):
        member = self.members[index]
        raw = self.archive.read(member)
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            rgb_raw = self.raw_transform(image)
        return self.normalize(rgb_raw), compute_fft_magnitude(rgb_raw), Path(member).name

    def close(self):
        self.archive.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        default="data/ffpp/benchmark/faceforensics_benchmark_images.zip",
    )
    parser.add_argument("--checkpoint", default="models/classifier_best.pt")
    parser.add_argument("--output_dir", default="reports/ffpp_benchmark")
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to run inference on CPU.")
    device = torch.device("cuda")
    print(f"Using device: {torch.cuda.get_device_name(0)}", flush=True)

    dataset = BenchmarkZipDataset(args.archive)
    if len(dataset) != 1000:
        raise ValueError(f"Expected 1000 benchmark images, found {len(dataset)}")
    print(f"Benchmark images: {len(dataset)}", flush=True)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = DeepfakeDetector().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model.eval()

    predictions = {}
    with torch.inference_mode():
        for rgb, fft, filenames in tqdm(loader, desc="Predicting benchmark images"):
            logits = model(rgb.to(device, non_blocking=True), fft.to(device, non_blocking=True))
            labels = (torch.sigmoid(logits).squeeze(1) >= 0.5).cpu().tolist()
            for filename, is_fake in zip(filenames, labels):
                predictions[filename] = "fake" if is_fake else "real"

    dataset.close()
    if len(predictions) != 1000:
        raise ValueError(f"Expected predictions for 1000 images, got {len(predictions)}")

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "predictions.json"
    zip_path = output_dir / "deeptruth_ffpp_submission.zip"
    json_path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, arcname="predictions.json")

    print(f"Predictions: {json_path}", flush=True)
    print(f"Submission package: {zip_path}", flush=True)
    print(f"Images labeled: {len(predictions)}", flush=True)


if __name__ == "__main__":
    main()
