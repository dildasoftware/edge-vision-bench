"""Pick a fixed calibration set with a seed (plan S5): COCO train2017, never val2017.

Two ways to get the images:

* ``--from-dir DIR``: sample from images already on disk (for example Ultralytics' coco128, which
  is 128 train2017 images);
* ``--coco-train-json PATH``: sample image ids from ``instances_train2017.json`` and download
  just those images from images.cocodataset.org (about 160 KB each).

    uv run python scripts/make_calib_set.py --n 300 --seed 42 \\
        --coco-train-json data/coco/annotations/instances_train2017.json

Writes ``data/calib/calib_<n>_seed<seed>/`` with the images, ``list.txt`` and ``calib.json``
(seed, source, file names and SHA-256 of every image), so the set can be reproduced and checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import urllib.request
from pathlib import Path

COCO_TRAIN_URL = "http://images.cocodataset.org/train2017/"
SUFFIXES = (".jpg", ".jpeg", ".png")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-dir", type=Path)
    source.add_argument("--coco-train-json", type=Path)
    parser.add_argument("--out-root", type=Path, default=Path("data/calib"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = args.out_root / f"calib_{args.n}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    if args.from_dir is not None:
        pool = sorted(p for p in args.from_dir.iterdir() if p.suffix.lower() in SUFFIXES)
        if len(pool) < args.n:
            raise SystemExit(f"{args.from_dir} has {len(pool)} images, fewer than --n {args.n}")
        chosen = sorted(rng.sample(pool, args.n))
        for path in chosen:
            shutil.copy2(path, out / path.name)
        names = [p.name for p in chosen]
        origin = str(args.from_dir)
    else:
        data = json.loads(args.coco_train_json.read_text(encoding="utf-8"))
        if "train" not in args.coco_train_json.name:
            raise SystemExit("calibration must come from train2017, not val2017")
        files = sorted(img["file_name"] for img in data["images"])
        names = sorted(rng.sample(files, args.n))
        for name in names:
            target = out / name
            if not target.exists():
                urllib.request.urlretrieve(COCO_TRAIN_URL + name, target)
        origin = COCO_TRAIN_URL

    (out / "list.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    record = {
        "n": args.n,
        "seed": args.seed,
        "source": origin,
        "split": "train2017",
        "images": [{"file": n, "sha256": sha256_of(out / n)} for n in names],
    }
    (out / "calib.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(names)} images to {out}")


if __name__ == "__main__":
    main()
