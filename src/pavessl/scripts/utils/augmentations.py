import argparse
from pathlib import Path

import torch
import torchvision.transforms.v2.functional as F_v2
from PIL import Image

from pavessl import (
    GLOBAL_SCALE,
    GLOBAL_SIZE,
    LOCAL_SCALE,
    LOCAL_SIZE,
    TUNE_SIZE,
    data,
)


def _main(args):
    args.save_dir.mkdir(exist_ok=True, parents=True)
    global_strong = data.get_augmentation(
        GLOBAL_SIZE,
        GLOBAL_SCALE,
        stronger=True,
    )
    global_weak = data.get_augmentation(
        GLOBAL_SIZE,
        GLOBAL_SCALE,
        stronger=False,
    )
    local_weak = data.get_augmentation(LOCAL_SIZE, LOCAL_SCALE, stronger=False)
    tune_weak = data.get_augmentation(TUNE_SIZE, stronger=False)
    for processed, img_path in enumerate(args.images.glob(args.glob)):
        if processed >= args.max_images:
            break
        save_dir = args.save_dir / img_path.stem
        save_dir.mkdir(exist_ok=True)
        img = Image.open(img_path).convert("RGB")
        img.save(save_dir / img_path.name)
        img = F_v2.to_dtype(F_v2.to_image(img), dtype=torch.float32, scale=True)
        aug_img = global_strong(img)
        F_v2.to_pil_image(aug_img).save(save_dir / "global_strong.jpg")
        aug_img = global_weak(img)
        F_v2.to_pil_image(aug_img).save(save_dir / "global_weak.jpg")
        aug_img = local_weak(img)
        F_v2.to_pil_image(aug_img).save(save_dir / "local_weak.jpg")
        aug_img = tune_weak(img)
        F_v2.to_pil_image(aug_img).save(save_dir / "tune_weak.jpg")


def _get_args_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Apply augmentations to images for visualization purposes."
        ),
    )
    parser.add_argument(
        "--images",
        type=Path,
        required=True,
        help="Directory containing images to be augmentated.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        required=True,
        help="Directory path in which to save the augmentations.",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="*.jpg",
        help="Glob pattern for image search in the target directory.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=20,
        help="Limit the number of images to be augmented.",
    )
    return parser


def _run():
    try:
        parser = _get_args_parser()
        args = parser.parse_args()
        _main(args)
        return 0
    except Exception:
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(_run())
