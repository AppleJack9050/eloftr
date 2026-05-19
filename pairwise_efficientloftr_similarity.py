#!/usr/bin/env python3
"""
pairwise_efficientloftr_similarity.py

Compute pairwise EfficientLoFTR match counts over a folder of images and
normalize counts to [0, 1] to get a similarity matrix.

Outputs:
- match_counts.npy        (NxN, integer)
- similarity.npy          (NxN, float32, diag=1)
- match_counts.csv        (human-readable table with filenames)
- filenames.txt           (index -> filename mapping)
"""

import argparse
from pathlib import Path
import csv
import math
import numpy as np
from PIL import Image

import torch
from transformers import AutoImageProcessor, AutoModelForKeypointMatching
from tqdm import tqdm


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def list_images(image_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        paths = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
    else:
        paths = [p for p in image_dir.glob("*") if p.suffix.lower() in IMG_EXTS]
    paths = sorted(paths)
    return paths


@torch.no_grad()
def run_pair(model, processor, img_path_a: Path, img_path_b: Path, device: torch.device, use_amp: bool):
    # Load & convert to RGB (important: some JPEGs are "P" or grayscale)
    img_a = Image.open(img_path_a).convert("RGB")
    img_b = Image.open(img_path_b).convert("RGB")

    inputs = processor([img_a, img_b], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Optional AMP on CUDA for speed
    if use_amp and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(**inputs)
    else:
        outputs = model(**inputs)

    # HF outputs may be dict-like or attribute-like depending on version
    matches = outputs["matches"] if isinstance(outputs, dict) else outputs.matches
    # matches shape typically: [B, 2, K] with -1 meaning "no match"
    matches = matches[0]  # remove batch dim -> [2, K] (or sometimes [2, K1/K2])

    return matches


def count_matches(matches: torch.Tensor, mode: str = "mutual") -> int:
    """
    matches: [2, K] where matches[0, i] = j (index in other image) or -1
                         matches[1, j] = i (index in first image) or -1
    mode:
      - forward: count valid in matches[0]
      - backward: count valid in matches[1]
      - avg/min/max: combine forward/backward
      - mutual: count only consistent pairs i->j and j->i
    """
    m01 = matches[0].to(torch.int64)  # len K0
    m10 = matches[1].to(torch.int64)  # len K1

    valid01 = (m01 != -1)
    valid10 = (m10 != -1)

    c01 = int(valid01.sum().item())
    c10 = int(valid10.sum().item())

    if mode == "forward":
        return c01
    if mode == "backward":
        return c10
    if mode == "avg":
        return int(round((c01 + c10) / 2.0))
    if mode == "min":
        return min(c01, c10)
    if mode == "max":
        return max(c01, c10)

    # mutual (recommended): i matches j AND j matches i
    # For each i in image0 with j=m01[i], check m10[j]==i
    idx_i = torch.nonzero(valid01, as_tuple=False).flatten()
    if idx_i.numel() == 0:
        return 0

    j = m01[idx_i]
    # Some safety: keep only j within bounds of m10
    in_bounds = (j >= 0) & (j < m10.numel())
    idx_i = idx_i[in_bounds]
    j = j[in_bounds]
    if idx_i.numel() == 0:
        return 0

    mutual = (m10[j] == idx_i)
    return int(mutual.sum().item())


def normalize_counts_to_similarity(counts: np.ndarray) -> np.ndarray:
    """
    Global normalization to [0,1] using max off-diagonal count.
    similarity(i,i)=1.
    """
    n = counts.shape[0]
    sim = counts.astype(np.float32)

    if n <= 1:
        sim[:] = 1.0
        return sim

    # max over off-diagonal
    offdiag = sim[~np.eye(n, dtype=bool)]
    maxv = float(offdiag.max()) if offdiag.size else 0.0

    if maxv > 0:
        sim /= maxv
    else:
        sim[:] = 0.0

    np.fill_diagonal(sim, 1.0)
    return sim


def save_csv_matrix(csv_path: Path, matrix: np.ndarray, filenames: list[str]):
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + filenames)
        for name, row in zip(filenames, matrix.tolist()):
            w.writerow([name] + row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", type=str, required=True, help="Folder containing images")
    ap.add_argument("--recursive", action="store_true", help="Search images recursively")
    ap.add_argument("--model_name", type=str, default="zju-community/efficientloftr")
    ap.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    ap.add_argument("--no_amp", action="store_true", help="Disable AMP (fp16 autocast) on CUDA")
    ap.add_argument("--count_mode", type=str, default="mutual",
                    choices=["forward", "backward", "avg", "min", "max", "mutual"])
    ap.add_argument("--max_images", type=int, default=0, help="If >0, only use first N images")
    ap.add_argument("--out_dir", type=str, default="pairwise_out")
    ap.add_argument("--checkpoint_every", type=int, default=500, help="Save partial results every N pairs")
    ap.add_argument("--resume", action="store_true", help="Resume if match_counts.npy exists (uses -1 as 'uncomputed')")

    args = ap.parse_args()

    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = list_images(image_dir, args.recursive)
    if not paths:
        raise SystemExit(f"No images found in {image_dir}")

    if args.max_images and args.max_images > 0:
        paths = paths[: args.max_images]

    n = len(paths)
    filenames = [p.name for p in paths]

    # Save filenames mapping
    (out_dir / "filenames.txt").write_text("\n".join(filenames) + "\n", encoding="utf-8")

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_amp = (not args.no_amp)

    processor = AutoImageProcessor.from_pretrained(args.model_name)
    model = AutoModelForKeypointMatching.from_pretrained(args.model_name)
    model.eval().to(device)

    counts_path = out_dir / "match_counts.npy"

    if args.resume and counts_path.exists():
        counts = np.load(counts_path)
        if counts.shape != (n, n):
            raise SystemExit("Existing match_counts.npy has different shape. Remove it or change --out_dir.")
    else:
        # Use int32 for safety; later you can cast smaller if you want
        counts = np.full((n, n), fill_value=-1, dtype=np.int32)
        np.fill_diagonal(counts, 0)

    total_pairs = n * (n - 1) // 2
    pbar = tqdm(total=total_pairs, desc="Pairs", unit="pair")

    done_pairs = 0
    # if resuming, advance progress bar for pairs already computed
    if args.resume:
        for i in range(n):
            for j in range(i + 1, n):
                if counts[i, j] != -1:
                    done_pairs += 1
        pbar.update(done_pairs)

    computed_since_ckpt = 0

    for i in range(n):
        for j in range(i + 1, n):
            if counts[i, j] != -1:
                continue

            try:
                matches = run_pair(model, processor, paths[i], paths[j], device, use_amp)
                mcount = count_matches(matches, mode=args.count_mode)
            except Exception as e:
                # If something fails on a pair, mark it as 0 and continue
                # (you can also choose to keep -1 to re-try later)
                print(f"[WARN] Failed pair ({paths[i].name}, {paths[j].name}): {e}")
                mcount = 0

            counts[i, j] = mcount
            counts[j, i] = mcount

            pbar.update(1)
            computed_since_ckpt += 1

            if args.checkpoint_every > 0 and computed_since_ckpt >= args.checkpoint_every:
                np.save(counts_path, counts)
                computed_since_ckpt = 0

    pbar.close()

    # Save final counts
    np.save(counts_path, counts)

    # Convert any remaining -1 (if failures kept) to 0 for normalization
    counts_for_norm = counts.copy()
    counts_for_norm[counts_for_norm < 0] = 0

    sim = normalize_counts_to_similarity(counts_for_norm)
    np.save(out_dir / "similarity.npy", sim.astype(np.float32))

    # Also save CSVs
    save_csv_matrix(out_dir / "match_counts.csv", counts_for_norm, filenames)
    save_csv_matrix(out_dir / "similarity.csv", sim, filenames)

    print(f"\nSaved:")
    print(f"  {counts_path}")
    print(f"  {out_dir / 'similarity.npy'}")
    print(f"  {out_dir / 'match_counts.csv'}")
    print(f"  {out_dir / 'similarity.csv'}")
    print(f"  {out_dir / 'filenames.txt'}")


if __name__ == "__main__":
    main()
