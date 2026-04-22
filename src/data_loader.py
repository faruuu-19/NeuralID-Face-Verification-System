"""
data_loader.py
==============
Handles downloading the LFW dataset and constructing
positive/negative verification pairs for evaluation.
"""

import os
import random
import urllib.request
import tarfile
import shutil
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple, Optional

# ── Constants ──────────────────────────────────────────────────────────────────
LFW_URL       = "http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz"
LFW_PAIRS_URL = "http://vis-www.cs.umass.edu/lfw/pairs.txt"
DEFAULT_DIR   = Path("data/lfw")
SEED          = 42


# ── Download helpers ───────────────────────────────────────────────────────────
def _download_with_progress(url: str, dest: Path) -> None:
    """Stream-download a file, showing a tqdm progress bar."""
    print(f"Downloading {url} ...")
    response = urllib.request.urlopen(url)
    total    = int(response.headers.get("Content-Length", 0))

    with open(dest, "wb") as f, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as bar:
        while chunk := response.read(8192):
            f.write(chunk)
            bar.update(len(chunk))


def download_lfw(data_dir: Path = DEFAULT_DIR) -> Path:
    """
    Download and extract the LFW deep-funneled dataset.

    Returns
    -------
    Path
        Root directory containing one sub-folder per identity.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    tgz_path    = data_dir / "lfw-deepfunneled.tgz"
    extract_dir = data_dir / "lfw-deepfunneled"

    if extract_dir.exists():
        print(f"LFW already extracted at {extract_dir}")
        return extract_dir

    if not tgz_path.exists():
        _download_with_progress(LFW_URL, tgz_path)

    print("Extracting archive…")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(data_dir)

    print(f"LFW extracted to {extract_dir}")
    return extract_dir


# ── Pair construction ──────────────────────────────────────────────────────────
def build_pairs(
    lfw_root: Path,
    n_pairs: int           = 300,
    pos_ratio: float       = 0.5,
    min_images_per_person: int = 2,
    seed: int              = SEED,
) -> pd.DataFrame:
    """
    Build a balanced dataframe of verification pairs.

    Parameters
    ----------
    lfw_root : Path
        Root directory returned by ``download_lfw()``.
    n_pairs  : int
        Total number of pairs to generate.
    pos_ratio : float
        Fraction that should be *same-person* (positive) pairs.
    min_images_per_person : int
        Only consider identities with at least this many images.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: img1_path, img2_path, label  (1=same, 0=different)
    """
    random.seed(seed)
    np.random.seed(seed)

    lfw_root = Path(lfw_root)

    # Handle the common nested extraction layout:
    #   lfw-deepfunneled/lfw-deepfunneled/<identity folders>
    nested_root = lfw_root / "lfw-deepfunneled"
    if nested_root.exists() and any(p.is_dir() for p in nested_root.iterdir()):
        lfw_root = nested_root

    # Collect identities
    identity_images: dict[str, List[Path]] = {}
    for person_dir in sorted(lfw_root.iterdir()):
        if not person_dir.is_dir():
            continue
        imgs = sorted(person_dir.glob("*.jpg"))
        if len(imgs) >= min_images_per_person:
            identity_images[person_dir.name] = list(imgs)

    identities_with_multi = list(identity_images.keys())
    all_identities        = list(identity_images.keys())

    if len(all_identities) < 2:
        raise ValueError(
            "LFW root must contain at least 2 identity folders with images. "
            f"Resolved path: {lfw_root}"
        )

    n_pos = int(n_pairs * pos_ratio)
    n_neg = n_pairs - n_pos

    rows: List[dict] = []

    # ── Positive pairs (same person) ──────────────────────────────────────────
    pos_count = 0
    random.shuffle(identities_with_multi)
    for person in identities_with_multi:
        if pos_count >= n_pos:
            break
        imgs = identity_images[person]
        pairs = [(imgs[i], imgs[j])
                 for i in range(len(imgs))
                 for j in range(i + 1, len(imgs))]
        random.shuffle(pairs)
        for img1, img2 in pairs:
            if pos_count >= n_pos:
                break
            rows.append({
                "img1_path": str(img1),
                "img2_path": str(img2),
                "label": 1,
                "person1": person,
                "person2": person,
            })
            pos_count += 1

    # ── Negative pairs (different people) ─────────────────────────────────────
    neg_count = 0
    all_ids_list = list(all_identities)
    while neg_count < n_neg:
        p1, p2 = random.sample(all_ids_list, 2)
        img1   = random.choice(identity_images[p1])
        img2   = random.choice(identity_images[p2])
        rows.append({
            "img1_path": str(img1),
            "img2_path": str(img2),
            "label": 0,
            "person1": p1,
            "person2": p2,
        })
        neg_count += 1

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    print(f"Built {len(df)} pairs  |  Positive={n_pos}  Negative={n_neg}")
    return df


def save_pairs(df: pd.DataFrame, path: str = "data/pairs.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Pairs saved to {path}")


def load_pairs(path: str = "data/pairs.csv") -> pd.DataFrame:
    return pd.read_csv(path)


# ── Quick smoke test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    lfw_root = download_lfw()
    df       = build_pairs(lfw_root, n_pairs=300)
    save_pairs(df)
    print(df.head())
    print(df["label"].value_counts())
