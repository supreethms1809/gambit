"""ImageNet-9 pairing stays inside one split, and test reads the challenge release."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from evaluation.imagenet9_pairs import ImageNet9Pairs, _variant_dir, pair_variant_files
from evaluation.splits import SplitLockedError


def _jpeg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(20, 40, 60)).save(path)


def _variant_tree(root: Path, split: str, stem: str = "n01_1") -> None:
    for variant in ("original", "mixed_same", "mixed_rand"):
        name = f"{stem}.JPEG" if variant == "original" else f"fg_{stem}_bg_n02_2.JPEG"
        _jpeg(root / variant / split / "00_dog" / name)


def test_missing_split_does_not_fall_back_to_train_and_val(tmp_path):
    _variant_tree(tmp_path, "train")
    _variant_tree(tmp_path, "val")
    assert _variant_dir(tmp_path, "original", "val") == tmp_path / "original" / "val"
    with pytest.raises(FileNotFoundError, match="bg_challenge"):
        _variant_dir(tmp_path, "original", "test")


def test_test_split_reads_the_challenge_val_folders(tmp_path):
    _variant_tree(tmp_path / "bg_challenge", "val", stem="n03_3")
    assert _variant_dir(tmp_path, "original", "test") == tmp_path / "bg_challenge" / "original" / "val"
    ds = ImageNet9Pairs(
        root=tmp_path, split="test", image_size=8, final=True, config_hash="291bd2d48c5502e4",
    )
    assert len(ds) == 1
    assert ds.pairs[0]["original"].name == "n03_3.JPEG"


def test_test_split_stays_locked_without_final(tmp_path):
    _variant_tree(tmp_path / "bg_challenge", "val")
    with pytest.raises(SplitLockedError, match="--final"):
        ImageNet9Pairs(root=tmp_path, split="test", image_size=8)


def test_duplicate_original_in_one_directory_still_raises(tmp_path):
    directories = {}
    for variant in ("original", "mixed_same", "mixed_rand"):
        directories[variant] = tmp_path / variant
        name = "n01_1.JPEG" if variant == "original" else "fg_n01_1_bg_n02_2.JPEG"
        _jpeg(directories[variant] / "00_dog" / name)
    _jpeg(directories["original"] / "00_dog" / "n01_1.JPG")
    with pytest.raises(RuntimeError, match="two original files share foreground key"):
        pair_variant_files(directories)
