import os
import random
import subprocess
import sys

import cv2
import numpy as np
from hamcrest import assert_that, equal_to, has_length

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from build_controlled_training import NAMES, sample

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts/build_controlled_training.py")


def source(root, count):
    images, labels, enhanced = (os.path.join(root, kind) for kind in ["images", "labels", "enhanced"])
    for folder in [images, labels, enhanced]:
        os.makedirs(folder)
    for index in range(count):
        stem = f"{index:03d}"
        cv2.imwrite(os.path.join(images, stem + ".jpg"), np.zeros((48, 64, 3), np.uint8))
        cv2.imwrite(os.path.join(enhanced, stem + ".png"), np.ones((48, 64, 3), np.uint8))
        if index % 3:
            open(os.path.join(labels, stem + ".txt"), "w").write("9 0.5 0.5 0.1 0.1\n")
    return images, labels, enhanced


def built(root, variant, count, seed):
    images, labels, enhanced = source(os.path.join(root, "source"), count)
    out = os.path.join(root, variant)
    subprocess.run([sys.executable, SCRIPT, "--data", os.path.join(root, "source", "parent"), "--images", images, "--labels", labels, "--enhanced", enhanced, "--out", out, "--variant", variant, "--count", str(count), "--seed", str(seed)], check=True, capture_output=True)
    return out


def test_class_names_cover_every_label_written_by_the_converter():
    assert_that(NAMES, equal_to(["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light"]), "the class names do not cover the labels of the converter")


def test_clean_variant_holds_one_clean_picture_per_drawn_image(tmp_path):
    drawn = random.randint(4, 9)
    out = built(str(tmp_path), "clean", drawn, random.randint(0, 10**6))
    pictures = os.listdir(os.path.join(out, "images/train"))
    assert_that([name for name in pictures if name.endswith(".jpg")], has_length(drawn), "the clean variant does not hold one clean picture per drawn image")


def test_clahe_variant_holds_one_restored_picture_per_drawn_image(tmp_path):
    drawn = random.randint(4, 9)
    out = built(str(tmp_path), "clahe", drawn, random.randint(0, 10**6))
    pictures = os.listdir(os.path.join(out, "images/train"))
    assert_that([name for name in pictures if name.endswith(".png")], has_length(drawn), "the clahe variant does not hold one restored picture per drawn image")


def test_mixed_variant_holds_both_versions_of_every_drawn_image(tmp_path):
    drawn = random.randint(4, 9)
    out = built(str(tmp_path), "mixed", drawn, random.randint(0, 10**6))
    pictures = os.listdir(os.path.join(out, "images/train"))
    assert_that(len([name for name in pictures if name.endswith(".jpg")]), equal_to(len([name for name in pictures if name.endswith("_clahe.png")])), "the mixed variant does not hold both versions of every image")


def test_every_picture_of_the_mixed_variant_has_a_label_under_its_own_name(tmp_path):
    out = built(str(tmp_path), "mixed", random.randint(4, 9), random.randint(0, 10**6))
    from ultralytics.data.utils import img2label_paths
    pictures = [os.path.join(out, "images/train", name) for name in os.listdir(os.path.join(out, "images/train"))]
    assert_that([os.path.exists(path) for path in img2label_paths(pictures)], equal_to([True] * len(pictures)), "a picture of the mixed variant has no label under its own name")
