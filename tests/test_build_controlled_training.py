import os
import random
import shutil
import sys

import cv2
import numpy as np
from hamcrest import assert_that, contains_inanyorder, equal_to, greater_than

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from build_controlled_training import NAMES, pairs


def fixture(root, count, labelled):
    images, labels, enhanced = (os.path.join(root, kind) for kind in ["images", "labels", "enhanced"])
    for folder in [images, labels, enhanced]:
        os.makedirs(folder)
    names = []
    for index in range(count):
        name = f"{index:03d}.jpg"
        cv2.imwrite(os.path.join(images, name), np.zeros((48, 64, 3), np.uint8))
        if index < labelled:
            open(os.path.join(labels, os.path.splitext(name)[0] + ".txt"), "w").write("9 0.5 0.5 0.1 0.1\n")
        sizes = random.choice([[48, 64], [71, 93]])
        cv2.imwrite(os.path.join(enhanced, os.path.splitext(name)[0] + ".png"), np.zeros((*sizes, 3), np.uint8))
        names.append(name)
    return images, labels, enhanced


def test_class_names_cover_every_label_written_by_the_converter():
    assert_that(NAMES, equal_to(["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light"]), "the class names do not cover the labels of the converter")


def test_pairs_skips_images_without_annotation(tmp_path):
    images, labels, _ = fixture(str(tmp_path), 6, 4)
    assert_that(len(pairs(images, labels)), equal_to(4), "pairs keeps images without annotation")
