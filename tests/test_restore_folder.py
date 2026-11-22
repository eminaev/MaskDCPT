import copy
import os
import random
import sys

import numpy as np
import torch
from hamcrest import assert_that, equal_to, less_than

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from basicsr.archs.nafnet_mobile_arch import NAFNetMobile
from restore_folder import restore


def network():
    torch.manual_seed(random.randint(0, 10**6))
    return NAFNetMobile(width=random.choice([8, 16])).eval().fused().cuda()


def picture():
    return np.random.default_rng(random.randint(0, 10**6)).integers(0, 256, (random.randint(40, 90), random.randint(40, 90), 3), dtype=np.uint8)


def test_restored_frame_keeps_size_of_input_that_is_not_multiple_of_sixteen():
    image = picture()
    assert_that(restore(network(), image).shape, equal_to(image.shape), "restoration changes the frame size")


def test_half_precision_network_stays_within_two_levels_of_full_precision():
    net, image = network(), picture()
    gap = np.abs(restore(copy.deepcopy(net).half(), image).astype(int) - restore(net, image).astype(int)).max()
    assert_that(int(gap), less_than(3), "half precision drifts from full precision")


def test_restoration_does_not_change_network_weights():
    net, image = network(), picture()
    before = [parameter.clone() for parameter in net.parameters()]
    restore(net, image)
    assert_that(all(torch.equal(old, new) for old, new in zip(before, net.parameters())), equal_to(True), "restoration changes the network weights")
