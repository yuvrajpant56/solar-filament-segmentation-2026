import numpy as np
import pytest
from filament_mining.preprocessing import normalize, estimate_disk, clahe, preprocess, intensity_statistics
from filament_mining.annotations import decode_segmentation


def image():
    a = np.zeros((64, 80), np.uint8)
    yy, xx = np.indices(a.shape)
    a[(xx-40)**2+(yy-32)**2 < 25**2] = 150
    a[27:33, 35:45] = 30
    return a


def test_shapes_dtypes_determinism_and_no_mutation():
    a = image()
    original = a.copy()
    one, two = preprocess(a), preprocess(a)
    for key in one:
        assert one[key].shape == a.shape
        assert one[key].dtype == np.uint8
        np.testing.assert_array_equal(one[key], two[key])
        assert not np.shares_memory(one[key], a)
    np.testing.assert_array_equal(a, original)


def test_constant():
    a = np.full((40, 40), 90, np.uint8)
    assert not normalize(a).any()
    assert not preprocess(a)['black_hat'].any()
    with pytest.raises(ValueError):
        estimate_disk(a)


@pytest.mark.parametrize('a', [np.zeros((3,3), float), np.zeros((3,3,3), np.uint8), np.zeros((0,3), np.uint8), None])
def test_invalid_images(a):
    for fn in (normalize, estimate_disk, clahe, preprocess):
        with pytest.raises(ValueError):
            fn(a)


def test_disk_and_ground_truth_alignment():
    a = image()
    mask = estimate_disk(a)
    annotation = decode_segmentation([[35,27,45,27,45,33,35,33]], 64, 80).astype(bool)
    assert mask.dtype == bool and mask.shape == a.shape
    assert mask[32,40] and not mask[0,0]
    assert not (annotation & ~mask).any()
    a[27:33,35:45] = 0  # Interior dark filament must not become a hole.
    assert estimate_disk(a)[annotation].all()
    response = preprocess(a)['black_hat']
    assert response[annotation].mean() > response[0:5,0:5].mean()


@pytest.mark.parametrize('kwargs', [{'sigma':0}, {'sigma':float('nan')}, {'kernel_size':4}, {'kernel_size':99}, {'clip_limit':-1}, {'grid_size':0}])
def test_parameters(kwargs):
    with pytest.raises(ValueError):
        preprocess(image(), **kwargs)


def test_threshold_and_empty_statistics():
    with pytest.raises(ValueError):
        estimate_disk(image(), 255)
    with pytest.raises(ValueError):
        estimate_disk(image(), 200)
    with pytest.raises(ValueError):
        intensity_statistics(image(), np.zeros((64,80), bool))
