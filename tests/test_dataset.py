from pathlib import Path
import numpy as np
from PIL import Image
import pytest
from filament_mining.dataset import index_images, load_image


def test_grayscale_image(tmp_path):
    path = tmp_path/'image.jpeg'
    Image.fromarray(np.full((8,12),87,dtype=np.uint8)).save(path)
    image = load_image(path,(8,12))
    assert image.shape == (8,12)
    assert image.dtype == np.uint8
    assert np.all(image == 87)
    assert index_images(tmp_path) == {'image.jpeg':path}


def test_dimensions_and_color_rejected(tmp_path):
    path = tmp_path/'image.jpeg'
    Image.fromarray(np.zeros((8,12),dtype=np.uint8)).save(path)
    with pytest.raises(ValueError,match='shape'):
        load_image(path)
    Image.fromarray(np.zeros((8,12,3),dtype=np.uint8)).save(path)
    with pytest.raises(ValueError,match='grayscale'):
        load_image(path,(8,12))


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path/'missing.jpeg')
    with pytest.raises(FileNotFoundError):
        index_images(tmp_path/'missing')


def test_ambiguous_physical_filename(tmp_path):
    (tmp_path/'a').mkdir(); (tmp_path/'b').mkdir()
    for folder in ('a','b'):
        (tmp_path/folder/'same.jpeg').write_bytes(b'not an image')
    with pytest.raises(ValueError,match='Duplicate physical'):
        index_images(tmp_path)


def test_corrupt_image(tmp_path):
    path=tmp_path/'bad.jpeg'; path.write_bytes(b'bad')
    with pytest.raises(OSError):
        load_image(path)
