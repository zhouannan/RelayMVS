import re
import sys

import numpy as np
from pathlib import Path


def blended_scene_dir(root, scan):
    """Resolve both the original BlendedMVS layout and nested HR extractions."""
    directory = Path(root) / scan
    for _ in range(3):
        if (directory / "cams" / "pair.txt").is_file():
            return directory
        directory = directory / scan
    raise FileNotFoundError(f"Missing BlendedMVS cams/pair.txt under {Path(root) / scan}")


def read_view_pairs(path):
    with open(path, encoding="utf-8") as handle:
        for _ in range(int(handle.readline())):
            ref = int(handle.readline())
            entries = handle.readline().split()
            yield ref, [int(value) for value in entries[1::2]]


def read_pfm(filename):
    file = open(filename, 'rb')

    header = file.readline().decode('utf-8').rstrip()
    if header == 'PF':
        color = True
    elif header == 'Pf':
        color = False
    else:
        raise Exception('Not a PFM file.')

    dim_match = re.match(r'^(\d+)\s(\d+)\s$', file.readline().decode('utf-8'))
    if dim_match:
        width, height = map(int, dim_match.groups())
    else:
        raise Exception('Malformed PFM header.')

    scale = float(file.readline().rstrip())
    if scale < 0:  # little-endian
        endian = '<'
        scale = -scale
    else:
        endian = '>'  # big-endian

    data = np.fromfile(file, endian + 'f')
    shape = (height, width, 3) if color else (height, width)

    data = np.reshape(data, shape)
    data = np.flipud(data)
    file.close()
    return data, scale


def save_pfm(filename, image, scale=1):
    file = open(filename, "wb")
    color = None

    image = np.flipud(image)

    if image.dtype.name != 'float32':
        raise Exception('Image dtype must be float32.')

    if len(image.shape) == 3 and image.shape[2] == 3:  # color image
        color = True
    elif len(image.shape) == 2 or len(image.shape) == 3 and image.shape[2] == 1:  # greyscale
        color = False
    else:
        raise Exception('Image must have H x W x 3, H x W x 1 or H x W dimensions.')

    file.write('PF\n'.encode('utf-8') if color else 'Pf\n'.encode('utf-8'))
    file.write('{} {}\n'.format(image.shape[1], image.shape[0]).encode('utf-8'))

    endian = image.dtype.byteorder

    if endian == '<' or endian == '=' and sys.byteorder == 'little':
        scale = -scale

    file.write(('%f\n' % scale).encode('utf-8'))

    image.tofile(file)
    file.close()


def write_cam(filename, camera):
    with open(filename, "w", encoding="utf-8") as handle:
        handle.write("extrinsic\n")
        for row in camera[0, :4, :4]:
            handle.write(" ".join(str(value) for value in row) + "\n")
        handle.write("\nintrinsic\n")
        for row in camera[1, :3, :3]:
            handle.write(" ".join(str(value) for value in row) + "\n")
        handle.write(
            "\n"
            + " ".join(str(value) for value in camera[1, 3, :4])
            + "\n"
        )
