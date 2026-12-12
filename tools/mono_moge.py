#!/usr/bin/env python
"""MoGe-2 monocular depth for MVSNet-layout scenes, stored as the DTU / T&T inputs:
<scene>/images/<id>.jpg -> <scene>/mono_depth/<id>.npy, float32 depth at the image size, inf where MoGe's mask
is off (model.infer defaults: resolution_level 9, apply_mask, fp16).

--check IMG NPY [IMG NPY ...]: run the given images and compare with stored npys (shape, mask agreement,
log-depth difference) under several settings, to confirm how the stored priors were made.
Usage: mono_moge.py --model model.pt [--check a.jpg a.npy ...] [--scenes s1 s2 ...] [--cam_fov]
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--scenes', nargs='*', default=[])
p.add_argument('--check', nargs='*', default=[])
p.add_argument('--fp16', type=int, default=1)
p.add_argument('--resolution_level', type=int, default=9)
p.add_argument('--cam_fov', action='store_true', help='pass fov_x from cams/<id>_cam.txt (default: MoGe estimates it)')
args = p.parse_args()

from moge.model.v2 import MoGeModel  # noqa: E402

dev = torch.device('cuda')
model = MoGeModel.from_pretrained(args.model).to(dev).eval()


def load(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError('cannot read ' + path)
    return torch.tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)


def fov_of(cam_path, width):
    with open(cam_path) as f:
        lines = [l.rstrip() for l in f]
    fx = float(lines[7].split()[0])
    return float(np.degrees(2 * np.arctan(width / (2 * fx))))


@torch.no_grad()
def infer(img, fp16, level, fov=None):
    out = model.infer(img, resolution_level=level, use_fp16=bool(fp16), fov_x=fov)
    d = out['depth'].float().cpu().numpy()
    if 'mask' in out:
        d = np.where(out['mask'].cpu().numpy() > 0, d, np.inf)
    d = np.where(np.isfinite(d) & (d > 0), d, np.inf)
    return d.astype(np.float32)


def compare(a, b):
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    r = np.log(a[both]) - np.log(b[both])
    return 'shape {} vs {}, mask agree {:.4f}, |dlog| median {:.2e} p99 {:.2e} max {:.2e}, scale ratio {:.4f}'.format(
        a.shape, b.shape, float((fa == fb).mean()), float(np.median(np.abs(r))), float(np.percentile(np.abs(r), 99)),
        float(np.abs(r).max()), float(np.exp(np.median(r))))


for k in range(0, len(args.check), 2):
    img_path, npy = args.check[k], args.check[k + 1]
    ref = np.load(npy)
    img = load(img_path)
    print(img_path, 'stored', ref.shape, ref.dtype, 'inf', int(np.isinf(ref).sum()))
    for fp16 in (1, 0):
        for level in (9,):
            d = infer(img, fp16, level)
            print('  fp16={} level={}: {}'.format(fp16, level, compare(d, ref)), flush=True)
    cam = os.path.join(os.path.dirname(os.path.dirname(img_path)), 'cams', os.path.basename(img_path)[:-4] + '_cam.txt')
    if os.path.exists(cam):
        fov = fov_of(cam, img.shape[2])
        d = infer(img, 1, 9, fov)
        print('  fp16=1 level=9 fov_x={:.2f}: {}'.format(fov, compare(d, ref)), flush=True)

for sd in args.scenes:
    os.makedirs(os.path.join(sd, 'mono_depth'), exist_ok=True)
    paths = sorted(glob.glob(os.path.join(sd, 'images', '*.jpg')))
    t0 = time.time()
    for path in paths:
        out = os.path.join(sd, 'mono_depth', os.path.basename(path)[:-4] + '.npy')
        if os.path.exists(out):
            continue
        img = load(path)
        fov = fov_of(os.path.join(sd, 'cams', os.path.basename(path)[:-4] + '_cam.txt'), img.shape[2]) if args.cam_fov else None
        np.save(out + '.tmp.npy', infer(img, args.fp16, args.resolution_level, fov))
        os.replace(out + '.tmp.npy', out)
    print('{} {} images {:.0f}s'.format(sd, len(paths), time.time() - t0), flush=True)
