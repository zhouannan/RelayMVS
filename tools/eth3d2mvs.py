#!/usr/bin/env python
"""Convert one ETH3D high-res scene (undistorted DSLR images + COLMAP text model) to the MVSNet
layout read by datasets/general_eval.py with dataset=eth3d:

    <out>/<scene>/images/00000000.jpg ...   resized by --scale (INTER_AREA), JPEG q95
    <out>/<scene>/cams/00000000_cam.txt ... extrinsic (world->cam), intrinsic of the stored image,
                                             line 11 = 'depth_min depth_max' (the eth3d branch reads
                                             split()[0] and split()[1])
    <out>/<scene>/cams_full/...              same with 'depth_min depth_interval depth_num depth_max'
    <out>/<scene>/pair.txt                   up to --n_src source views per reference, best first
    <out>/<scene>/names.txt                  index -> original image name, size, orientation

View score and depth range follow MVSNet's colmap2mvsnet.py: a source view scores
sum_p exp(-(theta_p - theta0)^2 / (2 sigma^2)) over the sparse points both views observe
(sigma1 below theta0, sigma2 above; 5, 1, 10 deg), and the depth range is the 1% / 99% sparse
depth of the reference relaxed by 0.75 / 1.25.
"""
import argparse
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--scene_dir', required=True, help='<root>/<scene> with images/ and dslr_calibration_undistorted/')
p.add_argument('--out', required=True, help='output root; the scene goes to <out>/<scene>')
p.add_argument('--scale', type=float, default=0.5, help='image scale of the stored jpgs')
p.add_argument('--theta0', type=float, default=5.0)
p.add_argument('--sigma1', type=float, default=1.0)
p.add_argument('--sigma2', type=float, default=10.0)
p.add_argument('--n_src', type=int, default=20, help='sources listed per reference (loaders take the first num_view-1)')
p.add_argument('--max_d', type=int, default=192, help='only for the depth_interval of cams_full')
p.add_argument('--no_images', action='store_true')
args = p.parse_args()


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras(path):
    cams = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        el = line.split()
        cid, model, w, h = int(el[0]), el[1], int(el[2]), int(el[3])
        prm = [float(x) for x in el[4:]]
        if model == 'PINHOLE':
            fx, fy, cx, cy = prm
        elif model == 'SIMPLE_PINHOLE':
            fx = fy = prm[0]
            cx, cy = prm[1], prm[2]
        else:
            raise ValueError('camera {} has model {}, expected an undistorted pinhole'.format(cid, model))
        cams[cid] = (w, h, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64))
    return cams


def read_images(path):
    imgs = {}
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            el = line.split()
            iid = int(el[0])
            q = np.array([float(x) for x in el[1:5]])
            t = np.array([float(x) for x in el[5:8]])
            cid, name = int(el[8]), el[9]
            el2 = f.readline().split()
            pts = np.array(el2, dtype=np.float64).reshape(-1, 3) if el2 else np.zeros((0, 3))
            ids = pts[:, 2].astype(np.int64)
            imgs[iid] = dict(q=q, t=t, cid=cid, name=name, p3d=np.unique(ids[ids >= 0]))
    return imgs


def read_points(path):
    ids, xyz = [], []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        el = line.split()
        ids.append(int(el[0]))
        xyz.append([float(el[1]), float(el[2]), float(el[3])])
    return np.array(ids, dtype=np.int64), np.array(xyz, dtype=np.float64)


scene = os.path.basename(os.path.normpath(args.scene_dir))
calib = os.path.join(args.scene_dir, 'dslr_calibration_undistorted')
cams = read_cameras(os.path.join(calib, 'cameras.txt'))
imgs = read_images(os.path.join(calib, 'images.txt'))
pid, pxyz = read_points(os.path.join(calib, 'points3D.txt'))
order = np.argsort(pid)
pid, pxyz = pid[order], pxyz[order]


def lookup(ids):
    k = np.searchsorted(pid, ids)
    k = np.clip(k, 0, len(pid) - 1)
    ok = pid[k] == ids
    return pxyz[k[ok]], ids[ok]


keys = sorted(imgs.keys(), key=lambda k: imgs[k]['name'])
n = len(keys)
out = os.path.join(args.out, scene)
for d in ('images', 'cams', 'cams_full'):
    os.makedirs(os.path.join(out, d), exist_ok=True)

E, K, C, P, ranges, sizes = [], [], [], [], [], []
for i, k in enumerate(keys):
    im = imgs[k]
    R = qvec2rotmat(im['q'])
    ext = np.eye(4)
    ext[:3, :3], ext[:3, 3] = R, im['t']
    w, h, intr = cams[im['cid']]
    E.append(ext)
    K.append(intr)
    C.append(-R.T @ im['t'])
    xyz, ids = lookup(im['p3d'])
    P.append(ids)
    z = (xyz @ R.T + im['t'])[:, 2]
    z = np.sort(z[z > 0])
    if len(z) < 10:
        raise RuntimeError('{} sees {} sparse points'.format(im['name'], len(z)))
    ranges.append((z[int(len(z) * .01)] * 0.75, z[int(len(z) * .99)] * 1.25))
    sizes.append((w, h))

score = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        common = np.intersect1d(P[i], P[j], assume_unique=True)
        if len(common) == 0:
            continue
        xyz, _ = lookup(common)
        a, b = C[i] - xyz, C[j] - xyz
        cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        theta = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        sig = np.where(theta <= args.theta0, args.sigma1, args.sigma2)
        s = np.exp(-(theta - args.theta0) ** 2 / (2 * sig ** 2)).sum()
        score[i, j] = score[j, i] = s

with open(os.path.join(out, 'pair.txt'), 'w') as f:
    f.write('{}\n'.format(n))
    for i in range(n):
        cand = [j for j in np.argsort(-score[i]) if j != i and score[i, j] > 0][:args.n_src]
        f.write('{}\n{} '.format(i, len(cand)) + ' '.join('{} {:.4f}'.format(j, score[i, j]) for j in cand) + '\n')

with open(os.path.join(out, 'names.txt'), 'w') as f:
    for i, k in enumerate(keys):
        w, h = sizes[i]
        f.write('{:0>8} {} {} {} {}\n'.format(i, imgs[k]['name'], w, h, 'portrait' if h > w else 'landscape'))

for i, k in enumerate(keys):
    w, h = sizes[i]
    nw, nh = int(round(w * args.scale)), int(round(h * args.scale))
    intr = K[i].copy()
    intr[0] *= nw / w
    intr[1] *= nh / h
    dmin, dmax = ranges[i]
    for folder, last in (('cams', '{} {}'.format(dmin, dmax)),
                         ('cams_full', '{} {} {} {}'.format(dmin, (dmax - dmin) / (args.max_d - 1), args.max_d, dmax))):
        with open(os.path.join(out, folder, '{:0>8}_cam.txt'.format(i)), 'w') as f:
            f.write('extrinsic\n')
            for r in E[i]:
                f.write(' '.join('{:.10f}'.format(v) for v in r) + '\n')
            f.write('\nintrinsic\n')
            for r in intr:
                f.write(' '.join('{:.10f}'.format(v) for v in r) + '\n')
            f.write('\n' + last + '\n')
    if not args.no_images:
        src = os.path.join(args.scene_dir, 'images', imgs[k]['name'])
        img = cv2.imread(src, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError('cannot read ' + src)
        if img.shape[1] != w or img.shape[0] != h:
            raise RuntimeError('{} is {}x{}, calibration says {}x{}'.format(src, img.shape[1], img.shape[0], w, h))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(out, 'images', '{:0>8}.jpg'.format(i)), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

print('{}: {} images, depth range {:.2f}-{:.2f} m (median {:.2f}-{:.2f}), sizes {}, mean #src {:.1f}'.format(
    scene, n, min(r[0] for r in ranges), max(r[1] for r in ranges),
    float(np.median([r[0] for r in ranges])), float(np.median([r[1] for r in ranges])),
    sorted(set(sizes)), float(np.mean([min(args.n_src, int((score[i] > 0).sum())) for i in range(n)]))))
