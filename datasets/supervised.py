"""Supervised DTU and BlendedMVS pairs on the same pixel grid as inference."""

import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.data_io import read_pfm, read_view_pairs
from datasets.general_eval import MVSDataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def photometric_jitter(images):
    """Independent exposure and colour change for every view.

    `images` is [V,3,H,W], ImageNet-normalised.  Geometry, ground truth and the monocular prior are
    untouched; the views of one sample stop sharing exposure, as in real captures.
    """
    mean = images.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(3, 1, 1)
    result = []
    for view in images:
        view = (view * std + mean).clamp(0.0, 1.0)
        view = view.pow(math.exp(random.uniform(-0.35, 0.35))) * random.uniform(0.75, 1.25)
        level = view.mean()
        view = (view - level) * random.uniform(0.75, 1.25) + level
        gray = view.mean(dim=0, keepdim=True)
        view = (view - gray) * random.uniform(0.75, 1.25) + gray
        result.append((view.clamp(0.0, 1.0) - mean) / std)
    return torch.stack(result)


def resize_nearest(array, size, centered):
    """Nearest-neighbour resize of a ground-truth map to size = (width, height).

    cv2.INTER_NEAREST reads source pixel floor(x * scale).  The images are area-resized, which puts
    the content of source pixel (x + 0.5) * scale - 0.5 at x, so on a 2.5x reduction the legacy depth
    is taken about one source pixel away from what the network sees.  `centered` reads the pixel
    centre instead and keeps ground truth and image aligned.
    """
    if not centered:
        return cv2.resize(array, size, interpolation=cv2.INTER_NEAREST)
    height, width = array.shape[:2]
    rows = np.minimum(((np.arange(size[1]) + 0.5) * height / size[1]).astype(np.int64), height - 1)
    cols = np.minimum(((np.arange(size[0]) + 0.5) * width / size[0]).astype(np.int64), width - 1)
    return np.ascontiguousarray(array[rows[:, None], cols[None, :]])


def resize_depth(depth, mask, size, spread=2e-3):
    """Ground truth on the pixel grid of an area-resized image; size = (width, height).

    Output pixel x of an area resize by s shows the source interval [x / s, (x + 1) / s).  Its centre lies
    between source pixels whenever 1 / s is even, so no single source pixel is at the right place (the
    nearest one is half a source pixel off, always on the same side).  Where the whole interval is valid
    and on one surface (relative spread of the depth below `spread`) the ground truth is the area mean,
    which on a plane of any slant is the depth at the centre.  At depth edges and next to holes it is the
    source pixel nearest the centre.  Returns depth and mask as float32.
    """
    nearest = resize_nearest(depth, size, True)
    nearest_mask = resize_nearest(mask.astype(np.float32), size, True)
    if depth.shape[:2] == (size[1], size[0]):
        return nearest, nearest_mask
    valid = mask.astype(np.float64)
    values = depth.astype(np.float64) * valid
    weight = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
    safe = np.maximum(weight, 1e-9)
    mean = cv2.resize(values, size, interpolation=cv2.INTER_AREA) / safe
    square = cv2.resize(values * values, size, interpolation=cv2.INTER_AREA) / safe
    smooth = (weight > 1.0 - 1e-6) & (square - mean * mean < (spread * mean) ** 2)
    return (np.where(smooth, mean, nearest).astype(np.float32),
            np.where(smooth, 1.0, nearest_mask).astype(np.float32))


class SupervisedPairs(MVSDataset):
    def __init__(self, name, paths, split, image_size, views, num_depths, photometric_augmentation=False,
                 pixel_centre_alignment=False):
        self.source = name
        self.photometric_augmentation = bool(photometric_augmentation) and split == "train"
        # Keep image content, ground truth and principal point on one pixel grid after resizing.
        self.pixel_centre_alignment = bool(pixel_centre_alignment)
        if name == "blended_low":
            name = "blended"
        self.root = Path(paths["root"])
        self.split = split
        # Training at random content scales in windows of bounded size (see _load_window); None: whole frame.
        self.multi_scale = paths.get("multi_scale") if split == "train" else None
        if self.multi_scale and any(int(x) < 64 or int(x) % 64 for crop in self.multi_scale["crops"] for x in crop):
            raise ValueError("multi_scale crops must be [height, width] pairs of positive multiples of 64")
        self.train_source_candidates = paths.get("train_source_candidates", max(views - 1, 7))
        if split == "train" and self.train_source_candidates < views - 1:
            raise ValueError("The candidate pool must contain at least the requested number of source views")
        if name == "dtu":
            candidates = [self.root / "Rectified_raw", self.root / "DTU_origin" / "Rectified"]
            self.rectified = next((path for path in candidates if path.is_dir()), None)
            if self.rectified is None:
                raise FileNotFoundError(f"DTU training requires full-resolution Rectified images under {self.root}")
        mono_root = paths.get("mono_root") or (self.root / "mono_depth" if name == "dtu" else self.root)
        super().__init__(
            str(self.root), paths[split], mode="test", nviews=views, ndepths=num_depths,
            mono_depths_path=str(mono_root), max_h=image_size[0], max_w=image_size[1],
            dataset=name, interval_scale=paths["interval_scale"],
        )
        if not self.metas:
            raise ValueError(f"No {name}/{split} pairs have {views - 1} distinct source views")

    def _build_list(self):
        metas = []
        dtu_pairs = list(read_view_pairs(self.root / "Cameras" / "pair.txt")) if self.dataset == "dtu" else None
        for scan in self.scans:
            pairs = dtu_pairs if dtu_pairs is not None else read_view_pairs(self.pair_file(scan))
            for ref, sources in pairs:
                sources = list(dict.fromkeys(view for view in sources if view != ref))
                if len(sources) >= self.nviews - 1:
                    metas.append((scan, ref, sources))
        return metas

    def _image_path(self, scan, view_id, light=None):
        if self.dataset == "dtu":
            return self.rectified / scan / f"rect_{view_id + 1:03d}_{light}_r5000.png"
        return super()._image_path(scan, view_id, light)

    def _camera_path(self, scan, view_id):
        if self.dataset == "dtu":
            return str(self.root / "Cameras" / f"{view_id:08d}_cam.txt")
        return super()._camera_path(scan, view_id)

    def _mono_path(self, scan, view_id):
        if self.dataset == "dtu":
            path = Path(self.mono_depths_path) / scan / f"rect_{view_id + 1:03d}_max.npy"
            if path.is_file():
                return path
        return super()._mono_path(scan, view_id)

    def resize_image_and_camera(self, image, intrinsics):
        source_h, source_w = image.shape[:2]
        image, intrinsics = super().resize_image_and_camera(image, intrinsics)
        if self.pixel_centre_alignment:
            # Area resizing by s puts source pixel centre u at s * (u + 0.5) - 0.5, not at s * u.
            # The intrinsics here are at a quarter of the image resolution, hence 0.5 / 4.
            intrinsics[0, 2] -= 0.125 * (1.0 - self.max_w / float(source_w))
            intrinsics[1, 2] -= 0.125 * (1.0 - self.max_h / float(source_h))
        return image, intrinsics

    def __getitem__(self, index):
        scan, ref, sources = self.metas[index]
        count = self.nviews - 1
        if self.split == "train":
            sources = random.sample(sources[:self.train_source_candidates], count)
            light = random.randrange(7) if self.dataset == "dtu" else None
        else:
            sources, light = sources[:count], 3
        if self.multi_scale:
            sample = self._load_window(scan, ref, sources, light)
        else:
            sample = self._load_pair(scan, ref, sources, light)
        if self.photometric_augmentation:
            sample["imgs"] = photometric_jitter(sample["imgs"])
        sample["source"] = self.source
        if not self.multi_scale:
            depth, mask = self._native_ground_truth(scan, ref)
            depth, mask = self._on_grid(depth, mask, (self.max_w, self.max_h))
            sample["depth"] = self.generate_stage_depth(depth)
            sample["mask"] = self.generate_stage_depth(mask)
        return sample

    def _native_ground_truth(self, scan, ref):
        if self.dataset == "dtu":
            folder = self.root / "Depths_raw" / scan
            depth = read_pfm(folder / f"depth_map_{ref:04d}.pfm")[0]
            with Image.open(folder / f"depth_visual_{ref:04d}.png") as image:
                mask = np.asarray(image) > 10
        else:
            path = self.scene_dirs[scan] / "rendered_depth_maps" / f"{ref:08d}.pfm"
            depth = read_pfm(path)[0]
            mask = depth > 0
        mask = mask & np.isfinite(depth) & (depth > 0)
        return np.where(mask, depth, 0).astype(np.float32), mask

    def _on_grid(self, depth, mask, size):
        """Ground truth on the grid of an image area-resized to size = (width, height)."""
        if self.pixel_centre_alignment:
            return resize_depth(depth, mask, size)
        return resize_nearest(depth, size, False), resize_nearest(mask.astype(np.float32), size, False)

    def _scale_view(self, image, intrinsics, size):
        """Area-resize to size = (width, height).  The intrinsics are at a quarter of the image resolution."""
        height, width = image.shape[:2]
        scale_w, scale_h = size[0] / float(width), size[1] / float(height)
        intrinsics = intrinsics.copy()
        intrinsics[0] *= scale_w
        intrinsics[1] *= scale_h
        if self.pixel_centre_alignment:
            intrinsics[0, 2] -= 0.125 * (1.0 - scale_w)
            intrinsics[1, 2] -= 0.125 * (1.0 - scale_h)
        if (width, height) != tuple(size):
            image = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
        return image, intrinsics

    def _load_window(self, scan, ref, sources, light):
        """Training pair at a random content scale, cut to a window that fits the memory budget.

        Whole-frame resizing shows the content at a single scale (DTU 0.4x, BlendedMVS 0.5x of the native
        frame) while the benchmarks run near 1x.  Here the content scale and the window are drawn
        independently: the window (`crops`, multiples of 64) is bounded by GPU memory, the scale is uniform
        in `scale_range` and at least large enough for the window.  The reference window is random, with at
        least `min_valid` of it covered by ground truth.  Each source window is centred on the projection of
        the surface seen in the reference window (`window_jitter` of the window size off centre), so the
        views keep their overlap when the window covers only part of the frame.  Sources take their own
        scale within a factor exp(+-`source_scale_jitter`), as views of a capture differ in distance.
        """
        cfg = self.multi_scale
        crop_h, crop_w = (int(x) for x in random.choice(cfg["crops"]))
        depth, mask = self._native_ground_truth(scan, ref)
        native_h, native_w = depth.shape
        low, high = (float(x) for x in cfg.get("scale_range", (0.375, 1.0)))
        low = max(low, crop_h / native_h, crop_w / native_w)
        scale = random.uniform(low, max(low, high))
        jitter = float(cfg.get("source_scale_jitter", 0.0))

        frames = []
        for index, view_id in enumerate([ref] + list(sources)):
            image = self.read_img(self._image_path(scan, view_id, light))
            intrinsics, extrinsics, depth_min, depth_interval = self.read_cam_file(
                self._camera_path(scan, view_id), self.interval_scales[scan])
            height, width = image.shape[:2]
            view_scale = scale * math.exp(random.uniform(-jitter, jitter)) if index and jitter else scale
            view_scale = min(1.0, max(view_scale, crop_h / height, crop_w / width))
            size = (max(crop_w, round(width * view_scale)), max(crop_h, round(height * view_scale)))
            image, intrinsics = self._scale_view(image, intrinsics, size)
            frames.append((image, intrinsics, extrinsics, depth_min, depth_interval))

        ref_h, ref_w = frames[0][0].shape[:2]
        depth, mask = self._on_grid(depth, mask, (ref_w, ref_h))
        top, left = choose_window(mask > 0.5, crop_h, crop_w, float(cfg.get("min_valid", 0.1)),
                                  int(cfg.get("attempts", 20)))
        points = window_points(depth, mask > 0.5, top, left, crop_h, crop_w, frames[0][1], frames[0][2])
        centre = ((top + crop_h / 2) / ref_h, (left + crop_w / 2) / ref_w)
        windows = [(top, left)] + [
            source_window(points, intrinsics, extrinsics, image.shape[:2], crop_h, crop_w, centre,
                          float(cfg.get("window_jitter", 0.0)))
            for image, intrinsics, extrinsics, _, _ in frames[1:]]

        images, projections = [], []
        for (image, intrinsics, extrinsics, depth_min, depth_interval), (row, col) in zip(frames, windows):
            image = np.ascontiguousarray(image[row:row + crop_h, col:col + crop_w])
            intrinsics = intrinsics.copy()
            intrinsics[0, 2] -= col / 4.0
            intrinsics[1, 2] -= row / 4.0
            images.append(self.transforms(Image.fromarray(image)))
            projection = np.zeros((2, 4, 4), dtype=np.float32)
            projection[0] = extrinsics
            projection[1, :3, :3] = intrinsics
            projection[1, 3] = np.asarray(
                [depth_min, depth_interval, self.ndepths, depth_min + depth_interval * self.ndepths], dtype=np.float32)
            projections.append(projection)
        depth_min, depth_interval = frames[0][3], frames[0][4]
        rows, cols = slice(top, top + crop_h), slice(left, left + crop_w)
        sample = {
            "scan": scan,
            "imgs": torch.stack(images),
            "proj_matrices": self.make_proj_ms(np.stack(projections)),
            "depth_values": depth_min + np.arange(self.ndepths, dtype=np.float32) * depth_interval,
            "filename": scan + "/{}/" + f"{ref:08d}" + "{}",
            "depth": self.generate_stage_depth(np.ascontiguousarray(depth[rows, cols])),
            "mask": self.generate_stage_depth(np.ascontiguousarray(mask[rows, cols])),
        }
        mono_path = self._mono_path(scan, ref)
        if mono_path is not None:
            mono = self.prepare_mono_depth(np.load(mono_path), (native_h, native_w), (ref_h, ref_w))
            sample["mono_depth"] = self.generate_stage_depth(
                np.ascontiguousarray(mono[rows, cols], dtype=np.float32))
        return sample


def choose_window(valid, crop_h, crop_w, min_valid, attempts):
    """(top, left) of a random crop_h x crop_w window with at least `min_valid` of it valid, else the best try."""
    height, width = valid.shape
    integral = cv2.integral(valid.astype(np.uint8))
    need = min_valid * crop_h * crop_w
    best, best_count = (0, 0), -1
    for _ in range(max(1, attempts)):
        top, left = random.randint(0, height - crop_h), random.randint(0, width - crop_w)
        count = (int(integral[top + crop_h, left + crop_w]) - int(integral[top, left + crop_w])
                 - int(integral[top + crop_h, left]) + int(integral[top, left]))
        if count >= need:
            return top, left
        if count > best_count:
            best, best_count = (top, left), count
    return best


def full_resolution(intrinsics):
    matrix = np.asarray(intrinsics, dtype=np.float64).copy()
    matrix[:2] *= 4.0
    return matrix


def window_points(depth, valid, top, left, crop_h, crop_w, intrinsics, extrinsics, limit=4096):
    """Homogeneous world points [4,N] of the valid ground truth in a window, at most `limit` evenly spaced."""
    rows, cols = np.nonzero(valid[top:top + crop_h, left:left + crop_w])
    if not len(rows):
        return np.zeros((4, 0))
    step = max(1, len(rows) // limit)
    rows, cols = rows[::step] + top, cols[::step] + left
    z = depth[rows, cols].astype(np.float64)
    pixels = np.stack([cols, rows, np.ones_like(cols)]).astype(np.float64)
    camera = np.linalg.solve(full_resolution(intrinsics), pixels) * z
    return np.linalg.inv(np.asarray(extrinsics, dtype=np.float64)) @ np.vstack([camera, np.ones_like(z)])


def source_window(points, intrinsics, extrinsics, shape, crop_h, crop_w, fallback, jitter):
    """(top, left) of a source window centred on the median projection of the reference window's points.

    `fallback` is the reference window centre as a fraction of the frame, used without visible points."""
    height, width = shape
    projected = full_resolution(intrinsics) @ (np.asarray(extrinsics, dtype=np.float64) @ points)[:3]
    front = projected[2] > 1e-9
    if front.sum() >= 16:
        x = float(np.median(projected[0, front] / projected[2, front]))
        y = float(np.median(projected[1, front] / projected[2, front]))
    else:
        y, x = fallback[0] * height, fallback[1] * width
    x += random.uniform(-jitter, jitter) * crop_w
    y += random.uniform(-jitter, jitter) * crop_h
    top = int(np.clip(round(y - crop_h / 2), 0, height - crop_h))
    left = int(np.clip(round(x - crop_w / 2), 0, width - crop_w))
    return top, left


class PairedBlendedResolutions(Dataset):
    """Visit every reference each epoch and swap its resolution on the next one."""

    def __init__(self, high, low, seed, samples_per_epoch=None):
        high_ids = [(scene, ref) for scene, ref, _ in high.metas]
        low_ids = [(scene, ref) for scene, ref, _ in low.metas]
        if high_ids != low_ids or len(set(high_ids)) != len(high_ids):
            raise ValueError("BlendedMVS resolutions must have identical, unique ordered scene/view IDs")
        self.high, self.low, self.seed = high, low, seed
        self.samples_per_epoch = len(high) if samples_per_epoch is None else samples_per_epoch
        if self.samples_per_epoch < len(high):
            raise ValueError("The paired epoch budget must cover all eligible BlendedMVS references")
        if self.samples_per_epoch and not len(high):
            raise ValueError("A positive paired epoch budget requires eligible BlendedMVS references")
        self.set_epoch(1)

    def set_epoch(self, epoch):
        cycle, swap = divmod(epoch - 1, 2)
        rng = np.random.default_rng(self.seed + cycle)
        order = rng.permutation(len(self))
        self.use_low = order < len(self) // 2
        if swap:
            self.use_low = ~self.use_low
        extra = len(self) - len(self.high)
        if extra:
            self.extra_refs = np.resize(rng.permutation(len(self.high)), extra)

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, index):
        source = self.low if self.use_low[index] else self.high
        if index < 0:
            index += len(self)
        ref = index if index < len(self.high) else int(self.extra_refs[index - len(self.high)])
        return source[ref]
