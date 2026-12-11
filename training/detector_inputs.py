"""Historical deterministic half-scale augmentation, decoded-image cache and ordered prefetch."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import cv2
import numpy as np


def cache_decoded(dataset, *, copy_for_augmentation=True):
    """Use the upstream decoder and resizer once for each source image."""
    old_cache = dataset.cache
    dataset.cache = "ram"
    try:
        dataset.cache_images()
    finally:
        dataset.cache = old_cache

    cached_bytes = sum(image.nbytes for image in dataset.ims)
    if copy_for_augmentation:
        read_original = dataset.load_image

        def read_copy(index, rect_mode=True):
            image, original_shape, resized_shape = read_original(index, rect_mode)
            return image.copy(), original_shape, resized_shape

        dataset.load_image = read_copy
    return cached_bytes


class OrderedPrefetch:
    """Run the original sampler and RNG serially and overlap CPU and CUDA work."""

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        iterator = iter(self.loader)

        def read_batch():
            batch = next(iterator)
            return batch

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector_input") as executor:
            pending = executor.submit(read_batch)
            for n in range(len(self.loader)):
                batch = pending.result()
                if n + 1 < len(self.loader):
                    pending = executor.submit(read_batch)
                yield batch


class DeterministicHalfScale:
    def __init__(self, fold=1):
        self.fold = fold
        self.epoch = 1

    def __call__(self, labels):
        image_id = Path(labels["im_file"]).stem
        image = labels["img"]
        instances = labels["instances"]
        assert image.shape == (1280, 1280, 3)
        assert not instances.normalized
        box_format = instances._bboxes.format
        assert box_format in ("xyxy", "xywh")
        boxes = instances.bboxes.copy()
        if box_format == "xywh":
            boxes[:, :2] -= boxes[:, 2:] / 2
            boxes[:, 2:] += boxes[:, :2]
        dimensions = boxes[:, 2:] - boxes[:, :2]
        assert np.isfinite(boxes).all() and (dimensions > 0).all()
        assert (boxes >= -0.001).all() and (boxes <= 1280.001).all()
        key = f"scalehalf-v1|17|{self.fold}|{self.epoch}|{image_id}".encode()
        requested = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") < 2**63
        eligible = bool((dimensions * 0.5 >= 8 - 0.001).all())
        applied = requested and eligible
        if applied:
            canvas = np.full_like(image, 114)
            canvas[320:960, 320:960] = cv2.resize(image, (640, 640), interpolation=cv2.INTER_AREA)
            labels["img"] = canvas
            instances.convert_bbox("xyxy")
            instances.scale(0.5, 0.5)
            instances.add_padding(320, 320)
            assert np.allclose(instances.bboxes, boxes * 0.5 + 320, atol=0.001, rtol=0)
        return labels


def install(dataset, transform):
    from ultralytics.data.augment import Format

    assert isinstance(dataset.transforms.transforms[-1], Format)
    assert dataset.augment
    dataset.transforms.insert(-1, transform)
