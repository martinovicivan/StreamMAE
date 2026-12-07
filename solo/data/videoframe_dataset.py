"""Streaming video-frame dataset with motion-biased crop selection.

Two storage backends hold the same JPEG frames:

* ``lmdb`` (used for the Walking Tours runs): one LMDB per video,
  ``<root>/<video_name>.lmdb``, with the JPEG bytes of frame ``i`` (in sorted
  filename order) under key ``frame/{i:09d}`` and the frame count under
  ``__len__``.
* ``image_folder``: one directory of JPEG files per video,
  ``<root>/<video_name>/<frame files sorted lexicographically>``.

Every ``step``-th frame is kept and the videos listed in ``city_dirs`` are
concatenated in the given order to form one long stream. The dataset index is
the position in this stream. Temporal order is imposed by the samplers.

Motion-biased crop selection (StreamMAE): with probability
``motion_crop_apply_fraction`` a sample is pre-cropped to a window of
``motion_crop_window_height_patches`` patches (width follows the frame aspect
ratio). ``motion_crop_num_candidates`` window positions are drawn and the one
with the largest patch-level L1 difference to the previous stream frame is
kept. The first frame of every video has no valid predecessor and is never
pre-cropped. The pre-cropped image then goes through the usual augmentations
(random resized crop, flip, colour jitter, ...).
"""

import random
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

try:
    import cv2
except ImportError:  # OpenCV is optional (same values, slower)
    cv2 = None

try:
    import lmdb
except ImportError:  # only needed for the lmdb backend
    lmdb = None


class BoundedCache:
    """Small cache keyed by dataset index. When full, the oldest entry is evicted."""

    def __init__(self, max_size: int):
        if max_size <= 0:
            raise ValueError("max_size must be > 0")
        self.max_size = max_size
        self._cache: "OrderedDict[int, object]" = OrderedDict()

    def get(self, key: int):
        return self._cache.get(key, None)

    def put(self, key: int, value) -> None:
        if key in self._cache:
            self._cache[key] = value
            return
        if len(self._cache) >= self.max_size:
            self._cache.popitem(last=False)
        self._cache[key] = value

    def __contains__(self, key: int) -> bool:
        return key in self._cache

    def __len__(self) -> int:
        return len(self._cache)


def _valid_patch_hw(height: int, width: int, patch_size: int) -> tuple:
    """Largest (h, w) not exceeding the frame that is divisible by patch_size."""
    if patch_size <= 0:
        raise ValueError("patch_size must be > 0")
    valid_h = (int(height) // patch_size) * patch_size
    valid_w = (int(width) // patch_size) * patch_size
    if valid_h <= 0 or valid_w <= 0:
        raise ValueError(
            f"Frame size {height}x{width} is too small for patch_size={patch_size}."
        )
    return valid_h, valid_w


class L1MotionScore:
    """Patch-level mean absolute RGB difference between two frames (pixel space).

    Differences are summed in integers and stored as float16. This is faster
    than the float32 version used to train the released models. The scores
    differ only by float16 rounding.
    """

    def compute(self, curr: Image.Image, prev: Image.Image, patch_size: int) -> dict:
        curr_np = np.asarray(curr, dtype=np.uint8)
        prev_np = np.asarray(prev, dtype=np.uint8)
        if curr_np.shape != prev_np.shape:
            raise ValueError(
                "Expected current and previous frames to have the same shape, "
                f"got {tuple(curr_np.shape)} and {tuple(prev_np.shape)}."
            )
        height, width = curr_np.shape[0], curr_np.shape[1]
        valid_h, valid_w = _valid_patch_hw(height, width, patch_size)
        curr_np = curr_np[:valid_h, :valid_w]
        prev_np = prev_np[:valid_h, :valid_w]
        grid_h, grid_w = valid_h // patch_size, valid_w // patch_size

        if cv2 is not None:
            diff = cv2.absdiff(curr_np, prev_np)
        else:  # identical values without OpenCV (plain uint8 subtraction would wrap)
            diff = np.subtract(curr_np, prev_np, dtype=np.int16)
            np.abs(diff, out=diff)
        patch_sums = diff.reshape(
            grid_h, patch_size, grid_w, patch_size, curr_np.shape[2]
        ).sum(axis=(1, 3, 4), dtype=np.uint32)
        denominator = float(patch_size * patch_size * curr_np.shape[2])
        patch_scores = (patch_sums.astype(np.float32) / denominator).astype(np.float16)
        return {"patch_scores": patch_scores, "patch_size": patch_size}


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class _ImageFolderSource:
    """Frames stored as image files, one sub-directory per video."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def video_items(self, name: str, directory_is_root: bool = False) -> List[Any]:
        directory = self.root if directory_is_root else self.root / name
        if not directory.exists():
            raise RuntimeError(f"Directory '{directory}' does not exist.")
        return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMG_EXTS)

    def load(self, item: Any) -> Image.Image:
        return Image.open(item).convert("RGB")


class _LmdbSource:
    """Frames stored as JPEG bytes, one LMDB per video (``<root>/<name>.lmdb``)."""

    def __init__(self, root: Path):
        if lmdb is None:
            raise RuntimeError("python-lmdb is required for videoframe_backend='lmdb'.")
        self.root = Path(root)
        self._paths: List[Path] = []
        self._envs = {}

    def __getstate__(self):
        # LMDB environments cannot be pickled into DataLoader workers.
        state = self.__dict__.copy()
        state["_envs"] = {}
        return state

    @staticmethod
    def _open(path: Path):
        return lmdb.open(
            str(path), readonly=True, lock=False, readahead=False, meminit=False,
            subdir=True, max_readers=2048,
        )

    def _resolve(self, name: str, directory_is_root: bool) -> Path:
        if directory_is_root:
            candidates = [self.root]
        else:
            candidates = [self.root / name]
            if not name.endswith(".lmdb"):
                candidates.append(self.root / f"{name}.lmdb")
        for candidate in candidates:
            if (candidate / "data.mdb").exists():
                return candidate
        raise RuntimeError(f"No LMDB found for '{name}' (tried {candidates}).")

    def video_items(self, name: str, directory_is_root: bool = False) -> List[Any]:
        path = self._resolve(name, directory_is_root)
        env = self._open(path)
        try:
            with env.begin(write=False) as txn:
                raw_len = txn.get(b"__len__")
        finally:
            env.close()
        if raw_len is None:
            raise RuntimeError(f"LMDB at '{path}' is missing required key '__len__'.")
        db_id = len(self._paths)
        self._paths.append(path)
        return [(db_id, frame_idx) for frame_idx in range(int(raw_len.decode("utf-8")))]

    def load(self, item: Tuple[int, int]) -> Image.Image:
        db_id, frame_idx = item
        env = self._envs.get(db_id)
        if env is None:
            env = self._envs[db_id] = self._open(self._paths[int(db_id)])
        key = f"frame/{int(frame_idx):09d}".encode("utf-8")
        with env.begin(write=False) as txn:
            buf = txn.get(key)
        if buf is None:
            raise IndexError(f"Missing LMDB key={key!r} for item={item!r}")
        return Image.open(BytesIO(buf)).convert("RGB")


class VideoFrameStepDataset(Dataset):
    def __init__(
        self,
        root: str,
        source_backend: str = "image_folder",
        step: int = 4,
        batch_size: Optional[int] = None,
        cache_size: Optional[int] = None,
        transform: Optional[Callable] = None,
        city_dirs: Optional[List[str]] = None,
        cache_prev_patch_l1: bool = False,
        prev_patch_l1_patch_size: int = 16,
        motion_crop_enabled: bool = False,
        motion_crop_num_candidates: int = 4,
        motion_crop_window_height_patches: int = 21,
        motion_crop_window_width_patches: int = 0,
        motion_crop_apply_fraction: float = 0.5,
        motion_crop_seed: int = 0,
    ):
        """
        Args:
            root: directory containing one LMDB / frame directory per video.
            source_backend: ``lmdb`` or ``image_folder`` (see module docstring).
            step: keep every ``step``-th frame of each video.
            batch_size: per-device batch size (default size of the image cache).
            cache_size: number of decoded frames kept per worker.
            transform: augmentation pipeline applied to the (pre-cropped) frame.
            city_dirs: ordered list of video sub-directories to concatenate. If
                empty, all images below ``root`` form a single stream.
            cache_prev_patch_l1: enable previous-frame motion scores (required
                for motion-biased crops).
            prev_patch_l1_patch_size: patch size of the motion-score grid.
            motion_crop_*: motion-biased crop selection parameters. The apply
                decision and the candidate positions of frame ``index`` are drawn
                from RNGs seeded with ``motion_crop_seed + index``.
        """
        self.root = Path(root)
        self.source_backend = str(source_backend).strip().lower()
        if self.source_backend == "image_folder":
            self.source = _ImageFolderSource(self.root)
        elif self.source_backend == "lmdb":
            self.source = _LmdbSource(self.root)
        else:
            raise ValueError(
                f"Unknown source_backend={source_backend!r}. Use 'lmdb' or 'image_folder'."
            )
        self.transform = transform
        if batch_size is None:
            raise ValueError("batch_size must be provided")
        self.cache_size = int(batch_size if cache_size is None else cache_size)
        if self.cache_size <= 0:
            raise ValueError("cache_size must be > 0 (or None to use batch_size).")
        self.city_dirs = list(city_dirs or [])

        self.cache_prev_patch_l1 = bool(cache_prev_patch_l1)
        self.prev_patch_l1_patch_size = int(prev_patch_l1_patch_size)
        self.motion_score = L1MotionScore()

        self.motion_crop_enabled = bool(motion_crop_enabled)
        self.motion_crop_num_candidates = int(motion_crop_num_candidates)
        self.motion_crop_window_height_patches = int(motion_crop_window_height_patches)
        self.motion_crop_window_width_patches = int(motion_crop_window_width_patches)
        self.motion_crop_apply_fraction = float(motion_crop_apply_fraction)
        self.motion_crop_seed = int(motion_crop_seed)

        if self.cache_prev_patch_l1 and self.prev_patch_l1_patch_size <= 0:
            raise ValueError("prev_patch_l1_patch_size must be > 0")
        if self.motion_crop_enabled:
            if not self.cache_prev_patch_l1:
                raise ValueError(
                    "Motion-biased cropping requires cache_prev_patch_l1=true."
                )
            if self.motion_crop_num_candidates <= 0:
                raise ValueError("motion_crop_num_candidates must be > 0")
            if self.motion_crop_window_height_patches <= 0:
                raise ValueError("motion_crop_window_height_patches must be > 0")
            if self.motion_crop_window_width_patches < 0:
                raise ValueError("motion_crop_window_width_patches must be >= 0")
            if not 0.0 <= self.motion_crop_apply_fraction <= 1.0:
                raise ValueError("motion_crop_apply_fraction must be in [0, 1]")

        if int(step) < 1:
            raise ValueError(f"videoframe_step must be >= 1, got {step}")
        self.paths, self.boundary_starts = self._build_index(int(step))

        self.image_cache = BoundedCache(max_size=self.cache_size)
        self.prev_motion_score_cache = (
            BoundedCache(max_size=2048) if self.cache_prev_patch_l1 else None
        )

    # ------------------------------------------------------------------ index
    def _build_index(self, step: int):
        """Concatenated frame list and the stream index of the first frame of every video."""
        boundary_starts = set()
        all_paths: List[Any] = []

        streams = [(str(city), False) for city in self.city_dirs] or [(self.root.name, True)]
        global_start = 0
        for name, directory_is_root in streams:
            city_paths = self.source.video_items(name, directory_is_root)
            if not city_paths:
                raise RuntimeError(f"No frames found for '{name}'")
            city_paths = city_paths[::step]
            print(f"  {name}: keeping every {step}-th frame -> {len(city_paths)}")
            all_paths.extend(city_paths)
            boundary_starts.add(global_start)
            global_start += len(city_paths)
        return all_paths, boundary_starts

    def __len__(self) -> int:
        return len(self.paths)

    # ---------------------------------------------------------------- loading
    def _load_image(self, idx: int) -> Image.Image:
        if idx in self.image_cache:
            return self.image_cache.get(idx)
        img = self.source.load(self.paths[idx])
        self.image_cache.put(idx, img)
        return img

    # ------------------------------------------------------------ motion crop
    def _should_apply_motion_crop(self, idx: int) -> bool:
        if not self.motion_crop_enabled or self.motion_crop_apply_fraction <= 0.0:
            return False
        if self.motion_crop_apply_fraction >= 1.0:
            return True
        rng = random.Random(int(self.motion_crop_seed) + int(idx))
        return rng.random() < self.motion_crop_apply_fraction

    def _ensure_prev_motion_score(self, idx: int, img: Image.Image) -> None:
        """Compute (and cache) the motion score of frame ``idx`` w.r.t. ``idx - 1``."""
        if self.prev_motion_score_cache is None or idx in self.prev_motion_score_cache:
            return
        if idx in self.boundary_starts:
            score = self.motion_score.compute(img, img, self.prev_patch_l1_patch_size)
            score["valid"] = False
        else:
            prev_img = self._load_image(idx - 1)
            score = self.motion_score.compute(img, prev_img, self.prev_patch_l1_patch_size)
            score["valid"] = True
        self.prev_motion_score_cache.put(idx, score)

    def _motion_precrop_box(self, img: Image.Image, motion_score: dict, idx: int):
        patch_scores = motion_score["patch_scores"]
        patch_size = int(motion_score["patch_size"])
        grid_h, grid_w = patch_scores.shape
        if grid_h <= 0 or grid_w <= 0:
            return None
        img_w, img_h = img.size
        if img_w < grid_w * patch_size or img_h < grid_h * patch_size:
            raise ValueError(
                f"Expected image size at least {(grid_w * patch_size, grid_h * patch_size)}, "
                f"got {img.size}."
            )

        win_h = min(self.motion_crop_window_height_patches, grid_h)
        if self.motion_crop_window_width_patches > 0:
            win_w = min(self.motion_crop_window_width_patches, grid_w)
        else:
            # Keep the frame aspect ratio on the patch grid.
            win_w = max(1, int(round(win_h * (grid_w / grid_h))))
            if win_w > grid_w:
                win_w = grid_w
                win_h = max(1, min(int(round(win_w * (grid_h / grid_w))), grid_h))
        if win_h <= 0 or win_w <= 0 or (win_h == grid_h and win_w == grid_w):
            return None
        max_top, max_left = grid_h - win_h, grid_w - win_w

        rng = np.random.default_rng(seed=(self.motion_crop_seed + int(idx)) & 0xFFFFFFFF)
        tops = rng.integers(0, max_top + 1, size=self.motion_crop_num_candidates)
        lefts = rng.integers(0, max_left + 1, size=self.motion_crop_num_candidates)

        best_score, best_top, best_left = None, 0, 0
        for top, left in zip(tops.tolist(), lefts.tolist()):
            # float16 window sums can overflow, so accumulate in float32.
            score = float(
                patch_scores[top : top + win_h, left : left + win_w].sum(dtype=np.float32)
            )
            if best_score is None or score > best_score:
                best_score, best_top, best_left = score, int(top), int(left)

        return (
            best_left * patch_size,
            best_top * patch_size,
            (best_left + win_w) * patch_size,
            (best_top + win_h) * patch_size,
        )

    # ---------------------------------------------------------------- getitem
    def __getitem__(self, idx: int):
        img = self._load_image(idx)
        # The crop gate is evaluated first so that frames which will not be
        # motion-cropped never load their predecessor or compute a score.
        if self._should_apply_motion_crop(idx):
            self._ensure_prev_motion_score(idx, img)
            motion_score = self.prev_motion_score_cache.get(idx)
            if motion_score["valid"]:
                crop_box = self._motion_precrop_box(img, motion_score, idx)
                if crop_box is not None:
                    img = img.crop(crop_box)
        if self.transform is not None:
            img = self.transform(img)
        return img, -1
