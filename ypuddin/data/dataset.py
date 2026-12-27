"""Training / validation datasets built from the config, with cached or online latents."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ypuddin.config import CaptionConfig, DatasetConfig, DatasetSourceConfig, TrainConfig
from ypuddin.config.intervals import project_legacy_interval_section
from ypuddin.config.schema import MAX_SIDE
from ypuddin.models import LatentSpec

from .buckets import BUCKET_POLICY, Bucket, BucketManager, crop_offset, fit_crop, fit_pad
from .cache import CacheKey, LatentCache, build_latent_cache, cache_names
from .caption_formats import effective_caption_extension, family_caption_formats, require_caption_format
from .caption_json import MossCaption, StructuredCaption
from .captions import (
    caption_execution_issues,
    caption_variants_for_cache,
    deterministic_config,
    is_stochastic,
    moss_caption_groups,
    read_training_caption,
    transform_caption,
    transform_caption_deterministic,
    transform_spatial_caption,
    validate_caption_content,
)
from .images import (
    load_alpha,
    load_mask,
    load_rgb,
    pil_to_tensor,
    to_bucket,
    to_native,
    to_padded,
    valid_image_mask,
)
from .index import (
    ImageRecord,
    IndexDB,
    dataset_fingerprint_variants,
    mask_for,
    probe_image,
    record_content_key,
    scan_sources,
)
from .native import automatic_max_pixels, native_size
from .spatial_captions import SpatialCaption

log = logging.getLogger(__name__)


@dataclass
class Item:
    record: ImageRecord
    bucket: Bucket
    source: DatasetSourceConfig
    caption_cfg: CaptionConfig
    is_reg: bool
    weight: float
    native_scale: float | None = None
    image_fit: str = "crop"
    no_upscale: bool = False
    crop_anchor: str = "center"
    # The image's name in the caches: its file name, with a content hash when another image shares it.
    cache_name: str = ""
    pair: Item | None = None
    reference: Item | None = None
    family: str | None = None
    resize_algorithm: str = "lanczos"

    @property
    def max_scale(self) -> float | None:
        return self.native_scale if self.native_scale is not None else 1.0 if self.no_upscale else None


def item_latent_key(item: Item, fingerprint: str, flip: bool) -> CacheKey:
    if item.record.color_key_transparency:
        # Color-keyed RGB/grayscale PNGs are composited onto white; never reuse
        # latents cached without color-key compositing.
        fingerprint += "|color-key-white-v1"
    if item.image_fit == "pad":
        rw, rh, *_ = fit_pad(
            item.record.width,
            item.record.height,
            item.bucket.width,
            item.bucket.height,
            max_scale=item.max_scale,
        )
        fingerprint += f"|whole-image-pad-v1:{rw}x{rh}:edge"
    elif item.native_scale is not None:
        rw = round(item.record.width * item.native_scale)
        rh = round(item.record.height * item.native_scale)
        fingerprint += f"|native-crop-v1:{rw}x{rh}"
    if item.image_fit == "crop" and item.crop_anchor != "center":
        fingerprint += f"|crop-anchor-v1:{item.crop_anchor}"
    if item.resize_algorithm != "lanczos":
        geometry = item_geometry(item)
        if geometry["resized_width"] < item.record.width or geometry["resized_height"] < item.record.height:
            fingerprint += f"|downsample-v1:{item.resize_algorithm}"
    name = item.cache_name or Path(item.record.path).stem
    return LatentCache.key(
        name, item.record.content_hash, item.bucket.width, item.bucket.height, fingerprint, flip
    )


def item_geometry(item: Item) -> dict[str, Any]:
    """Actual shared pixel geometry for the plan; coordinates are on the resized canvas."""
    w, h = item.bucket.key
    sw, sh = item.record.width, item.record.height
    padding = cropped = 0
    if item.image_fit == "pad":
        rw, rh, left, top, right, bottom = fit_pad(sw, sh, w, h, max_scale=item.max_scale)
        padding = w * h - rw * rh
    elif item.native_scale is not None:
        rw, rh = max(w, round(sw * item.native_scale)), max(h, round(sh * item.native_scale))
        left, top = crop_offset(rw, rh, w, h, item.crop_anchor)
        right, bottom = left + w, top + h
        cropped = rw * rh - w * h
    else:
        rw, rh, left, top, right, bottom = fit_crop(sw, sh, w, h, anchor=item.crop_anchor)
        cropped = rw * rh - w * h
    return {
        "path": item.record.path,
        "source_width": sw,
        "source_height": sh,
        "width": w,
        "height": h,
        "resized_width": rw,
        "resized_height": rh,
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "padding_pixels": padding,
        "cropped_pixels": cropped,
    }


def item_conditioning_geometry(item: Item) -> dict[str, tuple[int, int]]:
    """Size conditioning in (height, width) / (top, left) order.

    Original dimensions are EXIF-oriented, before resizing. Crop coordinates refer to
    the resized image, as in the actual pixel transform; mirroring happens after the
    crop and does not move its source rectangle. Whole-image padding has no crop, so
    its crop origin is (0, 0), not the image's placement offset inside the padding.
    Target dimensions always describe the final canvas, including any padding.
    """
    geometry = item_geometry(item)
    return {
        "original_size": (geometry["source_height"], geometry["source_width"]),
        "crop_top_left": (0, 0) if item.image_fit == "pad" else (geometry["top"], geometry["left"]),
        "target_size": (geometry["height"], geometry["width"]),
    }


def _spatial_caption_text(
    item: Item, raw: SpatialCaption, cfg: CaptionConfig, rng: random.Random, flip: bool,
) -> str | None:
    return transform_spatial_caption(
        raw, cfg, rng, geometry=item_geometry(item), image_fit=item.image_fit,
        flip=flip, family=item.family,
    )


@dataclass
class DataPlan:
    images: int
    items: int
    buckets: list[dict[str, Any]] = field(default_factory=list)
    fingerprint: str = ""
    captioned: int = 0
    validation_images: int = 0
    native_max_pixels: int | None = None
    native_auto_max_pixels: int | None = None
    native_max_pixels_mode: str = "custom"
    compatible_fingerprints: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = {
            "images": self.images,
            "items": self.items,
            "captioned": self.captioned,
            "validation_images": self.validation_images,
            "buckets": self.buckets,
            "fingerprint": self.fingerprint,
        }
        if self.native_max_pixels is not None:
            result["native"] = {
                "max_pixels": self.native_max_pixels,
                "auto_max_pixels": self.native_auto_max_pixels,
                "max_pixels_mode": self.native_max_pixels_mode,
            }
            if self.native_max_pixels_mode == "auto_vram":
                result["native"]["auto_vram_max_pixels"] = self.native_max_pixels
        return result


def training_layout_line(resolution_mode: str, buckets: list[dict[str, Any]]) -> str:
    """How training sizes the images: native layouts or buckets, each size with its item count."""
    ordered = sorted(buckets, key=lambda bucket: (-bucket["items"], bucket["w"], bucket["h"]))
    sizes = ", ".join(f"{bucket['w']}x{bucket['h']} ({bucket['items']})" for bucket in ordered)
    if resolution_mode == "native":
        return f"training layout: native resolution, {len(ordered)} image layouts: {sizes}"
    return f"training layout: buckets, {len(ordered)} buckets: {sizes}"


def _split_by_hash(records: list[ImageRecord], ratio: float) -> tuple[list[ImageRecord], list[ImageRecord]]:
    if ratio <= 0:
        return records, []
    train, val = [], []
    for r in records:
        frac = int(r.content_hash[:8], 16) / 0xFFFFFFFF
        (val if frac < ratio else train).append(r)
    return train, val


def expand_items(
    records: list[ImageRecord], sources: list[DatasetSourceConfig], ds: DatasetConfig, bm: BucketManager,
    *, native_max_pixels: int | None = None, family: str | None = None,
) -> list[Item]:
    if native_max_pixels is None:
        if ds.resolution_mode == "native" and ds.native_max_pixels_mode == "auto_vram":
            native_max_pixels = ds.native_max_pixels_resolved
            if native_max_pixels is None:
                raise DataConfigError("dataset.native_max_pixels_mode", "显存优先的图像面积尚未确定，请先检查训练配置。")
        native_max_pixels = (
            _automatic_native_budget(records, ds, bm.align)
            if ds.resolution_mode == "native" and ds.native_max_pixels_mode == "auto" and records
            else native_max_pixels if native_max_pixels is not None else ds.native_max_pixels
        )
    items: list[Item] = []
    names = cache_names(records)
    for r in records:
        src = sources[r.source_index]
        resolutions = src.resolutions or ds.resolutions
        # Class-prior captions describe the base class, without the training trigger.
        # An explicit source caption configuration still takes precedence.
        cap_cfg = src.caption if src.caption is not None else CaptionConfig(weighted=ds.caption.weighted) if src.is_reg else ds.caption
        if (ds.resolution_mode == "native" or ds.image_fit == "pad") and ds.masked_loss and r.mask_path:
            try:
                mask_width, mask_height, _ = probe_image(Path(r.mask_path))
                if (mask_width, mask_height) != (r.width, r.height):
                    raise ValueError(
                        f"mask must match the oriented image dimensions {r.width}x{r.height}; "
                        f"received {mask_width}x{mask_height}"
                    )
            except (OSError, ValueError) as error:
                raise DataConfigError("dataset.masked_loss", f"{Path(r.path).name}: {error}") from error
        for base in [0] if ds.resolution_mode == "native" else resolutions:
            try:
                size = (
                    native_size(
                        r.width,
                        r.height,
                        align=bm.align,
                        max_pixels=native_max_pixels,
                        max_side=ds.native_max_side,
                        overflow=ds.native_overflow,
                        image_fit=ds.image_fit,
                        auto_area=ds.native_max_pixels_mode in {"auto", "auto_vram"},
                    )
                    if ds.resolution_mode == "native"
                    else None
                )
                bucket = (
                    Bucket(size.width, size.height, 0)
                    if size
                    else bm.assign(r.width, r.height, base, image_fit=ds.image_fit)
                )
            except ValueError as error:
                field = "native_max_pixels" if ds.resolution_mode == "native" else "bucket_no_upscale"
                raise DataConfigError(f"dataset.{field}", f"{Path(r.path).name}: {error}") from error
            for _ in range(src.repeats):
                items.append(
                    Item(
                        r,
                        bucket,
                        src,
                        cap_cfg,
                        src.is_reg,
                        src.prior_weight if src.is_reg else 1.0,
                        size.scale if size else None,
                        ds.image_fit,
                        ds.bucket_no_upscale,
                        ds.crop_anchor,
                        names[r.path],
                        family=family,
                        resize_algorithm=ds.resize_algorithm,
                    )
                )
    return items


class TrainDataset(Dataset):
    """Returns per-sample dicts; latents come from the cache when present, else raw pixels."""

    def __init__(
        self,
        items: list[Item],
        *,
        latent_spec: LatentSpec,
        latent_cache: LatentCache | None,
        flip: bool,
        masked_loss: bool,
        seed: int,
        deterministic_captions: bool = False,
    ) -> None:
        self.items = items
        self.latent_spec = latent_spec
        self.cache = latent_cache
        self.flip = flip
        self.masked_loss = masked_loss
        self.seed = seed
        self.deterministic = deterministic_captions
        self.epoch = 0
        # per-item caption variants when text encodings are pre-cached (None = transform online)
        self.caption_variants: list[list[str]] | None = None
        self._moss_caption_groups: dict[int, list[list[str]]] = {}
        self._spatial_caption_variants: dict[int, dict[bool, list[str]]] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def raw_caption(self, item: Item) -> str | StructuredCaption | SpatialCaption:
        raw = read_training_caption(
            item.record.caption_path, item.source.class_prompt, require_known_format=True
        )
        validate_caption_content(raw, item.caption_cfg, item.family)
        return raw

    def use_cached_captions(self) -> list[tuple[str, str]]:
        """Restrict every item to a bounded, deterministic set of caption variants; return ``(cache name, caption)``.

        Needed when text encodings are cached up front: shuffle / tag dropout / wildcards would
        otherwise produce captions that were never encoded. The variant set only depends on the
        seed, the item index and its raw caption, so a resumed run sees exactly the same captions.
        """
        variants: list[list[str]] = []
        self._moss_caption_groups = {}
        self._spatial_caption_variants = {}
        for index, item in enumerate(self.items):
            raw = self.raw_caption(item)
            if isinstance(raw, SpatialCaption):
                cfg = deterministic_config(item.caption_cfg) if self.deterministic else item.caption_cfg.model_copy(update={"caption_dropout": 0.0})
                count = cfg.cache_variants if not self.deterministic and is_stochastic(cfg) else 1
                seed = self.seed * 1_000_003 + index if not self.deterministic and is_stochastic(cfg) else 0
                by_flip = {}
                for flip in ((False, True) if self.flip and not self.deterministic else (False,)):
                    rng = random.Random(seed)
                    by_flip[flip] = sorted({
                        _spatial_caption_text(item, raw, cfg, rng, flip) or "" for _ in range(count)
                    })
                self._spatial_caption_variants[index] = by_flip
                variants.append(sorted({text for captions in by_flip.values() for text in captions}))
            elif self.deterministic:
                variants.append([transform_caption_deterministic(raw, item.caption_cfg)])
            elif isinstance(raw, MossCaption):
                groups = moss_caption_groups(
                    raw, item.caption_cfg, item.caption_cfg.cache_variants, self.seed * 1_000_003 + index,
                )
                self._moss_caption_groups[index] = groups
                variants.append(sorted({text for group in groups for text in group}))
            else:
                variants.append(
                    caption_variants_for_cache(
                        raw,
                        item.caption_cfg,
                        item.caption_cfg.cache_variants,
                        seed=self.seed * 1_000_003 + index,
                    )
                )
        self.caption_variants = variants
        return sorted(
            {
                (item.cache_name, caption)
                for item, captions in zip(self.items, variants, strict=True)
                for caption in captions
            }
        )

    def _caption(self, index: int, item: Item, rng: random.Random, flip: bool = False) -> str | None:
        if self.caption_variants is not None:
            if (
                not self.deterministic
                and item.caption_cfg.caption_dropout > 0
                and rng.random() < item.caption_cfg.caption_dropout
            ):
                return None
            if index in self._moss_caption_groups:
                group = rng.choices(self._moss_caption_groups[index], weights=item.caption_cfg.moss_caption_weights)[0]
                return rng.choice(group) if len(group) > 1 else group[0]
            if index in self._spatial_caption_variants:
                return rng.choice(self._spatial_caption_variants[index][flip])
            return rng.choice(self.caption_variants[index])
        raw = self.raw_caption(item)
        if isinstance(raw, SpatialCaption):
            cfg = deterministic_config(item.caption_cfg) if self.deterministic else item.caption_cfg
            return _spatial_caption_text(item, raw, cfg, random.Random(0) if self.deterministic else rng, flip)
        if self.deterministic:
            return transform_caption_deterministic(raw, item.caption_cfg)
        return transform_caption(raw, item.caption_cfg, rng)

    def __len__(self) -> int:
        return len(self.items)

    def bucket_keys(self) -> list[tuple[int, int]]:
        return [it.bucket.key for it in self.items]

    def _rng(self, index: int) -> random.Random:
        return random.Random((self.seed * 7_919 + self.epoch) * 1_000_003 + index)

    def cache_key(self, item: Item, flip: bool) -> CacheKey:
        return item_latent_key(item, self.latent_spec.fingerprint, flip)

    def load_pixels(
        self, item: Item, flip: bool, *, include_mask: bool = True
    ) -> tuple[Tensor, Tensor | None]:
        im, alpha = load_rgb(item.record.path)
        if item.image_fit == "pad":
            fitted = to_padded(
                im, item.bucket.width, item.bucket.height,
                max_scale=item.max_scale, flip=flip, resample=item.resize_algorithm,
            )
        else:
            fitted = (
                to_bucket(
                    im, item.bucket.width, item.bucket.height,
                    flip=flip, crop_anchor=item.crop_anchor, resample=item.resize_algorithm,
                )
                if item.native_scale is None
                else to_native(
                    im, item.bucket.width, item.bucket.height,
                    scale=item.native_scale, flip=flip, crop_anchor=item.crop_anchor,
                    resample=item.resize_algorithm,
                )
            )
        px = pil_to_tensor(fitted)
        mask = None
        if include_mask:
            mask = self._image_mask(item, flip, alpha)
        return px, mask

    def _image_mask(self, item: Item, flip: bool, alpha) -> Tensor | None:
        mask = None
        if self.masked_loss:
            mask = load_mask(
                mask_for(Path(item.record.path)),
                alpha,
                item.bucket.width,
                item.bucket.height,
                flip=flip,
                native_scale=item.native_scale,
                image_fit=item.image_fit,
                max_scale=item.max_scale,
                source_size=(item.record.width, item.record.height),
                crop_anchor=item.crop_anchor,
            )
        if item.image_fit == "pad":
            valid = valid_image_mask(
                item.record.width,
                item.record.height,
                item.bucket.width,
                item.bucket.height,
                max_scale=item.max_scale,
                flip=flip,
            )
            mask = valid if mask is None else mask * valid
        return mask

    def current_mask(self, item: Item, flip: bool) -> Tensor | None:
        path = mask_for(Path(item.record.path)) if self.masked_loss else None
        alpha = (
            load_alpha(item.record.path)
            if self.masked_loss and path is None and item.record.has_alpha
            else None
        )
        return self._image_mask(item, flip, alpha)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.items[index]
        rng = self._rng(index)
        flip = bool(self.flip and not self.deterministic and rng.random() < 0.5)
        out: dict[str, Any] = {
            "index": index,
            "bucket": item.bucket.key,
            "geometry": item_conditioning_geometry(item),
            "is_reg": item.is_reg,
            "weight": item.weight,
            "path": item.record.path,
            "cache_name": item.cache_name,
        }
        cap = self._caption(index, item, rng, flip)
        out["caption"] = "" if cap is None else cap
        out["uncond"] = cap is None
        latents = self.cache.load(self.cache_key(item, flip)) if self.cache is not None else None
        if latents is not None:
            out["latents"] = latents
            # Ignore masks in pre-v2 cache entries. Sidecars can change independently of the
            # image/VAE key, including being added after an unmasked pre-cache job.
            if self.masked_loss or item.image_fit == "pad":
                mask = self.current_mask(item, flip)
                if mask is not None:
                    out["mask"] = mask
        else:
            px, mask = self.load_pixels(item, flip)
            out["pixels"] = px
            if mask is not None:
                out["mask"] = mask
        for kind in ("pair", "reference"):
            companion = getattr(item, kind)
            if companion is None:
                continue
            out[f"{kind}_path"] = companion.record.path
            value = self.cache.load(self.cache_key(companion, flip)) if self.cache is not None else None
            if value is None:
                pixels, mask = self.load_pixels(companion, flip, include_mask=kind == "pair")
                out[f"{kind}_pixels"] = pixels
            else:
                out[f"{kind}_latents"] = value
                mask = self.current_mask(companion, flip) if kind == "pair" else None
            if mask is not None:
                out[f"{kind}_mask"] = mask
        return out


def collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    batch: dict[str, Any] = {
        "index": torch.tensor([s["index"] for s in samples]),
        "caption": [s["caption"] for s in samples],
        "uncond": torch.tensor([s["uncond"] for s in samples]),
        "is_reg": torch.tensor([s["is_reg"] for s in samples]),
        "weight": torch.tensor([s["weight"] for s in samples], dtype=torch.float32),
        "bucket": samples[0]["bucket"],
        "geometry": {
            key: torch.tensor([s["geometry"][key] for s in samples], dtype=torch.int64)
            for key in ("original_size", "crop_top_left", "target_size")
        },
        "paths": [s["path"] for s in samples],
        "cache_names": [s.get("cache_name", "") for s in samples],
    }
    cached = ["latents" in s for s in samples]
    if all(cached):
        batch["latents"] = torch.stack([s["latents"] for s in samples])
    elif not any(cached):
        batch["pixels"] = torch.stack([s["pixels"] for s in samples])
    else:
        # A cache file another run rewrote while this one trained: the missing images are encoded again.
        batch["partial_latents"] = [s.get("latents") for s in samples]
        batch["pixels"] = {index: s["pixels"] for index, s in enumerate(samples) if "pixels" in s}
    if any("mask" in s for s in samples):
        reference = next(s["mask"] for s in samples if "mask" in s)
        batch["mask"] = torch.stack([s.get("mask", torch.ones_like(reference)) for s in samples])
    for kind in ("pair", "reference"):
        if not any(f"{kind}_path" in sample for sample in samples):
            continue
        if not all(f"{kind}_path" in sample for sample in samples):
            raise ValueError("同一批次的每个样本都必须包含配对图片。")
        batch[f"{kind}_paths"] = [sample[f"{kind}_path"] for sample in samples]
        cached = [f"{kind}_latents" in sample for sample in samples]
        if all(cached):
            batch[f"{kind}_latents"] = torch.stack([s[f"{kind}_latents"] for s in samples])
        elif not any(cached):
            batch[f"{kind}_pixels"] = torch.stack([s[f"{kind}_pixels"] for s in samples])
        else:
            batch[f"partial_{kind}_latents"] = [s.get(f"{kind}_latents") for s in samples]
            batch[f"{kind}_pixels"] = {
                i: s[f"{kind}_pixels"] for i, s in enumerate(samples) if f"{kind}_pixels" in s
            }
        if any(f"{kind}_mask" in s for s in samples):
            mask = next(s[f"{kind}_mask"] for s in samples if f"{kind}_mask" in s)
            batch[f"{kind}_mask"] = torch.stack([
                s.get(f"{kind}_mask", torch.ones_like(mask)) for s in samples
            ])
    return batch


@dataclass
class DataBundle:
    train: TrainDataset
    validation: TrainDataset | None
    plan: DataPlan
    records: list[ImageRecord]
    bucket_manager: BucketManager
    latent_cache: LatentCache | None


class DataConfigError(ValueError):
    """A data preflight failure that the service can associate with a configuration field."""

    def __init__(self, loc: str, message: str):
        super().__init__(message)
        self.loc = loc


@dataclass
class DataLayout:
    records: list[ImageRecord]
    validation_records: list[ImageRecord]
    items: list[Item]
    validation_items: list[Item]
    sources: list[DatasetSourceConfig]
    bucket_manager: BucketManager
    native_max_pixels: int | None = None
    native_auto_max_pixels: int | None = None


def _automatic_native_budget(records: list[ImageRecord], ds: DatasetConfig, align: int) -> int:
    try:
        return automatic_max_pixels(
            [(r.width, r.height) for r in records], align=align, max_side=ds.native_max_side,
            overflow=ds.native_overflow, image_fit=ds.image_fit,
        )
    except ValueError as error:
        raise DataConfigError("dataset.native_max_pixels_mode", str(error)) from error


def prepare_data_layout(
    cfg: TrainConfig,
    latent_spec: LatentSpec,
    *,
    index_db: IndexDB | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    allow_unresolved_native_vram: bool = False,
) -> DataLayout:
    """Shared preflight and train data selection; does not load models or create tensor caches."""
    issues = caption_execution_issues(cfg)
    if issues:
        raise DataConfigError(issues[0]["loc"], issues[0]["msg"])
    ds = cfg.dataset
    if (
        ds.resolution_mode == "native" and ds.native_max_pixels_mode == "auto_vram"
        and ds.native_max_pixels_resolved is None and not allow_unresolved_native_vram
    ):
        raise DataConfigError("dataset.native_max_pixels_mode", "显存优先的图像面积尚未确定，请先检查训练配置。")
    caption_formats = family_caption_formats(cfg.model.family)
    if not ds.sources:
        raise DataConfigError("dataset.sources", "请先添加训练图片或导入已有数据集。")
    extra_sources = list(cfg.validation.sources) if cfg.validation.enabled else []
    sources = list(ds.sources) + extra_sources
    resolutions = set(ds.resolutions)
    for i, src in enumerate(sources):
        prefix = (
            f"dataset.sources.{i}" if i < len(ds.sources) else f"validation.sources.{i - len(ds.sources)}"
        )
        if src.resolutions is not None:
            if not src.resolutions or any(r < 32 or r > MAX_SIDE for r in src.resolutions):
                raise DataConfigError(f"{prefix}.resolutions", f"resolutions must be within [32, {MAX_SIDE}]")
            resolutions.update(src.resolutions)
        if not Path(src.path).expanduser().is_dir():
            raise DataConfigError(f"{prefix}.path", f"dataset source not found: {src.path}")
    try:
        bm = BucketManager(
            [] if ds.resolution_mode == "native" else sorted(resolutions, reverse=True),
            align=latent_spec.align,
            step=latent_spec.align if ds.resolution_mode == "native" else ds.bucket_step,
            aspect_ratio_limit=ds.aspect_ratio_limit,
            area_tolerance=ds.area_tolerance,
            no_upscale=ds.bucket_no_upscale,
        )
    except ValueError as e:
        raise DataConfigError("dataset.bucket_step", str(e)) from e

    spatial_captions: dict[str, SpatialCaption] = {}

    def scan(group: list[DatasetSourceConfig], prefix: str, offset: int = 0) -> list[ImageRecord]:
        try:
            records = scan_sources(
                [
                    source.model_copy(
                        update={
                            "caption_ext": effective_caption_extension(source.caption_ext, caption_formats)
                        }
                    )
                    for source in group
                ],
                index_db=index_db,
                progress=(lambda d, t: progress("index", d, t)) if progress else None,
            )
            for record in records:
                source = group[record.source_index]
                cap_cfg = source.caption if source.caption is not None else CaptionConfig(weighted=ds.caption.weighted) if source.is_reg else ds.caption
                if record.caption_path:
                    try:
                        require_caption_format(record.caption_path, caption_formats, cfg.model.family)
                        if Path(record.caption_path).suffix.lower() == ".json" or cap_cfg.content_type != "auto":
                            raw = read_training_caption(record.caption_path, require_known_format=True)
                            validate_caption_content(raw, cap_cfg, cfg.model.family)
                            if isinstance(raw, SpatialCaption):
                                spatial_captions[record.caption_path] = raw
                    except (ValueError, OSError) as error:
                        raise DataConfigError(
                            f"{prefix}.{record.source_index}.caption_ext", str(error)
                        ) from error
                if (
                    not record.caption_path and cap_cfg.content_type in {"anima_json", "moss_caption"}
                    or record.caption_path not in spatial_captions and cap_cfg.content_type in {"gbc", "moss_layout"}
                ):
                    raise DataConfigError(
                        f"{prefix}.{record.source_index}.caption.content_type",
                        f"{Path(record.path).name}: 所选结构标签需要对应的 JSON 标注。",
                    )
            for index, source in enumerate(group):
                if source.caption_ext.lower() != "auto":
                    try:
                        require_caption_format(
                            Path(source.path) / f"*{source.caption_ext}", caption_formats, cfg.model.family
                        )
                    except ValueError as error:
                        raise DataConfigError(f"{prefix}.{index}.caption_ext", str(error)) from error
            return sorted(
                (replace(record, source_index=record.source_index + offset) for record in records),
                key=record_content_key,
            )
        except OSError as e:
            raise DataConfigError(prefix, str(e)) from e

    records = scan(ds.sources, "dataset.sources")
    if not records:
        raise DataConfigError("dataset.sources", "数据集目录中没有可读取的图片。")
    task = getattr(getattr(cfg, "training", None), "task", "standard")
    companion_field = (
        "reference_dir" if task == "edit"
        else "pair_path" if task == "slider" and getattr(getattr(cfg, "slider", None), "mode", "text") == "image" else None
    )
    companions = {}
    if companion_field:
        from .pairs import paired_records

        for i, source in enumerate(sources):
            try:
                companions.update({
                    (i, target): record
                    for target, record in paired_records(source, companion_field, index_db=index_db).items()
                })
            except (ValueError, OSError) as error:
                prefix = f"dataset.sources.{i}" if i < len(ds.sources) else f"validation.sources.{i - len(ds.sources)}"
                raise DataConfigError(f"{prefix}.{companion_field}", str(error)) from error
    val_records: list[ImageRecord] = []
    if cfg.validation.enabled:
        priors = [record for record in records if sources[record.source_index].is_reg]
        examples = [record for record in records if not sources[record.source_index].is_reg]
        examples, held_out = _split_by_hash(examples, cfg.validation.split_ratio)
        records = sorted(examples + priors, key=record_content_key)
        explicit = scan(extra_sources, "validation.sources", len(ds.sources)) if extra_sources else []
        # Explicit validation source configuration wins when the same image is also in a split.
        val_records = explicit + held_out
        validation_hashes = {record.content_hash for record in val_records}
        records = [record for record in records if record.content_hash not in validation_hashes]
    if not records:
        raise DataConfigError("dataset.sources", "划出验证图片后没有剩下训练图片。")
    auto_pixels = None
    resolved_pixels = None
    if ds.resolution_mode == "native":
        try:
            auto_pixels = _automatic_native_budget(records, ds, bm.align)
        except DataConfigError:
            if ds.native_max_pixels_mode in {"auto", "auto_vram"}:
                raise
        resolved_pixels = (
            ds.native_max_pixels_resolved or auto_pixels
            if ds.native_max_pixels_mode == "auto_vram"
            else auto_pixels if ds.native_max_pixels_mode == "auto" else ds.native_max_pixels
        )
    items = expand_items(records, sources, ds, bm, native_max_pixels=resolved_pixels, family=cfg.model.family)
    if not items:
        raise DataConfigError("dataset.sources", "没有生成任何训练样本，请检查训练尺寸和重复次数。")
    validation_items: list[Item] = []
    seen: set[str] = set()
    for item in expand_items(val_records, sources, ds, bm, native_max_pixels=resolved_pixels, family=cfg.model.family):
        if item.record.content_hash not in seen:
            seen.add(item.record.content_hash)
            validation_items.append(item)
    if cfg.validation.max_images:
        validation_items = validation_items[: cfg.validation.max_images]
    if spatial_captions:
        checked_geometry = set()
        for group, flips in ((items, (False, True) if ds.flip else (False,)), (validation_items, (False,))):
            for item in group:
                raw = spatial_captions.get(item.record.caption_path)
                if raw is None:
                    continue
                for flip in flips:
                    key = (item.record.path, item.record.caption_path, item.bucket.key, item.image_fit, item.native_scale,
                           item.no_upscale, item.crop_anchor, item.caption_cfg.structured_mode, flip)
                    if key in checked_geometry:
                        continue
                    try:
                        _spatial_caption_text(
                            item, raw, item.caption_cfg.model_copy(update={"caption_dropout": 0.0}), random.Random(0), flip,
                        )
                    except ValueError as error:
                        index = item.record.source_index
                        prefix = f"dataset.sources.{index}" if index < len(ds.sources) else f"validation.sources.{index - len(ds.sources)}"
                        raise DataConfigError(f"{prefix}.caption", f"{Path(item.record.path).name}: {error}") from error
                    checked_geometry.add(key)
    if companion_field:
        names = cache_names([*records, *val_records, *companions.values()])
        kind = "reference" if companion_field == "reference_dir" else "pair"
        for item in [*items, *validation_items]:
            peer = companions[(item.record.source_index, item.record.path)]
            companion = replace(item, record=peer, cache_name=names[peer.path])
            if kind == "reference":
                companion = replace(companion, image_fit="pad", no_upscale=False, native_scale=None, crop_anchor="center")
            setattr(item, kind, companion)
            item.cache_name = names[item.record.path]
    return DataLayout(records, val_records, items, validation_items, sources, bm, resolved_pixels, auto_pixels)


def _data_fingerprints(
    cfg: TrainConfig, records: list[ImageRecord], sources: list[DatasetSourceConfig], settings: dict,
) -> tuple[str, ...]:
    from ypuddin.config.export import NATIVE_INACTIVE_BUCKET_FIELDS

    current = dataset_fingerprint_variants(records, sources, settings=settings)
    if cfg.dataset.resolution_mode != "native":
        return current
    fingerprints = list(current)
    if cfg.dataset.native_batching_version in {2, 3}:
        semantic_settings = {**settings, "dataset": {
            key: value for key, value in settings["dataset"].items() if key not in NATIVE_INACTIVE_BUCKET_FIELDS
        }}
        semantic_sources = [source.model_copy(update={"resolutions": None}) for source in sources]
        fingerprints = [*dataset_fingerprint_variants(records, semantic_sources, settings=semantic_settings), *current]
    if cfg.checkpoint.resume:
        from ypuddin.train.native_batch_contract import authenticated_native_recipe

        original = authenticated_native_recipe(cfg.checkpoint.resume, config=cfg)
        if original is not None and original.dataset.native_batching_version == cfg.dataset.native_batching_version:
            old_validation = list(original.validation.sources) if original.validation.enabled else []
            old_sources = list(original.dataset.sources) + old_validation
            if len(original.dataset.sources) == len(cfg.dataset.sources) and len(old_sources) == len(sources):
                # Historical native fingerprints included unused bucket settings. Authenticate
                # their recipe, then rehash CURRENT content and every effective setting.
                legacy_settings = {**settings, "dataset": {
                    **settings["dataset"],
                    **{key: getattr(original.dataset, key) for key in NATIVE_INACTIVE_BUCKET_FIELDS},
                }}
                legacy_sources = [source.model_copy(update={"resolutions": old.resolutions})
                                  for source, old in zip(sources, old_sources, strict=True)]
                fingerprints.extend(dataset_fingerprint_variants(records, legacy_sources, settings=legacy_settings))
    return tuple(dict.fromkeys(fingerprints))


def build_data(
    cfg: TrainConfig,
    latent_spec: LatentSpec,
    *,
    cache_root: str | Path,
    progress: Callable[[str, int, int], None] | None = None,
    prepared_layout: DataLayout | None = None,
) -> DataBundle:
    ds = cfg.dataset
    layout = prepared_layout
    if layout is None:
        index_db = IndexDB(Path(cache_root) / "index.sqlite")
        try:
            layout = prepare_data_layout(
                cfg,
                latent_spec,
                index_db=index_db,
                progress=progress,
            )
        finally:
            index_db.close()
    records, items, bm = layout.records, layout.items, layout.bucket_manager
    cache = LatentCache(Path(cache_root) / "latents") if ds.cache_latents else None
    train = TrainDataset(
        items,
        latent_spec=latent_spec,
        latent_cache=cache,
        flip=ds.flip,
        masked_loss=ds.masked_loss,
        seed=cfg.loop.seed,
    )
    val = None
    if layout.validation_items:
        val = TrainDataset(
            layout.validation_items,
            latent_spec=latent_spec,
            latent_cache=cache,
            flip=False,
            masked_loss=ds.masked_loss,
            seed=cfg.validation.seed,
            deterministic_captions=True,
        )
    counts: dict[tuple[int, int, int], int] = {}
    for it in items:
        k = (it.bucket.base, it.bucket.width, it.bucket.height)
        counts[k] = counts.get(k, 0) + 1
    fingerprint_settings = {
        **({"bucket_policy": BUCKET_POLICY} if ds.resolution_mode == "bucket" else {}),
        "dataset": {
            **ds.model_dump(
                mode="json",
                exclude={"sources", "cache_dir", "num_workers", "native_max_pixels_resolved"}
                | ({"native_batching_version"} if ds.resolution_mode == "bucket" or ds.native_batching_version == 1 else set())
                | ({"native_batch_mode"}
                   if ds.resolution_mode == "bucket" or ds.native_batching_version in {1, 2} else set())
                | ({"image_fit"} if ds.image_fit == "crop" else set())
                | ({"resize_algorithm"} if ds.resize_algorithm == "lanczos" or not cfg.uses_resize_algorithm else set())
                | ({"crop_anchor"} if ds.crop_anchor == "center" or ds.image_fit == "pad" else set())
                | ({"native_max_pixels_mode"} if ds.native_max_pixels_mode == "custom" else set())
                | (
                    {"resolution_mode", "native_max_pixels", "native_max_pixels_mode",
                     "native_max_side", "native_overflow"}
                    if ds.resolution_mode == "bucket"
                    else set()
                ),
            ),
            **({"native_max_pixels": layout.native_max_pixels}
               if ds.resolution_mode == "native" and ds.native_max_pixels_mode in {"auto", "auto_vram"} else {}),
        },
        "validation": project_legacy_interval_section(
            "validation", cfg.validation.model_dump(mode="json", exclude={"sources"}),
        ),
        "validation_content": [item.record.content_hash for item in layout.validation_items],
    }
    companion_items = [*items, *layout.validation_items]
    if any(item.pair is not None or item.reference is not None for item in companion_items):
        fingerprint_settings["companions"] = {
            "version": 1,
            "items": [
                (index, item.record.source_index, kind,
                 Path(item.record.path).relative_to(Path(layout.sources[item.record.source_index].path).expanduser()).as_posix(),
                 Path(peer.record.path).relative_to(Path(getattr(
                     layout.sources[item.record.source_index], "pair_path" if kind == "pair" else "reference_dir",
                 )).expanduser()).as_posix(),
                 *record_content_key(item.record), *record_content_key(replace(
                    peer.record, caption_path=None,
                    mask_path=peer.record.mask_path if kind == "pair" and ds.masked_loss else None,
                )),
                 peer.record.width, peer.record.height, peer.bucket.width, peer.bucket.height,
                 peer.image_fit, peer.no_upscale, peer.crop_anchor)
                for index, item in enumerate(companion_items) for kind in ("pair", "reference")
                if (peer := getattr(item, kind)) is not None
            ],
        }
    fingerprints = _data_fingerprints(
        cfg, records + [item.record for item in layout.validation_items], layout.sources, fingerprint_settings,
    )
    plan = DataPlan(
        images=len(records),
        items=len(items),
        captioned=sum(1 for r in records if r.caption_path),
        validation_images=len(val.items) if val else 0,
        native_max_pixels=layout.native_max_pixels,
        native_auto_max_pixels=layout.native_auto_max_pixels,
        native_max_pixels_mode=ds.native_max_pixels_mode,
        buckets=[{"base": b, "w": w, "h": h, "items": n} for (b, w, h), n in sorted(counts.items())],
        fingerprint=fingerprints[0],
        compatible_fingerprints=fingerprints[1:],
    )
    return DataBundle(train, val, plan, records, bm, cache)


def cache_latents(
    bundle: DataBundle,
    encode: Callable[[Tensor], Tensor],
    *,
    device: torch.device | str,
    batch_size: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Encode every (item, flip) combination missing from the cache."""
    assert bundle.latent_cache is not None
    datasets = [bundle.train] + ([bundle.validation] if bundle.validation else [])

    def jobs() -> Iterator[tuple[CacheKey, dict[str, Tensor]]]:
        seen: set[CacheKey] = set()
        for ds in datasets:
            for main in ds.items:
                for item in (main, *[peer for peer in (main.pair, main.reference) if peer is not None]):
                    for flip in (False, True) if ds.flip else (False,):
                        key = ds.cache_key(item, flip)
                        if key in seen:
                            continue
                        seen.add(key)
                        if bundle.latent_cache.has(key):
                            yield key, {}
                            continue
                        px, _mask = ds.load_pixels(item, flip, include_mask=False)
                        yield key, {"pixels": px}

    total = sum(
        sum(1 + int(item.pair is not None) + int(item.reference is not None) for item in ds.items)
        * (2 if ds.flip else 1) for ds in datasets
    )
    return build_latent_cache(
        jobs(),
        bundle.latent_cache,
        encode,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        progress=progress,
        total=total,
    )
