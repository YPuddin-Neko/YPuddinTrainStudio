"""Image-bound, bounded PNG mask editing. White trains; black is ignored."""

from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from ypuddin.data.image_metadata import alpha_channel, has_alpha, has_color_key, has_mask_pixels
from ypuddin.data.index import IMAGE_EXTS, probe_transparency

from .context import ServiceContext
from .errors import ApiError, NotFound
from .routes_work import _get_dataset, _records, _records_path, ctx

router = APIRouter()
MAX_EDGE = 8192
# An 8-bit RGBA canvas plus PNG encoding overhead; multipart fields have a separate budget.
MAX_PNG_BYTES = MAX_EDGE * MAX_EDGE * 4 + 1024**2
MAX_REQUEST_BYTES = MAX_PNG_BYTES + 1024**2


class MaskInfo(BaseModel):
    source: Literal["sidecar", "alpha", "full"]
    width: int
    height: int
    coverage: float
    has_mask: bool
    filename: str
    revision: str
    resized: bool = False


def _resolve(c: ServiceContext, did: str, h: str, rel_path: str | None = None):
    row = _get_dataset(c, did)
    root = Path(row["path"]).expanduser().resolve()
    candidates = [r for r in _records(c, did) if r["content_hash"] == h]
    if any(
        not Path(r["path"]).resolve().is_relative_to(root) or not c.is_allowed(Path(r["path"]))
        for r in candidates
    ):
        raise ApiError("image is outside the allowed dataset storage", code="mask.path", status=403)
    if rel_path is not None:
        # Windows lists native separators; painting returns POSIX paths. On POSIX,
        # backslashes remain literal filename characters.
        rel_path = rel_path.replace(os.sep, "/")
        candidates = [r for r in candidates if Path(r["path"]).relative_to(root).as_posix() == rel_path]
    if not candidates:
        raise NotFound("image not found in this dataset", code="image.not_found")
    if len({r["path"] for r in candidates}) != 1:
        raise ApiError(
            "image hash matches multiple files; provide rel_path", code="mask.ambiguous", status=409
        )
    image = Path(candidates[0]["path"]).resolve()
    if not image.is_relative_to(root) or not c.is_allowed(image):
        raise ApiError("image is outside the allowed dataset storage", code="mask.path", status=403)
    if not image.is_file():
        raise NotFound("source image no longer exists; rescan the dataset", code="image.not_found")
    target = image.with_name(image.stem + ".mask.png")
    # Do not follow a sidecar symlink, including one pointing to another allowed dataset.
    for path in (target, image.with_name(image.stem + ".mask")):
        if path.is_symlink() or not path.resolve().is_relative_to(root) or not c.is_allowed(path):
            raise ApiError(
                "mask sidecar is outside the dataset or is a symbolic link", code="mask.path", status=403
            )
    return row, image, target


def _check_size(size: tuple[int, int]) -> None:
    if min(size) < 1 or max(size) > MAX_EDGE:
        raise ApiError(
            f"mask editing supports up to {MAX_EDGE} pixels per side",
            code="mask.dimensions",
            status=413,
        )


def _sidecar(image: Path, target: Path) -> Path | None:
    legacy = image.with_name(image.stem + ".mask")
    return target if target.is_file() else legacy if legacy.is_file() else None


def _keep_mask_file(image: Path, active: bool, pixels: Image.Image | None = None) -> bool:
    # Without a white override the loader would use the old .mask or the image alpha again.
    if active or image.with_name(image.stem + ".mask").is_file():
        return True
    return pixels.getextrema()[3][0] < 255 if pixels is not None else probe_transparency(image)


def _inspect(image: Path, target: Path) -> tuple[int, int, Literal["sidecar", "alpha", "full"], bool]:
    """Validate the pixels while reading geometry and mask source without building a mask."""
    try:
        with Image.open(image) as original:
            _check_size(original.size)
            original.load()
            width, height = original.size
            if original.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
            sidecar = _sidecar(image, target)
            active = False
            if sidecar:
                with Image.open(sidecar) as saved:
                    _check_size(saved.size)
                    active = has_mask_pixels(saved)
                source = "sidecar"
            elif has_alpha(original):
                if has_color_key(original) and (original.mode == "I" or original.mode.startswith("I;16")):
                    alpha_channel(original)
                source = "alpha"
            else:
                source = "full"
        return width, height, source, active
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ApiError(
            "cannot read source image or mask; check the files and rescan", code="mask.image"
        ) from exc


def _load(image: Path, target: Path) -> tuple[Image.Image, MaskInfo]:
    try:
        with Image.open(image) as original:
            _check_size(original.size)
            oriented = ImageOps.exif_transpose(original)
            size = oriented.size
            sidecar = _sidecar(image, target)
            resized = False
            active = False
            if sidecar:
                with Image.open(sidecar) as saved:
                    _check_size(saved.size)
                    gray = ImageOps.exif_transpose(saved).convert("L")
                active = has_mask_pixels(gray)
                resized = gray.size != size
                if resized:
                    gray = ImageOps.fit(gray, size, method=Image.Resampling.BILINEAR)
                source = "sidecar"
                version_path = sidecar
            elif (alpha := alpha_channel(oriented)) is not None:
                gray = alpha
                source = "alpha"
                version_path = image
            else:
                gray = Image.new("L", size, 255)
                source = "full"
                version_path = image
        stat = version_path.stat()
        image_stat = image.stat()
        histogram = gray.histogram()
        coverage = sum(value * count for value, count in enumerate(histogram)) / (255 * size[0] * size[1])
        return gray, MaskInfo(
            source=source,
            width=size[0],
            height=size[1],
            coverage=coverage,
            has_mask=active,
            filename=target.name,
            revision=f"{source}:{stat.st_mtime_ns}:{stat.st_size}:{image_stat.st_mtime_ns}:{image_stat.st_size}",
            resized=resized,
        )
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ApiError(
            "cannot read source image or mask; check the files and rescan", code="mask.image"
        ) from exc


@router.get("/datasets/{did}/images/{h}/mask/info", response_model=MaskInfo)
def mask_info(did: str, h: str, rel_path: str | None = None, c: ServiceContext = Depends(ctx)) -> MaskInfo:
    _, image, target = _resolve(c, did, h, rel_path)
    return _load(image, target)[1]


@router.get(
    "/datasets/{did}/images/{h}/mask",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "Current loss weights as grayscale PNG"}},
)
def mask_file(did: str, h: str, rel_path: str | None = None, c: ServiceContext = Depends(ctx)) -> Response:
    _, image, target = _resolve(c, did, h, rel_path)
    mask, _ = _load(image, target)
    output = io.BytesIO()
    mask.save(output, format="PNG")
    return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get(
    "/datasets/{did}/images/{h}/mask/source",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}, "description": "Source image in training orientation"}},
)
def mask_source(did: str, h: str, rel_path: str | None = None, c: ServiceContext = Depends(ctx)) -> Response:
    _, image, _ = _resolve(c, did, h, rel_path)
    try:
        with Image.open(image) as original:
            _check_size(original.size)
            oriented = ImageOps.exif_transpose(original).convert("RGBA")
            background = Image.new("RGBA", oriented.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(background, oriented).convert("RGB")
        output = io.BytesIO()
        rgb.save(output, format="PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ApiError("cannot read source image", code="mask.image") from exc
    return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})


def _save(
    c: ServiceContext, did: str, h: str, rel_path: str | None, data: bytes | BinaryIO, revision: str
) -> MaskInfo:
    try:
        with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as uploaded:
            if uploaded.format != "PNG" or getattr(uploaded, "n_frames", 1) != 1:
                raise ApiError("mask must be a single-frame PNG", code="mask.format")
            _check_size(uploaded.size)
            uploaded.load()
            gray = uploaded.convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ApiError("mask is not a valid PNG image", code="mask.format") from exc
    with c.db.lock:
        row, image, target = _resolve(c, did, h, rel_path)
        from .versions import assert_version_writable

        assert_version_writable(c, row["project_id"], row["version_id"], data=True)
        if row["index_status"] == "indexing":
            raise ApiError(
                "dataset is being indexed; retry after indexing finishes", code="mask.indexing", status=409
            )
        if c.db.fetchone(
            "SELECT id FROM jobs WHERE version_id=? AND status IN ('running','pausing','cancelling')",
            (row["version_id"],),
        ):
            raise ApiError(
                "stop the project's active job before editing training masks", code="mask.busy", status=409
            )
        previous_mask, previous = _load(image, target)
        if revision != previous.revision:
            raise ApiError(
                "mask changed since it was opened; reload before saving", code="mask.conflict", status=409
            )
        if gray.size != (previous.width, previous.height):
            raise ApiError(f"mask dimensions must be {previous.width}×{previous.height}", code="mask.size")
        if any(
            p != image and p.stem == image.stem and p.suffix.lower() in IMAGE_EXTS for p in image.parent.iterdir()
        ):
            raise ApiError("another image shares this mask filename", code="mask.shared_mask", status=409)
        from .dataset_edit_status import _stat as edit_stat
        from .dataset_edit_status import record_mask_save

        changed = gray.tobytes() != previous_mask.tobytes()
        before_stat = edit_stat(target)
        from .dataset_refresh import image_entry, note_own_edit

        records = _records(c, did)
        # The image as the index lists it; a newly created mask changes its part of the folder signature.
        listed = next((Path(record["path"]) for record in records if Path(record["path"]).resolve() == image), None)
        before = image_entry(row, listed) if listed else None
        active = has_mask_pixels(gray)
        keep = _keep_mask_file(image, active)
        if keep:
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                    gray.save(stream, format="PNG")
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        elif before_stat is not None:
            target.unlink()
        # Masks are read fresh by Dataset.current_mask, including when latents are cached.
        for record in records:
            if Path(record["path"]).resolve() == image:
                record["mask_path"] = str(target) if keep else None
                record["has_mask"] = active
        records_path = _records_path(c, did)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=records_path.parent, suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(records, stream)
                stream.close()
                temporary.replace(records_path)
            finally:
                temporary.unlink(missing_ok=True)
        stats = json.loads(row["stats_json"] or "{}")
        stats["masks"] = sum(record.get("has_mask", bool(record["mask_path"])) for record in records)
        c.db.update("datasets", did, {"stats_json": json.dumps(stats)})
        # The records are current again, so the next check of the folder finds nothing to re-index.
        if listed:
            note_own_edit(c, did, [before], [image_entry(row, listed)])
        record_mask_save(c, row, image, changed=changed, before_stat=before_stat)
    c.bus.publish("dataset.changed", {
        "dataset_id": did, "project_id": row["project_id"], "version_id": row["version_id"], "reason": "mask",
    })
    return _load(image, target)[1]


@router.put(
    "/datasets/{did}/images/{h}/mask",
    response_model=MaskInfo,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file", "revision"],
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "revision": {"type": "string"},
                        },
                    }
                }
            },
        }
    },
)
async def save_mask(
    did: str, h: str, request: Request, rel_path: str | None = None, c: ServiceContext = Depends(ctx)
) -> MaskInfo:
    _resolve(c, did, h, rel_path)
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise ApiError(
            "expected multipart/form-data with file and revision", code="mask.content_type", status=415
        )

    async def bounded_stream():
        count = 0
        async for chunk in request.stream():
            count += len(chunk)
            if count > MAX_REQUEST_BYTES:
                raise MultiPartException(f"mask upload exceeds {MAX_REQUEST_BYTES // 1024**2} MiB")
            yield chunk

    parser = MultiPartParser(request.headers, bounded_stream(), max_files=1, max_fields=1)
    form = None
    try:
        try:
            form = await parser.parse()
        except MultiPartException as exc:
            raise ApiError(str(exc), code="mask.upload", status=413) from exc
        except Exception as exc:
            raise ApiError("invalid or interrupted multipart upload", code="mask.upload") from exc
        upload, revision = form.get("file"), form.get("revision")
        if (
            set(form) != {"file", "revision"}
            or not isinstance(upload, UploadFile)
            or not isinstance(revision, str)
        ):
            raise ApiError("provide one file and its revision", code="mask.upload")
        if upload.size is not None and upload.size > MAX_PNG_BYTES:
            raise ApiError(
                f"mask PNG exceeds {MAX_PNG_BYTES // 1024**2} MiB", code="mask.upload", status=413
            )
        return await run_in_threadpool(_save, c, did, h, rel_path, upload.file, revision)
    finally:
        if form is not None:
            await form.close()
        else:
            for stream in parser._files_to_close_on_error:
                stream.close()
