"""System / settings / fs / schema / plan / presets / models / events endpoints."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import psutil
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

import ypuddin
from ypuddin.config import TrainConfig, deep_merge, dump_toml, read_config_file
from ypuddin.config.intervals import normalize_legacy_intervals
from ypuddin.models import available as available_families
from ypuddin.train.plan import plan as make_plan

from . import models as m
from .context import ServiceContext
from .db import new_id, now
from .errors import ApiError, NotFound
from .gpu_selection import GpuSelection, planning_devices, planning_memory, selection_error
from .hardware import gpu_info

router = APIRouter()


def ctx(request: Request) -> ServiceContext:
    return request.app.state.ctx


# --------------------------------------------------------------------------- system
def system_stats(data_root: Path) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disks = []
    try:
        du = psutil.disk_usage(str(data_root))
        disks.append(
            {
                "path": str(data_root),
                "used_gb": round(du.used / 2**30, 1),
                "total_gb": round(du.total / 2**30, 1),
            }
        )
    except Exception:  # noqa: BLE001
        pass
    return {
        "cpu_pct": psutil.cpu_percent(interval=None),
        # Available memory accounts for reclaimable caches consistently across platforms.
        # MPS reports this same system pool, so both tiles use one snapshot and definition.
        "ram": {"used_mb": round((vm.total - vm.available) / 2**20), "total_mb": round(vm.total / 2**20)},
        "disks": disks,
        "gpus": gpu_info(include_unavailable=True, system_memory=vm),
    }


@router.get("/health", response_model=m.Health, response_model_exclude_unset=True)
def health(c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    try:
        import torch

        torch_v, cuda, hip = torch.__version__, torch.version.cuda, getattr(torch.version, "hip", None)
    except Exception:  # noqa: BLE001
        torch_v, cuda, hip = None, None, None
    devices = gpu_info()
    return {
        "version": ypuddin.__version__,
        "api_version": ypuddin.API_VERSION,
        "torch": torch_v,
        "cuda": cuda,
        "hip": hip,
        "hip_available": any(g["kind"] in ("dtk", "rocm") for g in devices),
        "mps": any(g["kind"] == "mps" for g in devices),
        "gpus": [
            {
                "index": g["index"],
                "kind": g["kind"],
                "name": g["name"],
                "total_mb": g["mem_total_mb"],
                "hip_runtime": g.get("hip_runtime"),
            }
            for g in devices
        ],
        "families": available_families(),
    }


@router.get("/system/stats", response_model=m.SystemStats, response_model_exclude_unset=True)
def stats(c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    return system_stats(c.data_root)


@router.get("/system/info", response_model=m.SystemInfo, response_model_exclude_unset=True)
def info() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    import torch

    from ypuddin.runtime_profiles import current_profile

    mods = {}
    for name in ("torch", "transformers", "safetensors", "pydantic", "fastapi"):
        try:
            mods[name] = version(name)
        except PackageNotFoundError:
            mods[name] = None
    try:
        mods["nvidia-ml-py"] = version("nvidia-ml-py")
    except PackageNotFoundError:
        mods["nvidia-ml-py"] = None
    profile = current_profile()
    cuda_available = (
        not profile.endswith("-cpu")
        and profile != "macos-mps"
        and any(gpu.get("cuda_available") for gpu in gpu_info())
    )
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": mods,
        "ypuddin": ypuddin.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": cuda_available,
        "hip": getattr(torch.version, "hip", None),
        "hip_available": bool(getattr(torch.version, "hip", None) and cuda_available),
    }


# --------------------------------------------------------------------------- families
_FAMILY_INFO: dict[str, dict[str, Any]] = {}


def family_info(name: str, layers: Callable[[str], dict[str, Any]] | None = None) -> dict[str, Any]:
    """Everything a UI needs to render a family: presets (with matched-layer counts on the official geometry),
    capabilities, valid text modes, sampling defaults, latent alignment and the weight files it expects.

    ``layers`` gives the layer counts; the service measures them in a GPU-free child process
    (``family_geometry``). Without it they are measured here, which imports the model libraries."""
    if name in _FAMILY_INFO:
        return _FAMILY_INFO[name]
    from ypuddin.config.training_rules import training_capabilities
    from ypuddin.models import get_family

    from .family_geometry import measure

    fam = get_family(name)
    spec = fam.spec
    geometry = (layers or measure)(name)
    family_presets = fam.presets()
    # Explain Krea2's wildcard in the help response without changing the training preset.
    presets = [
        {
            "name": pname,
            "description": preset.description,
            "include": (
                list(family_presets["attn-mlp-text"].include)
                + ["first", "last.linear", "tmlp.*", "tproj.1"]
                if name == "krea2" and pname == "all-linear"
                else list(preset.include)
            ),
            "exclude": list(preset.exclude),
            **geometry["presets"][pname],
        }
        for pname, preset in family_presets.items()
    ]
    text_modes = ["auto", "cached"] + (["online"] if "online_text" in spec.capabilities else [])
    info = {
        "name": spec.name,
        "label": spec.label or spec.name,
        "architecture": spec.architecture,
        "objective": spec.objective,
        "attention_backends": list(spec.attention_backends),
        "checkpointing_modes": list(spec.checkpointing_modes),
        "sampling_samplers": list(spec.sampling_samplers),
        "sampling_schedulers": list(spec.sampling_schedulers),
        "objective_timestep_sampling": list(spec.objective_timestep_sampling),
        "objective_weighting": list(spec.objective_weighting),
        "adapter_prefix": spec.adapter_prefix,
        "capabilities": sorted(spec.capabilities),
        "caption_formats": list(spec.caption_formats),
        "caption_content_types": list(spec.caption_content_types) if "json" in spec.caption_formats else ["text"],
        "native_caption_types": list(spec.native_caption_types) if "json" in spec.caption_formats else [],
        "text_modes": text_modes,
        "training_capabilities": training_capabilities(name),
        "presets": presets,
        "default_preset": fam.default_preset(),
        "sampling": {
            "steps": spec.sampling.steps,
            "cfg": spec.sampling.cfg,
            "shift": spec.sampling.shift,
            "sampler": spec.sampling.sampler,
            "guidance": spec.sampling.guidance,
        },
        "latent": {
            "channels": spec.latent.channels,
            "stride": spec.latent.stride,
            "patch": spec.latent.patch,
            "align": spec.latent.align,
        },
        "text_max_len": spec.text.max_len,
        "weights": [
            {
                "field": f,
                "label": lbl,
                "hint": hint,
                "kind": f.removesuffix("_path"),
                "required": f not in spec.optional_weights,
                "downloadable": f not in spec.directory_only_weights,
            }
            for f, lbl, hint in spec.weights
        ],
        "linear_modules": geometry["linear_modules"],
    }
    if not geometry.get("transient"):  # counts missing only until the next measurement
        _FAMILY_INFO[name] = info
    return info


# The package each attention backend needs in the service environment.
_ATTENTION_PACKAGES = {
    "xformers": "xformers",
    "flash_attn": "flash-attn",
    "sage": "sageattention",
    "metal_flash": "mtlattn",
}


def unavailable_options() -> dict[str, dict[str, str]]:
    """Choices this environment cannot run because their package is missing, by field and option."""
    import importlib.util
    from importlib import metadata

    from ypuddin.optim.factory import optimizer_packages
    from ypuddin.runtime_compile import triton_installed

    from .metal_attention_catalog import VERSION as METAL_ATTENTION_VERSION

    attention: dict[str, str] = {}
    for option, package in _ATTENTION_PACKAGES.items():
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            attention[option] = "not_installed"
            continue
        if option == "metal_flash" and version != METAL_ATTENTION_VERSION:
            attention[option] = "wrong_version"
    optimizers = {
        key: "not_installed"
        for key, package in optimizer_packages().items()
        if importlib.util.find_spec(package) is None
    }
    # Compiling the model needs Triton; triton-windows and the DTK build import as triton too.
    compiling = {} if triton_installed() else {"true": "not_installed"}
    return {
        field: options
        for field, options in (("model.attention", attention), ("optimizer.type", optimizers), ("memory.compile", compiling))
        if options
    }


def runtime_family_info(
    name: str,
    unavailable: dict[str, dict[str, str]] | None = None,
    layers: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    from ypuddin.runtime_profiles import current_profile

    profile = current_profile()
    system = profile.split("-", 1)[0] if profile != "legacy" else sys.platform
    runtime_platform = (
        "windows" if system in {"windows", "win32"} else "macos" if system in {"macos", "darwin"} else "linux"
    )
    if profile == "legacy":
        import torch

        backend = (
            "cuda"
            if torch.version.cuda or getattr(torch.version, "hip", None)
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        runtime_backend = "hip" if getattr(torch.version, "hip", None) else backend
    else:
        backend = (
            "cuda" if profile.endswith(("-cuda", "-dtk")) else "mps" if profile.endswith("-mps") else "cpu"
        )
        runtime_backend = "hip" if profile == "linux-dtk" else backend
    allowed = {"auto", "sdpa"}
    allowed.update(
        {"xformers", "flash_attn", "sage"}
        if backend == "cuda"
        else {"metal_flash"}
        if backend == "mps"
        else set()
    )
    info = family_info(name) if layers is None else family_info(name, layers)
    return {
        **info,
        "runtime_backend": runtime_backend,
        "runtime_platform": runtime_platform,
        "attention_backends": [option for option in info["attention_backends"] if option in allowed],
        "unavailable_options": unavailable_options() if unavailable is None else unavailable,
    }


def family_layers(request: Request) -> Any:
    """The service's layer counts, measured outside this process (see ``family_geometry``)."""
    geometry = getattr(request.app.state, "family_geometry", None)
    return geometry.layers if geometry is not None else None


@router.get("/families", response_model=list[m.FamilyInfo], response_model_exclude_unset=True)
def list_families(layers: Any = Depends(family_layers)) -> list[dict[str, Any]]:
    unavailable = unavailable_options()
    return [runtime_family_info(n, unavailable, layers) for n in available_families()]


@router.get("/families/{name}", response_model=m.FamilyInfo, response_model_exclude_unset=True)
def get_family_info(name: str, layers: Any = Depends(family_layers)) -> dict[str, Any]:
    if name not in available_families():
        raise NotFound(f"unknown model family {name!r}")
    return runtime_family_info(name, layers=layers)


# --------------------------------------------------------------------------- settings / fs
@router.get("/settings", response_model=m.Settings, response_model_exclude_unset=True)
def get_settings(c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    result = c.settings()
    if pending := c.pending_data_root():
        result["paths"]["data_root"] = pending
    return result


@router.post("/settings/downloads/probe", response_model=m.DownloadSourcesProbe)
def probe_download_sources(c: ServiceContext = Depends(ctx)):
    from ypuddin.package_sources import probe_sources

    from .download_sources import probe_options

    return probe_sources(force=True, **probe_options(c))


@router.put("/settings", response_model=m.Settings, response_model_exclude_unset=True)
def put_settings(patch: dict[str, Any], c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    try:
        result = c.save_settings(patch)
        if "cache" in patch or "cache_dir" in patch.get("paths", {}):
            try:
                c.thumbnails.manage()
            except OSError as exc:
                raise ApiError(
                    f"设置已保存，但无法整理缩略图缓存：{exc}", code="thumbnails.cleanup_failed"
                ) from exc
        if pending := c.pending_data_root():
            result["paths"]["data_root"] = pending
        return result
    except (ValueError, TypeError, KeyError) as exc:
        raise ApiError(str(exc), code="settings.invalid") from exc


@router.get("/cache/thumbnails", response_model=m.ThumbnailCacheStatus)
def thumbnail_cache(c: ServiceContext = Depends(ctx)):
    try:
        return c.thumbnails.manage()
    except OSError as exc:
        raise ApiError(f"无法读取缩略图缓存：{exc}", code="thumbnails.unavailable") from exc


@router.delete("/cache/thumbnails", response_model=m.ThumbnailCacheStatus)
def clear_thumbnail_cache(c: ServiceContext = Depends(ctx)):
    try:
        return c.thumbnails.manage(clear=True)
    except OSError as exc:
        raise ApiError(f"无法清理缩略图缓存：{exc}", code="thumbnails.cleanup_failed") from exc


@router.get("/storage/usage", response_model=m.StorageUsage)
def storage_usage(refresh: bool = False, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    """The last scan of the studio's disk use, or a new one after a few minutes or when asked."""
    from .storage_usage import storage_usage as usage

    return usage(c, refresh=refresh)


@router.get("/settings/storage-defaults", response_model=m.StorageDefaults)
def storage_defaults(
    output_mode: Literal["project", "custom"] | None = None,
    output_dir: str | None = None,
    data_root: str | None = None,
    c: ServiceContext = Depends(ctx),
) -> dict[str, dict[str, str]]:
    from .job_layout import records_dir, resume_dir, samples_dir

    settings = c.settings()["paths"]
    root = Path(data_root).expanduser().resolve() if data_root else c.data_root
    projects = root / "project"
    version = projects / "{project_id}" / "v{version}"
    if (output_mode or settings["output_mode"]) == "custom":
        outputs = Path(output_dir or settings["output_dir"]).expanduser().resolve()
        output = outputs / "{project_id}" / "v{version}" / "{job_id}"
    else:
        outputs = projects
        output = version / "output" / "{job_id}"
    environment = Path(__file__).resolve().parents[2] / "environment"
    # The same layout jobs are created with: products in output/, everything else in jobs/<job>/.
    return {
        "bootstrap_env_dir": {"path": str(environment), "browse_root": str(environment)},
        "output_dir": {"path": str(output), "browse_root": str(outputs)},
        "state_dir": {"path": str(resume_dir(version, "{job_id}")), "browse_root": str(projects)},
        "samples_dir": {"path": str(samples_dir(version, "{job_id}")), "browse_root": str(projects)},
        "logs_dir": {"path": str(records_dir(version, "{job_id}")), "browse_root": str(projects)},
    }


@router.get("/fs/browse-root", response_model=m.BrowseRoot)
def browse_root(
    field: str,
    project_id: str | None = None,
    version_id: str | None = None,
    output_dir: str | None = None,
    custom_dir: str | None = None,
    c: ServiceContext = Depends(ctx),
) -> dict[str, str]:
    paths = c.settings()["paths"]
    output = c.job_output_dir(project_id, version_id, "{job_id}", output_dir).parent
    # Resume points and logs live in each job's folder under jobs/, apart from the products.
    records = c.records_root(project_id, version_id) if project_id else output
    if field == "checkpoint.resume" and custom_dir:
        root = Path(custom_dir).expanduser().resolve()
    elif field in {"checkpoint.state_dir", "checkpoint.resume", "settings.state_dir"}:
        root = Path(paths["state_dir"]) if paths.get("state_dir") else records
    elif field in {"sampling.output_dir", "settings.samples_dir"}:
        root = (
            Path(paths["samples_dir"])
            if paths.get("samples_dir")
            else c.samples_dir(project_id, version_id)
            if project_id
            else output / "samples"
        )
    elif field in {"logging.events_path", "logging.output_dir", "settings.logs_dir"}:
        root = Path(paths["logs_dir"]) if paths.get("logs_dir") else records
    elif field == "dataset.cache_dir":
        root = c.cache_dir(project_id, version_id)
    elif field in {"checkpoint.output_dir", "adapter.resume_weights", "training.resume_weights"}:
        root = output
    else:
        raise ApiError("unknown path setting", code="fs.field", status=422)
    return {"path": str(root)}


@router.get("/fs/list", response_model=m.FsList, response_model_exclude_unset=True)
def fs_list(path: str = "", c: ServiceContext = Depends(ctx), allow_missing: bool = False) -> dict[str, Any]:
    p = Path(path).expanduser() if path else c.data_root
    if not p.exists() and allow_missing:
        ancestor = p.parent
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if ancestor.is_dir():
            return {"path": str(p), "parent": str(ancestor), "entries": [], "exists": False}
    if not p.exists() or not p.is_dir():
        raise NotFound(f"directory not found: {p}", code="fs.not_found")
    entries = []
    try:
        for child in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if child.name.startswith("."):
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            entries.append(
                {
                    "name": child.name,
                    "is_dir": child.is_dir(),
                    "size": st.st_size if child.is_file() else None,
                    "mtime": st.st_mtime,
                }
            )
    except PermissionError as e:
        raise ApiError(str(e), code="fs.permission", status=403) from e
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "entries": entries[:2000]}


# --------------------------------------------------------------------------- schema / config / plan
@router.get("/schema/train")
def schema_train() -> dict[str, Any]:
    return TrainConfig.json_schema()


@router.get("/config/defaults", response_model=TrainConfig)
def config_defaults(
    family: Literal["anima", "krea2", "sdxl", "flux2", "flux3", "moss_image", "toy"] | None = None,
    c: ServiceContext = Depends(ctx),
) -> dict[str, Any]:
    from .environment import environment_attention_default

    if family is not None:
        from .family_config import initial_family_config

        return initial_family_config(c, family)
    defaults = TrainConfig().to_dict()
    defaults["adapter"]["dora_compute_mode"] = "comfyui"
    defaults["model"]["attention"] = environment_attention_default(c)
    return defaults


class ConfigImportBody(BaseModel):
    text: str
    format: Literal["toml", "json"] = "toml"
    kind: Literal["config", "preset"] = "config"


class ConfigExportBody(BaseModel):
    config: dict[str, Any]
    format: Literal["toml", "json"] = "toml"
    kind: Literal["config", "preset"] = "config"
    editor_defaults: bool = False


class ConfigText(BaseModel):
    text: str


def _validated_or_error(raw: dict[str, Any], *, preset: bool = False) -> TrainConfig:
    cfg, errors = _validate(raw, preset=preset)
    if cfg is None:
        raise ApiError("invalid config", code="config.invalid", details={"errors": errors})
    return cfg


@router.post("/config/import", response_model=TrainConfig)
def config_import(body: ConfigImportBody) -> Any:
    from fastapi.responses import JSONResponse

    from ypuddin.config.export import (
        project_config_for_export,
        project_config_for_storage,
        public_config_dict,
    )
    from ypuddin.config.io import parse_toml

    try:
        raw = json.loads(body.text) if body.format == "json" else parse_toml(body.text)
    except ValueError as exc:
        raise ApiError(str(exc), code="config.parse") from exc
    if not isinstance(raw, dict):
        raise ApiError("config must be an object", code="config.invalid")
    cfg = _validated_or_error(raw, preset=body.kind == "preset")
    if cfg.checkpoint.resume:
        value = public_config_dict(cfg)
    elif body.kind == "preset":
        value = project_config_for_storage(raw, partial=True)
    else:
        value = project_config_for_export(cfg)
    # Response-model defaults must not put inactive fields back into the recipe.
    return JSONResponse(value)


@router.post("/config/export", response_model=ConfigText)
def config_export(body: ConfigExportBody) -> dict[str, str]:
    from ypuddin.config.export import project_config_for_export
    from ypuddin.train.native_resolution import clear_native_vram_resolution
    from ypuddin.train.resolution_reference import clear_resolution_reference

    raw = body.config
    checkpoint = raw.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("resume"):
        raw = clear_native_vram_resolution(raw)
        raw = clear_resolution_reference(raw)
    cfg = _validated_or_error(raw, preset=body.kind == "preset")
    exported = project_config_for_export(
        raw if body.kind == "preset" else cfg,
        omit_default_nulls=True if body.kind == "preset" and body.editor_defaults else None,
    )
    return {
        "text": dump_toml(exported, null_mode="preset" if body.kind == "preset" else "config")
        if body.format == "toml"
        else json.dumps(exported, ensure_ascii=False, indent=2)
    }


class ConfigBody(GpuSelection):
    config: dict[str, Any]
    dataset_ids: list[str] | None = None
    project_id: str | None = None
    version_id: str | None = None


def _scoped_config(body: ConfigBody, c: ServiceContext) -> dict[str, Any]:
    if body.version_id and not body.project_id:
        raise ApiError("version_id requires project_id", code="version.project_required", status=422)
    if body.project_id:
        from .output_binding import bind_output_name
        from .source_roles import normalize_source_roles

        config = normalize_source_roles(c, body.project_id, body.config, body.version_id)
        return bind_output_name(c, body.project_id, config, body.version_id)
    return body.config


def _validate(config: dict[str, Any], *, preset: bool = False) -> tuple[TrainConfig | None, list[dict[str, Any]]]:
    from pydantic import ValidationError

    from ypuddin.config.export import project_config_for_storage
    from ypuddin.config.issues import validation_issues

    try:
        return TrainConfig.model_validate(project_config_for_storage(config, partial=preset), context={"preset": preset}), []
    except ValidationError as e:
        return None, validation_issues(e)


@router.post("/config/validate", response_model=m.ValidateResult, response_model_exclude_unset=True)
def config_validate(body: ConfigBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    cfg, errors = _validate(_scoped_config(body, c))
    return {"ok": cfg is not None, "errors": errors, "warnings": []}


@router.post("/config/inspect", response_model=m.ConfigInspection)
def config_inspect(body: ConfigBody) -> dict[str, Any]:
    from ypuddin.config.inspection import inspect_config

    return inspect_config(body.config)


def _plan_model_errors(family, model, c: ServiceContext) -> list[str]:
    if family.spec.name != "moss_image" or not model.dit_path:
        return family.validate_config(model)
    from ypuddin.moss_singlefile import BASE_BF16_SHA256, is_fused_singlefile

    from .model_inspection import _moss_path
    from .model_recommendations import cached_sha256
    from .moss_image_components import admission_error

    path = _moss_path(Path(model.dit_path), c.is_allowed)
    if not is_fused_singlefile(path):
        return family.validate_config(model)

    def identity_error():
        if error := admission_error(c, path, "dit"):
            return error
        if cached_sha256(c, path) != BASE_BF16_SHA256:
            return "MOSS-Image 缺少可用校验记录，需重新导入校验。"
        return None

    if error := identity_error():
        return [error]
    errors = family.validate_config(model, authenticate=False)
    if error := identity_error():
        errors.append(error)
    return errors


@router.post("/plan", response_model=m.Plan, response_model_exclude_unset=True)
def config_plan(body: ConfigBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    # plan keeps full validation errors while previewing independently valid data fields.
    from ypuddin.config.export import project_config_for_storage

    cfg = project_config_for_storage(_scoped_config(body, c))
    from ypuddin.train.native_resolution import clear_native_vram_resolution
    from ypuddin.train.resolution_reference import clear_resolution_reference

    checkpoint = cfg.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("resume"):
        cfg = clear_native_vram_resolution(cfg)
        cfg = clear_resolution_reference(cfg)
        if isinstance(cfg.get("dataset"), dict) and cfg["dataset"].get("resolution_mode") == "native":
            cfg = {**cfg, "dataset": {
                **cfg["dataset"],
                "native_batching_version": 3 if cfg["dataset"].get("native_batch_mode") == "area" else 2,
            }}
    if body.dataset_ids is not None:
        from .routes_work import _get_dataset

        roots = []
        for dataset_id in body.dataset_ids:
            row = _get_dataset(c, dataset_id)
            if (body.project_id and row["project_id"] != body.project_id) or (
                body.version_id and row.get("version_id") != body.version_id
            ):
                raise ApiError(
                    "dataset does not belong to this project version", code="dataset.scope", status=422
                )
            roots.append(Path(row["path"]).expanduser().resolve())
        selected_roots: list[Path] = []
        for root in sorted(set(roots), key=lambda path: (len(path.parts), str(path))):
            if not any(root.is_relative_to(parent) for parent in selected_roots):
                selected_roots.append(root)

        def intersections(source: dict[str, Any]) -> list[dict[str, Any]]:
            if not isinstance(source, dict) or not isinstance(source.get("path"), str):
                return [source]  # Preserve malformed fields for normal config validation.
            path = Path(source["path"]).expanduser().resolve()
            if any(path.is_relative_to(root) for root in selected_roots):
                return [source]
            narrowed = []
            for root in selected_roots:
                if not root.is_relative_to(path):
                    continue
                prefix = root.relative_to(path).as_posix()
                if any(prefix == directory or prefix.startswith(directory + "/") for directory in source.get("excluded_dirs", [])):
                    continue
                narrowed.append({
                    **source, "path": str(root),
                    **{key: [value[len(prefix) + 1:] for value in source.get(key, []) if value.startswith(prefix + "/")]
                       for key in ("excluded_files", "excluded_dirs") if key in source},
                })
            return narrowed

        # A folder preview uses its configured repeats and overrides, without
        # counting other folders in the version's training or validation sources.
        cfg = {
            **cfg,
            **{
                section: {
                    **cfg.get(section, {}),
                    "sources": [
                        selected
                        for source in cfg.get(section, {}).get("sources", [])
                        for selected in intersections(source)
                    ],
                }
                for section in ("dataset", "validation")
            },
        }
    gpus = gpu_info()
    loop = cfg.get("loop")
    requested_count = loop.get("gpu_count", 1) if isinstance(loop, dict) else 1
    requested_count = requested_count if type(requested_count) is int and requested_count > 0 else 1
    gpu_error = selection_error(body.gpu_devices, requested_count, gpus)
    dataset = cfg.get("dataset")
    prefer_available = (
        isinstance(dataset, dict)
        and dataset.get("resolution_mode") == "native"
        and dataset.get("native_max_pixels_mode") == "auto_vram"
        and dataset.get("native_max_pixels_resolved") is None
        and not (isinstance(checkpoint, dict) and checkpoint.get("resume"))
    )
    selected = planning_devices(
        gpus, requested_count, [] if gpu_error else body.gpu_devices, prefer_available=prefer_available,
    )
    result = make_plan(
        cfg,
        index_db_path=c.service_cache_dir("index") / "index.sqlite",
        validate_model=lambda family, model: _plan_model_errors(family, model, c),
        **planning_memory(selected),
    )
    from .memory_fit import (
        admission_estimate,
        host_memory_error,
        training_vram_warning,
        waiting_training_vram_warning,
    )
    from .supervisor import training_device_error

    distributed = result.get("distributed") or {}
    count = distributed.get("world_size", 1)
    if gpu_error:
        result["errors"].append({"loc": "gpu_devices", "msg": gpu_error})
        result["ok"] = False
    device_error = training_device_error(count, gpus, strategy=distributed.get("strategy", "ddp"))
    if device_error:
        result["errors"].append({"loc": "loop.gpu_count", "msg": device_error})
        result["ok"] = False
    if c.db.get_kv("queue.settings", {}).get("memory_admission", True) and (
        issue := host_memory_error((result.get("memory") or {}).get("host_memory_mb_estimate"), psutil.virtual_memory().available / 2**20)
    ):
        result["errors"].append(issue)
        result["ok"] = False
    estimate = admission_estimate(result.get("memory") or {})
    devices = c.supervisor.planned_training_devices(gpus, requested_count, body.gpu_devices)
    result["warnings"] = [item for item in result["warnings"] if item.get("code") != "vram.tight"]
    warning = training_vram_warning(estimate, devices)
    if not devices and not body.gpu_devices and not device_error:
        warning = waiting_training_vram_warning(estimate, gpus, requested_count)
    if warning:
        result["warnings"].append(warning)
    if not result["ok"]:
        result["resolution_reference"] = None
    return result


# --------------------------------------------------------------------------- presets
def _preset_dir(c: ServiceContext) -> Path:
    d = c.data_root / "presets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _preset_row(name: str, data: dict[str, Any], builtin: bool, updated_at: float | None) -> dict[str, Any]:
    return {
        "name": name,
        "description": data.get("description", ""),
        "config": normalize_legacy_intervals(data.get("config", {})),
        "builtin": builtin,
        "updated_at": updated_at,
    }


@router.get("/presets", response_model=list[m.Preset], response_model_exclude_unset=True)
def list_presets(c: ServiceContext = Depends(ctx)) -> list[dict[str, Any]]:
    out = []
    for f in sorted(_preset_dir(c).glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        out.append(_preset_row(f.stem, data, False, f.stat().st_mtime))
    return out


class PresetBody(BaseModel):
    name: str
    description: str = ""
    config: dict[str, Any]


_preset_lock = threading.RLock()


def _preset_path(name: str, c: ServiceContext) -> Path:
    reserved = {"con", "prn", "aux", "nul"} | {
        f"{prefix}{i}" for prefix in ("com", "lpt") for i in range(1, 10)
    }
    if len(name) > 128 or not name.replace("-", "").replace("_", "").isalnum() or name.casefold() in reserved:
        raise ApiError("preset name must be 1–128 letters or numbers with - or _", code="preset.bad_name")
    return _preset_dir(c) / f"{name}.json"


def _merge_preset_config(base: dict[str, Any], fragment: dict[str, Any]) -> dict[str, Any]:
    from ypuddin.config.optimizer_rules import optimizer_key, optimizer_policy

    optimizer = fragment.get("optimizer")
    previous = base.get("optimizer")
    if (
        isinstance(optimizer, dict) and isinstance(optimizer.get("type"), str)
        and optimizer_key(optimizer["type"]) in {"muon", "emosens"}
        and not (isinstance(previous, dict) and optimizer_key(str(previous.get("type", ""))) == optimizer_key(optimizer["type"]))
    ):
        # Let the selected optimizer supply missing defaults and migrate explicit args.
        previous = dict(previous) if isinstance(previous, dict) else {}
        for path in optimizer_policy(optimizer["type"]).get("defaults", {}):
            previous.pop(path.removeprefix("optimizer."), None)
        previous.pop("args", None)
        base = {**base, "optimizer": previous}
    return deep_merge(base, fragment)


def _write_preset(name: str, body: PresetBody, c: ServiceContext, *, create: bool) -> dict[str, Any]:
    from ypuddin.config.export import project_config_for_storage
    from ypuddin.config.io import preserve_legacy_dora

    path = _preset_path(name, c)
    # Validate partial presets against the appropriate family without persisting
    # expanded defaults or requiring any project data/model files to exist.
    from .family_config import initial_family_config

    family = (
        body.config.get("model", {}).get("family", "anima")
        if isinstance(body.config.get("model", {}), dict)
        else "anima"
    )
    if not isinstance(family, str):
        raise ApiError(
            "invalid config",
            code="config.invalid",
            details={"errors": [{"loc": "model.family", "msg": "family must be a string"}]},
        )
    from ypuddin.train.native_resolution import clear_native_vram_resolution
    from ypuddin.train.resolution_reference import clear_resolution_reference

    fragment = normalize_legacy_intervals(
        clear_resolution_reference(clear_native_vram_resolution(preserve_legacy_dora(body.config)))
    )
    fragment = project_config_for_storage(fragment, partial=True)
    validated = _validated_or_error(_merge_preset_config(initial_family_config(c, family), fragment), preset=True)
    from ypuddin.config.optimizer_rules import canonical_optimizer_fragment

    config = dict(fragment)
    if isinstance(fragment.get("optimizer"), dict):
        config["optimizer"] = canonical_optimizer_fragment(fragment, validated.to_dict())["optimizer"]
    config = project_config_for_storage(config, partial=True)
    with _preset_lock:
        collision = next(
            (f for f in path.parent.glob("*.json") if f.stem.casefold() == name.casefold()), None
        )
        if create and collision is not None:
            raise ApiError("a preset with this name already exists", code="preset.duplicate", status=409)
        if not create and (collision is None or collision.name != path.name):
            raise NotFound(f"preset {name} not found", code="preset.not_found")
        data = {"description": body.description, "config": config}
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", dir=path.parent, prefix=".preset-", suffix=".tmp", encoding="utf-8", delete=False
            ) as handle:
                temporary = handle.name
                json.dump(data, handle, indent=2, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                Path(temporary).unlink(missing_ok=True)
        return _preset_row(name, data, False, path.stat().st_mtime)


@router.post("/presets", response_model=m.Preset, response_model_exclude_unset=True)
def create_preset(body: PresetBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    return _write_preset(body.name, body, c, create=True)


@router.get("/presets/{name}", response_model=m.Preset, response_model_exclude_unset=True)
def get_preset(name: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    f = _preset_path(name, c)
    if not f.exists():
        raise NotFound(f"preset {name} not found", code="preset.not_found")
    return _preset_row(name, json.loads(f.read_text(encoding="utf-8")), False, f.stat().st_mtime)


@router.put("/presets/{name}", response_model=m.Preset, response_model_exclude_unset=True)
def put_preset(name: str, body: PresetBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    return _write_preset(name, body, c, create=False)


@router.delete("/presets/{name}", response_model=m.Ok, response_model_exclude_unset=True)
def delete_preset(name: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    f = _preset_path(name, c)
    with _preset_lock:
        if not f.exists():
            raise NotFound(f"preset {name} not found", code="preset.not_found")
        f.unlink()
    return {"ok": True}


@router.post("/presets/{name}/resolve")
def resolve_preset(name: str, body: ConfigBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    """Overlay ``body.config`` on the preset and return the fully resolved config (+ TOML)."""
    from ypuddin.config.export import project_config_for_export, public_config_dict
    from ypuddin.train.native_resolution import clear_native_vram_resolution
    from ypuddin.train.resolution_reference import clear_resolution_reference

    preset = get_preset(name, c)
    raw = normalize_legacy_intervals(body.config)
    checkpoint = raw.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("resume"):
        raw = clear_native_vram_resolution(raw)
        raw = clear_resolution_reference(raw)
    overlay = _merge_preset_config(normalize_legacy_intervals(
        clear_resolution_reference(clear_native_vram_resolution(preset["config"]))
    ), raw)
    merged = _merge_preset_config(TrainConfig().to_dict(), overlay)
    dataset, checkpoint = merged.get("dataset"), merged.get("checkpoint")
    if (
        isinstance(dataset, dict) and dataset.get("resolution_mode") == "native"
        and isinstance(checkpoint, dict) and checkpoint.get("resume")
    ):
        for key in ("native_batching_version", "native_batch_mode"):
            if key not in overlay.get("dataset", {}):
                dataset.pop(key, None)
    cfg, errors = _validate(merged)
    return {
        "ok": cfg is not None,
        "errors": errors,
        "config": (public_config_dict(cfg) if cfg.checkpoint.resume else project_config_for_export(cfg)) if cfg else merged,
        "toml": dump_toml(cfg, for_export=True) if cfg else None,
    }


@router.post("/config/import-toml", response_model=m.ValidateResult, response_model_exclude_unset=True)
def import_toml(body: dict[str, str]) -> dict[str, Any]:
    import tempfile

    from ypuddin.config.export import project_config_for_export, public_config_dict

    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False, encoding="utf-8") as f:
        f.write(body.get("toml", ""))
        path = f.name
    try:
        data = read_config_file(path)
    finally:
        Path(path).unlink(missing_ok=True)
    cfg, errors = _validate(data)
    value = (public_config_dict(cfg) if cfg.checkpoint.resume else project_config_for_export(cfg)) if cfg else data
    return {"ok": cfg is not None, "errors": errors, "warnings": [], "config": value}


# --------------------------------------------------------------------------- models
class ModelBody(BaseModel):
    family: Literal["anima", "krea2", "sdxl", "flux2", "flux3", "moss_image", "toy", "tagger"]
    kind: Literal["dit", "text_encoder", "text_encoder_2", "vae", "tokenizer", "tagger"]
    path: str
    processor_path: str | None = None
    dtype: str | None = None
    is_default: bool = False
    purpose: Literal["training", "inference"] | None = None
    variant: Literal["raw", "turbo"] | None = None

    @model_validator(mode="before")
    @classmethod
    def active_family(cls, values):
        if isinstance(values, dict) and values.get("family") == "flux":
            from .model_inspection import FLUX1_RETIRED_REASON

            raise ValueError(FLUX1_RETIRED_REASON)
        return values


def _check_model_admission(
    path: Path, family: str, kind: str, c: ServiceContext, *, detected=None, processor_path=None
) -> None:
    from .model_inspection import inspect_model, training_rejection

    if reason := training_rejection({}, family):
        raise ApiError(reason, code="model.unsupported", status=422)
    if family == "moss_image":
        from ypuddin.moss_singlefile import is_fused_singlefile, validate_fused_singlefile

        from .model_inspection import check_moss_paths
        from .model_recommendations import component_metadata

        try:
            if kind == "dit" and is_fused_singlefile(path):
                checked = check_moss_paths(path, kind, c.is_allowed)[kind]
                validate_fused_singlefile(checked)
                return
            from ypuddin.models.moss_image.latent import MOSSImageLatent
            from ypuddin.models.moss_image.loading import transformer_config
            from ypuddin.models.moss_image.text import MOSSImageText

            processor = (processor_path or component_metadata(c, path).get("processor_path")
                         if kind == "text_encoder" else None)
            complete = kind == "dit" and path.is_dir() and (path / "transformer").is_dir()
            parts = check_moss_paths(path, kind, c.is_allowed, tokenizer_path=processor, complete=complete)
            if kind == "text_encoder":
                MOSSImageText.validate_paths(parts[kind], parts["tokenizer"])
                return
            if kind == "tokenizer":
                return
            if kind == "vae":
                MOSSImageLatent.validate_path(parts[kind])
                return
            if not complete:
                transformer_config(parts[kind])
                return
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            raise ApiError(str(error), code="model.component", status=422) from error
    if family == "flux3":
        if kind not in {"dit", "vae", "text_encoder", "tokenizer"}:
            raise ApiError("FLUX.3 不使用第二文本编码器。", code="model.component", status=422)
        if kind in {"text_encoder", "tokenizer"}:
            from .model_inspection import check_flux3_processor
            from .model_recommendations import component_metadata

            try:
                processor = Path(processor_path or component_metadata(c, path).get("processor_path")
                                 or (path if path.is_dir() else path.parent)).resolve()
                if not c.is_allowed(processor):
                    raise ValueError("processor path is outside allowed storage roots")
                check_flux3_processor(processor, c.is_allowed)
                if kind == "text_encoder" and path.is_file():
                    from ypuddin.models.flux3.text import Flux3Text

                    Flux3Text.validate_paths(path, processor)
                    return
            except (ValueError, OSError) as error:
                raise ApiError(str(error), code="model.component", status=422) from error
    if family == "flux2" and kind == "text_encoder" and path.is_file():
        from ypuddin.models.flux2.single_text import text_config

        try:
            text_config(path)
        except (ValueError, OSError) as error:
            raise ApiError(str(error), code="model.component", status=422) from error
    if family in {"flux2", "flux3", "moss_image"} and not (path.is_dir() or path.suffix.lower() == ".safetensors"):
        raise ApiError(
            "Klein 组件仅支持 safetensors 权重或完整本地 HF 目录。", code="model.component", status=422
        )
    if family == "tagger" or not (path.is_dir() or path.suffix.lower() == ".safetensors"):
        return
    if family not in {"flux2", "flux3", "moss_image"} and path.is_file():
        from .model_recommendations import RECOMMENDATIONS, cached_sha256

        # A stat-valid SHA-256 proof already identifies the exact catalog weights.
        # Repeated recommendation use need not reopen their multi-GB model file.
        digest = cached_sha256(c, path)
        if digest is not None and any(
            entry.family == family and entry.kind == kind and entry.sha256 == digest
            for entry in RECOMMENDATIONS
        ):
            return
    if detected is None:
        try:
            detected = inspect_model(path, allowed=c.is_allowed)
        except (ValueError, OSError, OverflowError, ImportError, RuntimeError) as error:
            if family in {"flux2", "flux3", "moss_image"}:
                raise ApiError(
                    f"Cannot inspect model component: {error}", code="model.inspect", status=422
                ) from error
            return  # Preserve manual registration for existing non-FLUX formats.
    if reason := training_rejection(detected, family):
        raise ApiError(reason, code="model.unsupported", status=422)
    if family in {"flux2", "flux3", "moss_image"} and (
        detected["kind"] != kind or kind != "tokenizer" and family not in detected["family_candidates"]
    ):
        raise ApiError(
            f"未识别到与 {'MOSS-Image Base' if family == 'moss_image' else 'FLUX.3 Image Klein Base' if family == 'flux3' else 'FLUX.2 Klein'} 兼容的组件，请保留完整配置并选择对应组件。",
            code="model.component",
            status=422,
        )


def _model_row(r: dict[str, Any], c: ServiceContext) -> dict[str, Any]:
    # Header inspections are reused while the files are unchanged: the list is polled.
    from .model_recommendations import component_metadata, component_source_download, model_display_name
    from .model_status import remembered, signature

    p = Path(r["path"])
    scope = tuple(map(str, c.allowed_roots))
    projected = {**r, "exists": p.exists(), "is_default": bool(r["is_default"])}
    projected["display_name"] = model_display_name(c, r)
    metadata = component_metadata(c, p)
    projected["processor_path"] = metadata.get("processor_path")
    projected["source_download_id"] = component_source_download(c, p)
    if r["family"] == "moss_image":
        from .moss_image_components import admission_error

        projected["compatible_families"] = ["moss_image"]
        projected["unsupported_reason"] = admission_error(c, p, r["kind"], projected["processor_path"])
        return projected
    if r["kind"] == "text_encoder" and r["family"] in {"krea2", "flux3"}:
        processor = Path(metadata.get("processor_path") or (p if p.is_dir() else p.parent))
        scope += (str(processor), repr(signature(processor)))

        def text_families() -> tuple[list[str], bool]:
            try:
                _check_model_admission(p, "flux3", "text_encoder", c, processor_path=processor)
            except (ApiError, ValueError, OSError, RuntimeError):
                return [r["family"]], True
            return ["krea2", "flux3"], True

        projected["compatible_families"] = remembered("qwen3vl", p, text_families, scope=scope)
        if "flux3" in projected["compatible_families"] and processor.is_dir():
            projected["processor_path"] = str(processor)
    if r["family"] == "flux3" and r["kind"] == "dit" and p.is_dir():
        from types import SimpleNamespace

        from ypuddin.models.flux3.loading import component_paths

        try:
            parts = component_paths(SimpleNamespace(dit_path=str(p), text_encoder_path=None,
                                                    vae_path=None, tokenizer_path=None))
            scope += tuple((str(part), repr(signature(part))) for part in parts[2:])
        except (ValueError, OSError, TypeError):
            scope += ("invalid-components",)
    if r["kind"] == "vae" and p.is_file() and c.is_allowed(p.resolve()):
        from .model_inspection import inspect_model

        def vae_families() -> tuple[list[str] | None, bool]:
            try:
                detected = inspect_model(p, allowed=c.is_allowed)
            except (ValueError, OverflowError):
                return None, True
            except OSError:
                return None, False  # unreadable right now; read again next time
            return (detected.get("family_candidates", []) if detected.get("kind") == "vae" else None), True

        families = remembered("vae", p, vae_families, scope=scope)
        if families is not None:
            projected["compatible_families"] = list(families)
    if r["family"] == "krea2" and r["kind"] == "dit":
        from ypuddin.models.krea2.variants import verified_variant

        variant = verified_variant(p) or r.get("variant")
        projected.update(
            variant=variant, purpose="inference" if variant == "turbo" else r.get("purpose", "training")
        )
        if projected["purpose"] == "inference":
            projected["is_default"] = False
    if r["family"] in {"flux", "flux2", "flux3"}:
        resolved = p.expanduser().resolve()

        def admission() -> tuple[str | None, bool]:
            try:
                _check_model_admission(resolved, r["family"], r["kind"], c)
            except ApiError as error:
                return str(error), not isinstance(error.__cause__, OSError)
            return None, True

        projected["unsupported_reason"] = remembered(
            f"admission:{r['family']}:{r['kind']}", resolved, admission, scope=scope
        )
    return projected


@router.get("/models/browse-root", response_model=m.ModelBrowseRoot)
def model_browse_root(kind: str, c: ServiceContext = Depends(ctx)) -> dict[str, str]:
    from .model_layout import model_category

    root = Path(c.settings()["paths"]["models_dir"]).resolve()
    try:
        category = model_category(kind)
    except ValueError as exc:
        raise ApiError(str(exc), code="model.kind") from exc
    path = root / category
    # New installations may not have downloaded this component yet.
    while not path.is_dir() and path != path.parent:
        path = path.parent
    if not c.is_allowed(path):
        raise ApiError("model directory is outside allowed storage roots", status=403)
    return {"path": str(path)}


@router.get("/models", response_model=list[m.ModelAsset], response_model_exclude_unset=True)
def list_models(c: ServiceContext = Depends(ctx)) -> list[dict[str, Any]]:
    return [_model_row(r, c) for r in c.db.fetchall("SELECT * FROM models ORDER BY family, kind, created_at")]


@router.post("/models", response_model=m.ModelAsset, response_model_exclude_unset=True)
def add_model(body: ModelBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    from .versions import reference_lease

    paths = [Path(value).expanduser().resolve() for value in (body.path, body.processor_path) if value]
    with reference_lease(c, paths):
        return _add_model(body, c)


def _add_model(body: ModelBody, c: ServiceContext) -> dict[str, Any]:
    if (body.family == "tagger") != (body.kind == "tagger") or body.kind == "tagger" and body.is_default:
        raise ApiError(
            "tagger assets have their own family/role and cannot be training defaults", code="model.role"
        )
    p = Path(body.path).expanduser()
    if body.family == "moss_image":
        from .model_inspection import _moss_path

        try:
            p = _moss_path(p, None)
        except (ValueError, OSError) as error:
            raise ApiError(str(error), code="model.path", status=422) from error
    p = p.resolve()
    if not p.exists():
        raise NotFound(f"model path not found: {p}", code="model.not_found")
    if not c.is_allowed(p):
        raise ApiError("model path is outside allowed storage roots", code="model.path", status=403)
    if body.processor_path:
        from .model_inspection import check_flux3_processor

        processor = Path(body.processor_path).expanduser().resolve()
        if body.kind != "text_encoder" or body.family not in {"krea2", "flux3", "moss_image"}:
            raise ApiError("processor／tokenizer 关联仅用于对应文本编码器。", code="model.component", status=422)
        try:
            if body.family != "moss_image":
                check_flux3_processor(processor, c.is_allowed)
        except (ValueError, OSError) as error:
            raise ApiError(str(error), code="model.component", status=422) from error
    admission_snapshot = None
    if body.family == "moss_image":
        from .moss_image_components import admission_snapshot as capture_admission

        try:
            admission_snapshot = capture_admission(c, p, body.kind, body.processor_path)
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            raise ApiError(str(error), code="model.component", status=422) from error
    _check_model_admission(p, body.family, body.kind, c, processor_path=body.processor_path)
    if body.kind in {"dit", "vae"} and not p.is_file() and body.family not in {"sdxl", "flux", "flux2", "flux3", "moss_image"}:
        raise ApiError("DiT and VAE paths must point to a weight file", code="model.path")
    if body.kind == "tokenizer" and not p.is_dir():
        raise ApiError("tokenizer path must point to a complete tokenizer directory", code="model.path")
    if body.kind == "tagger" and not (
        p.is_dir() and (p / "model.onnx").is_file() and (p / "selected_tags.csv").is_file()
    ):
        raise ApiError("tagger directory needs model.onnx and selected_tags.csv together", code="model.path")
    pending_proofs = {}
    if body.family == "moss_image":
        try:
            pending_proofs = _authenticate_moss_import(c, p, body.kind, body.processor_path)
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            raise ApiError(str(error), code="model.integrity", status=422) from error
    size = (
        p.stat().st_size
        if p.is_file()
        else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        if p.is_dir()
        else 0
    )
    with c.db.transaction():
        if admission_snapshot is not None:
            from .moss_image_components import remember_admission

            try:
                remember_admission(c, admission_snapshot)
            except ValueError as error:
                raise ApiError(str(error), code="model.component", status=422) from error
        for key, value in pending_proofs.items():
            c.db.set_kv(key, value)
        existing = c.db.fetchone(
            "SELECT * FROM models WHERE family=? AND kind=? AND path=?", (body.family, body.kind, str(p))
        )
        variant = body.variant or (existing.get("variant") if existing else None)
        purpose = body.purpose or (existing.get("purpose", "training") if existing else "training")
        if body.family == "krea2" and body.kind == "dit":
            from ypuddin.models.krea2.variants import verified_variant

            known = verified_variant(p)
            if known and variant and known != variant:
                raise ApiError("所选 Raw/Turbo 与已验证的模型记录不符。", code="model.variant", status=422)
            variant = known or variant
            if variant is None:
                raise ApiError(
                    "Krea 2 Raw/Turbo 形状相同，请按发布说明确认模型版本。", code="model.variant", status=422
                )
            if variant == "turbo":
                purpose = "inference"
        elif variant is not None:
            raise ApiError("Raw/Turbo 版本只适用于 Krea 2 DiT。", code="model.variant", status=422)
        if purpose == "inference" and body.is_default:
            raise ApiError("仅采样模型不能设为训练默认组件。", code="model.purpose", status=422)
        mid = existing["id"] if existing else new_id("m")
        if body.is_default:
            c.db.execute("UPDATE models SET is_default=0 WHERE family=? AND kind=?", (body.family, body.kind))
        if existing:
            c.db.update(
                "models",
                mid,
                {
                    "size": size,
                    "dtype": body.dtype,
                    "is_default": int(purpose == "training" and (body.is_default or existing["is_default"])),
                    "purpose": purpose,
                    "variant": variant,
                },
            )
        else:
            c.db.insert(
                "models",
                {
                    "id": mid,
                    "family": body.family,
                    "kind": body.kind,
                    "path": str(p),
                    "size": size,
                    "dtype": body.dtype,
                    "is_default": int(body.is_default),
                    "purpose": purpose,
                    "variant": variant,
                    "created_at": now(),
                },
            )
        if body.kind == "text_encoder" and body.processor_path:
            from .model_recommendations import remember_component

            remember_component(c, p, processor_path=body.processor_path)
        if body.family == "flux3" and body.kind == "dit" and p.is_dir():
            register_flux3_components(p, c, body.is_default)
        if body.family == "moss_image":
            if body.kind == "dit" and p.is_dir() and (p / "transformer").is_dir():
                register_moss_components(p, c, body.is_default)
    return _model_row(c.db.fetchone("SELECT * FROM models WHERE id=?", (mid,)), c)


def register_flux3_components(root: Path, c: ServiceContext, is_default=False):
    """Associate a complete installation with its real component paths."""
    from types import SimpleNamespace

    from ypuddin.models.flux3.loading import component_paths

    from .flux3_components import resolve_components
    from .model_recommendations import remember_component

    components = resolve_components(c, root)
    if components is None:
        if not (root / "model.safetensors").is_file():
            return []
        _, _, text, vae, processor = component_paths(SimpleNamespace(
            dit_path=str(root), text_encoder_path=None, vae_path=None, tokenizer_path=None,
        ))
        components = {"text_encoder": str(text), "vae": str(vae), "tokenizer": str(processor)}
    assets = []
    for kind in ("text_encoder", "vae"):
        if kind not in components:
            continue
        path = Path(components[kind]).resolve()
        processor = components.get("tokenizer") if kind == "text_encoder" else None
        asset = add_model(ModelBody(family="flux3", kind=kind, path=str(path),
                                   processor_path=processor, dtype="bf16" if kind == "text_encoder" else "fp32",
                                   is_default=is_default), c)
        remember_component(c, path, processor_path=processor)
        assets.append(asset)
    return assets


def _authenticate_moss_import(c, path, kind, tokenizer=None):
    """Authenticate outside the database lock; return proofs for the registration transaction."""
    from types import SimpleNamespace

    pending = {}

    class Proofs:
        def get_kv(self, key, default=None):
            return pending[key] if key in pending else c.db.get_kv(key, default)

        def set_kv(self, key, value):
            pending[key] = value

    verification = SimpleNamespace(db=Proofs(), is_allowed=c.is_allowed)
    if kind == "dit" and path.is_file():
        from ypuddin.moss_singlefile import BASE_BF16_SHA256, is_fused_singlefile, validate_fused_singlefile

        from .model_recommendations import remember_verified_file

        if is_fused_singlefile(path):
            validate_fused_singlefile(path)
            remember_verified_file(verification, path, BASE_BF16_SHA256)
        return pending
    from ypuddin.models.moss_image.loading import component_paths, tokenizer_directory

    from .moss_image_components import authenticate, authenticate_root, candidate, proof_key, valid_component

    if kind == "dit" and path.is_dir() and (path / "transformer").is_dir():
        _, _, text, vae, tok = component_paths(SimpleNamespace(
            dit_path=str(path), text_encoder_path=None, vae_path=None, tokenizer_path=None))
        components = {"text_encoder": str(text), "vae": str(vae), "tokenizer": str(tok)}
        roles = ("text_encoder", "vae")
    elif kind in {"text_encoder", "vae"}:
        components, roles = {kind: str(path)}, (kind,)
        if kind == "text_encoder":
            components["tokenizer"] = tokenizer or str(tokenizer_directory(path))
    else:
        return pending
    for role in roles:
        proof = verification.db.get_kv(proof_key(components[role]), {})
        if not valid_component(verification, proof, role) and candidate(verification, components, role):
            authenticate(verification, components, role)
    if kind == "dit" and path.is_dir() and (path / "transformer").is_dir():
        authenticate_root(verification, path)
    return pending


def register_moss_components(root: Path, c: ServiceContext, is_default=False, *, kind="dit", components=None):
    from types import SimpleNamespace

    from ypuddin.models.moss_image.loading import component_paths

    from .model_recommendations import remember_component
    from .moss_image_components import component_paths as shared_paths
    from .moss_image_components import resolve_components

    if components is None:
        components = resolve_components(c, root)
    if components is None:
        if kind == "dit":
            _, _, text, vae, tokenizer = component_paths(SimpleNamespace(
                dit_path=str(root), text_encoder_path=None, vae_path=None, tokenizer_path=None))
            components = {"text_encoder": str(text), "vae": str(vae), "tokenizer": str(tokenizer)}
        else:
            components = shared_paths(root, kind)
    assets = []
    for role in ("text_encoder", "vae"):
        if role not in components or kind != "dit" and role != kind:
            continue
        path = Path(components[role]).resolve()
        tokenizer = components.get("tokenizer") if role == "text_encoder" else None
        asset = add_model(ModelBody(family="moss_image", kind=role, path=str(path), processor_path=tokenizer,
                                   dtype="bf16" if role == "text_encoder" else "fp32", is_default=is_default), c)
        remember_component(c, path, processor_path=tokenizer)
        assets.append(asset)
    return assets


class ModelInspectionBody(BaseModel):
    path: str


class ModelInspection(BaseModel):
    path: str
    family: str | None
    family_candidates: list[str]
    kind: str | None
    dtype: str | None
    dtypes: dict[str, int]
    confidence: Literal["high", "partial", "unknown"]
    evidence: list[str]
    warnings: list[str]
    files_inspected: int
    variant: Literal["raw", "turbo"] | None = None
    purpose: Literal["training", "inference"] | None = None


@router.post("/models/inspect", response_model=ModelInspection)
def inspect_local_model(body: ModelInspectionBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    from .model_inspection import inspect_model

    path = Path(body.path).expanduser().absolute()
    if not c.is_allowed(path.resolve()):
        raise ApiError("model path is outside allowed storage roots", code="model.path", status=403)
    try:
        return inspect_model(path, allowed=c.is_allowed)
    except (ValueError, OSError, OverflowError) as error:
        raise ApiError(f"Cannot inspect model: {error}", code="model.inspect", status=422) from error


class ModelDefaultPatch(BaseModel):
    is_default: bool


@router.patch("/models/{model_id}", response_model=m.ModelAsset)
def patch_model(model_id: str, body: ModelDefaultPatch, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    fused_snapshot, fused_proofs = None, {}
    if body.is_default:
        candidate = c.db.fetchone("SELECT * FROM models WHERE id=?", (model_id,))
        if (candidate and candidate["family"] == "moss_image" and candidate["kind"] == "dit"
                and Path(candidate["path"]).exists()):
            from ypuddin.moss_singlefile import is_fused_singlefile

            from .model_inspection import _moss_path
            from .moss_image_components import admission_snapshot as capture_admission

            try:
                path = _moss_path(Path(candidate["path"]), c.is_allowed)
                if is_fused_singlefile(path):
                    fused_snapshot = capture_admission(c, path, "dit")
                    _check_model_admission(path, "moss_image", "dit", c)
                    fused_proofs = _authenticate_moss_import(c, path, "dit")
            except (ValueError, OSError, ImportError, RuntimeError) as error:
                raise ApiError(str(error), code="model.component", status=422) from error
    with c.db.transaction():
        row = c.db.fetchone("SELECT * FROM models WHERE id=?", (model_id,))
        if row is None:
            raise NotFound("model not found", code="model.not_found")
        if row["kind"] == "tagger" and body.is_default:
            raise ApiError("tagger assets cannot be training defaults", code="model.role")
        if body.is_default and not Path(row["path"]).exists():
            raise NotFound(
                "the model file is missing; register its new location first", code="model.not_found"
            )
        if body.is_default:
            if _model_row(row, c).get("purpose") == "inference":
                raise ApiError("仅采样模型不能设为训练默认组件。", code="model.purpose", status=422)
            admission_snapshot = fused_snapshot
            if row["family"] == "moss_image":
                from .moss_image_components import admission_snapshot as capture_admission
                from .moss_image_components import remember_admission

                try:
                    if fused_snapshot is None:
                        admission_snapshot = capture_admission(c, Path(row["path"]), row["kind"])
                    elif row["kind"] != "dit" or row["path"] != fused_snapshot["path"]:
                        raise ValueError("MOSS-Image 模型登记在校验期间发生变化，请重试。")
                except (ValueError, OSError, ImportError, RuntimeError) as error:
                    raise ApiError(str(error), code="model.component", status=422) from error
            if fused_snapshot is None:
                _check_model_admission(Path(row["path"]).expanduser().resolve(), row["family"], row["kind"], c)
            if admission_snapshot is not None:
                try:
                    remember_admission(c, admission_snapshot)
                    for key, value in fused_proofs.items():
                        c.db.set_kv(key, value)
                except ValueError as error:
                    raise ApiError(str(error), code="model.component", status=422) from error
            c.db.execute(
                "UPDATE models SET is_default=0 WHERE family=? AND kind=?", (row["family"], row["kind"])
            )
        c.db.update("models", model_id, {"is_default": int(body.is_default)})
        if body.is_default and row["family"] == "flux3" and row["kind"] == "dit" and Path(row["path"]).is_dir():
            register_flux3_components(Path(row["path"]), c, True)
        if body.is_default and row["family"] == "moss_image" and row["kind"] == "dit" and (Path(row["path"]) / "transformer").is_dir():
            register_moss_components(Path(row["path"]), c, True)
        return _model_row(c.db.fetchone("SELECT * FROM models WHERE id=?", (model_id,)), c)


@router.delete("/models/{model_id}", response_model=m.Ok, response_model_exclude_unset=True)
def delete_model(model_id: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    c.db.delete("models", model_id)
    return {"ok": True}


class ScanBody(BaseModel):
    path: str | None = Field(
        None, description="directory to scan recursively for *.safetensors; default settings.paths.models_dir"
    )
    family: str = Field("anima", description="family assigned to newly registered files")


@router.post("/models/scan", response_model=list[m.ModelAsset], response_model_exclude_unset=True)
def scan_models(body: ScanBody, c: ServiceContext = Depends(ctx)) -> list[dict[str, Any]]:
    root = Path(body.path or c.settings()["paths"]["models_dir"]).expanduser().resolve()
    from .versions import reference_lease

    with reference_lease(c, root):
        return _scan_models(body, c, root)


def _scan_models(body: ScanBody, c: ServiceContext, root: Path) -> list[dict[str, Any]]:
    if not c.is_allowed(root):
        raise ApiError("model path is outside allowed storage roots", code="model.path", status=403)
    if not root.is_dir():
        raise NotFound(f"directory not found: {root}", code="fs.not_found")
    from .model_inspection import inspect_model, training_rejection
    from .moss_image_components import admission_snapshot as capture_admission
    from .moss_image_components import remember_admission

    found = []
    known = {str(Path(r["path"]).resolve()) for r in c.db.fetchall("SELECT path FROM models")}

    def visible(path: Path) -> bool:
        return not any(part.startswith(".") for part in path.relative_to(root).parts)

    # A pipeline or sharded model is a single asset. Never fall back to registering
    # its internal files if its metadata is incomplete or incompatible.
    directory_markers = (
        "model_index.json",
        "model.safetensors.index.json",
        "diffusion_pytorch_model.safetensors.index.json",
    )
    directories = {file.parent for name in directory_markers for file in root.rglob(name) if visible(file)}
    directories.update(
        file.parent for file in root.rglob("model.safetensors")
        if visible(file) and (file.parent / "ae.safetensors").is_file()
        and (file.parent / "text_encoder").is_dir()
    )
    directories.update(file.parent for file in root.rglob(".ypuddin-flux3-components.json")
                       if visible(file.parent))
    directories.update(file.parent for file in root.rglob(".ypuddin-moss-image-components.json")
                       if visible(file.parent))
    grouped = {
        folder
        for folder in directories
        if not any(folder != parent and folder.is_relative_to(parent) for parent in directories)
    }
    # A plain config may be a component sidecar or unrelated folder metadata.
    # Only suppress its direct weight files after successfully recognizing the
    # component; nested independent models are never owned by that plain config.
    configured = {
        file.parent
        for file in root.rglob("config.json")
        if visible(file) and not any(file.is_relative_to(folder) for folder in grouped)
    }
    recognized_components: set[Path] = set()
    candidates = sorted(grouped | configured, key=str) + [
        file
        for file in sorted(root.rglob("*.safetensors"))
        if visible(file) and not any(file.is_relative_to(folder) for folder in grouped)
    ]
    for candidate in candidates:
        if candidate.is_file() and candidate.parent in recognized_components:
            continue
        if str(candidate.resolve()) in known:
            if candidate.is_dir() and (candidate / "model.safetensors").is_file():
                existing = c.db.fetchone("SELECT * FROM models WHERE family='flux3' AND kind='dit' AND path=?",
                                        (str(candidate.resolve()),))
                if existing:
                    with c.db.transaction():
                        components = register_flux3_components(candidate.resolve(), c, bool(existing["is_default"]))
                    known.update(asset["path"] for asset in components)
            if candidate.is_dir() and (candidate / "transformer").is_dir():
                existing = c.db.fetchone("SELECT * FROM models WHERE family='moss_image' AND kind='dit' AND path=?",
                                        (str(candidate.resolve()),))
                if existing:
                    try:
                        admission_snapshot = capture_admission(c, candidate, "dit")
                        _check_model_admission(candidate, "moss_image", "dit", c)
                        pending_proofs = _authenticate_moss_import(c, candidate.resolve(), "dit")
                        with c.db.transaction():
                            remember_admission(c, admission_snapshot)
                            for key, value in pending_proofs.items():
                                c.db.set_kv(key, value)
                            parts = register_moss_components(candidate.resolve(), c, bool(existing["is_default"]))
                    except (ApiError, ValueError, OSError, ImportError, RuntimeError):
                        continue
                    known.update(asset["path"] for asset in parts)
            if candidate in configured:
                recognized_components.add(candidate)
            continue
        try:
            detected = inspect_model(candidate, allowed=c.is_allowed)
        except (ValueError, OSError, OverflowError, ImportError, RuntimeError):
            continue
        kind = detected["kind"]
        family = detected["family"]
        if body.family in detected["family_candidates"] and (
            family is None or body.family in {"flux3", "moss_image"}
        ):
            family = body.family  # Explicit target for recognized shared components.
        if not kind or not family:
            continue  # Unknown assets need an explicit review in the local-file dialog.
        if training_rejection(detected, family):
            continue
        if family == "krea2" and kind == "dit" and not detected.get("variant"):
            continue  # Raw/Turbo have identical shapes; local registration asks the user.
        admission_snapshot = None
        if family in {"flux2", "flux3", "moss_image"}:
            try:
                if family == "moss_image":
                    admission_snapshot = capture_admission(c, Path(detected["path"]), kind)
                # The MOSS receipt may only record files inspected after its capture.
                _check_model_admission(Path(detected["path"]), family, kind, c,
                                       detected=None if family == "moss_image" else detected)
            except (ApiError, ValueError, OSError, ImportError, RuntimeError):
                continue
        if candidate in configured:
            recognized_components.add(candidate)
        path = Path(detected["path"]).resolve()
        if str(path) in known:
            continue
        size = (
            path.stat().st_size
            if path.is_file()
            else sum(
                file.stat().st_size
                for file in path.rglob("*")
                if file.is_file() and file.resolve().is_relative_to(path) and c.is_allowed(file.resolve())
            )
        )
        mid = new_id("m")
        pending_proofs = {}
        if family == "moss_image":
            try:
                pending_proofs = _authenticate_moss_import(c, path, kind)
            except (ValueError, OSError, ImportError, RuntimeError):
                continue
        with c.db.transaction():
            if c.db.fetchone("SELECT id FROM models WHERE family=? AND kind=? AND path=?",
                             (family, kind, str(path))):
                known.add(str(path))
                continue
            if admission_snapshot is not None:
                try:
                    remember_admission(c, admission_snapshot)
                except ValueError:
                    continue
            for key, value in pending_proofs.items():
                c.db.set_kv(key, value)
            c.db.insert(
                "models",
                {
                    "id": mid,
                    "family": family,
                    "kind": kind,
                    "path": str(path),
                    "size": size,
                    "dtype": detected["dtype"],
                    "is_default": 0,
                    "purpose": detected.get("purpose") or "training",
                    "variant": detected.get("variant"),
                    "created_at": now(),
                },
            )
            if family == "flux3" and kind == "dit" and path.is_dir():
                components = register_flux3_components(path, c, False)
                known.update(asset["path"] for asset in components)
            if family == "moss_image" and kind == "dit" and (path / "transformer").is_dir():
                parts = register_moss_components(path, c, False)
                known.update(asset["path"] for asset in parts)
        known.add(str(path))
        found.append(_model_row(c.db.fetchone("SELECT * FROM models WHERE id=?", (mid,)), c))
    return found


# --------------------------------------------------------------------------- events (SSE)
NEW_STREAM_REPLAY_SECONDS = 5.0


@router.get("/events")
async def events(
    request: Request, last_event_id: int | None = None, c: ServiceContext = Depends(ctx)
) -> StreamingResponse:
    header = request.headers.get("Last-Event-ID")
    bus = c.bus
    if header and header.isdigit():
        after = int(header)
    elif last_event_id is not None:
        after = last_event_id
    else:
        # A page that just loaded reads the current state itself: replay only what happened while
        # it connected, not the whole history, whose old events would undo that state.
        after = bus.recent_after(NEW_STREAM_REPLAY_SECONDS)
    queue = bus.subscribe()

    async def gen():
        try:
            for ev in bus.replay(after):
                if bus.closed:
                    break
                yield bus.format_sse(ev)
            while not bus.closed:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    if ev is None:
                        break
                    yield bus.format_sse(ev)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
            if bus.closed:
                yield "event: service.stopping\ndata: {}\n\n"
        finally:
            bus.unsubscribe(queue)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def telemetry_interval(c: ServiceContext) -> float:
    try:
        value = float(c.settings()["ui"].get("telemetry_interval", 2.5))
    except (KeyError, TypeError, ValueError):
        value = 2.5
    return min(60.0, max(1.0, value))


async def stats_publisher(c: ServiceContext, interval: float | None = None) -> None:
    loop = asyncio.get_running_loop()
    while True:
        started = loop.time()
        try:
            c.bus.publish("system.stats", await asyncio.to_thread(system_stats, c.data_root))
        except Exception:  # noqa: BLE001
            pass
        # The interval runs from the start of each reading; re-reading the setting while
        # waiting lets a shorter interval apply without a restart.
        while (remaining := (interval or telemetry_interval(c)) - (loop.time() - started)) > 0:
            await asyncio.sleep(min(0.5, remaining))


_ = time
