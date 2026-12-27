"""Loading, merging, hashing and dumping of :class:`TrainConfig`."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import tomli_w
from pydantic import BaseModel

from .intervals import normalize_legacy_intervals, project_legacy_intervals
from .optimizer_rules import optimizer_key
from .schema import TrainConfig, resize_algorithm_applies

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively overlay ``patch`` onto ``base`` (dicts merge, everything else replaces)."""
    out: dict[str, Any] = dict(base)
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def read_config_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    if p.suffix.lower() == ".toml":
        return parse_toml(text)
    raise ValueError(f"unsupported config format: {p.suffix} (use .toml or .json)")


def preserve_legacy_dora(config: Mapping[str, Any]) -> dict[str, Any]:
    """A saved recipe without a computation mode retains its original DoRA math."""
    adapter = config.get("adapter")
    if isinstance(adapter, Mapping) and "dora" in adapter and "dora_compute_mode" not in adapter:
        return {**config, "adapter": {**adapter, "dora_compute_mode": "standard"}}
    return dict(config)


def _coerce_scalar(text: str) -> Any:
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none"):
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return text


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """Turn ``["loop.epochs=5", "adapter.rank=full"]`` into a nested dict."""
    out: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, value = item.split("=", 1)
        cur = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            cur = cur.setdefault(part, {})
        cur[parts[-1]] = _coerce_scalar(value.strip())
    return out


def load_config(
    path: str | Path | None = None,
    *,
    presets: Iterable[str | Path | Mapping[str, Any]] = (),
    overrides: Iterable[str] | Mapping[str, Any] = (),
    base: Mapping[str, Any] | None = None,
) -> TrainConfig:
    """Resolve ``base <- presets... <- file <- overrides`` into a validated config."""
    data: dict[str, Any] = normalize_legacy_intervals(base or {})
    for preset in presets:
        patch = preset if isinstance(preset, Mapping) else read_config_file(preset)
        data = deep_merge(data, normalize_legacy_intervals(preserve_legacy_dora(patch)))
    if path is not None:
        data = deep_merge(data, normalize_legacy_intervals(preserve_legacy_dora(read_config_file(path))))
        # Full-model exports carry native components next to this config. Rebind
        # only those generated component paths after copying/unpacking an artifact;
        # frozen VAE/tokenizer references retain their explicit original locations.
        manifest_path = Path(path).parent / "manifest.json"
        if Path(path).name == "config.toml" and manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(manifest, dict) and manifest.get("format") == "ypuddin-full-model-v1":
                from .model_artifact import rebind_artifact_components

                data = rebind_artifact_components(data, manifest, Path(path).parent)

    patch = overrides if isinstance(overrides, Mapping) else parse_overrides(overrides)
    data = deep_merge(data, normalize_legacy_intervals(patch))
    return TrainConfig.model_validate(data)


# Fields added after checkpoints already existed, at the value those checkpoints trained with. At that
# value a field is left out of the hash, so older checkpoints still authenticate their config.
_LEGACY_VALUES: dict[str, dict[str, Any]] = {
    # Optional export and save settings, off.
    "checkpoint": {
        "save_state_every_epochs": None, "save_training_metadata": False, "state_dir": None,
        "metadata_author": "", "metadata_description": "", "metadata_license": "",
        "metadata_merged_from": "", "metadata_tags": "", "metadata_title": "",
        "metadata_usage_hint": "", "metadata_trigger_phrase": "",
    },
    "logging": {"output_dir": None},
    "training": {"task": "standard", "backbone_lr": None, "text_encoder_lr": None, "text_encoder_2_lr": None, "llm_adapter_lr": None, "self_attn_lr": None, "cross_attn_lr": None, "mlp_lr": None, "modulation_lr": None},
    "optimizer": {
        "cpu_offload": False, "exclude_bias_norm_from_weight_decay": False,
        "momentum": 0.95, "nesterov": True, "ns_steps": 5, "aux_lr_ratio": 0.005,
        "stopcoef": 0.04, "use_shadow": False, "notify": True,
    },
    "dataset": {
        "crop_anchor": "center", "resize_algorithm": "lanczos",
        "native_max_pixels_mode": "custom", "native_max_pixels_resolved": None,
    },
    # SDXL's original single CLIP context and cache behavior.
    "model": {"sdxl_max_token_length": 75},
    # Without the switch, runs used nondeterministic kernels; true stays visible.
    "loop": {"deterministic": False},
    # Optional DDPM loss modifiers, off.
    "objective": {
        "noise_offset": 0.0, "multires_noise_iterations": 0, "multires_noise_discount": 0.3,
        "scale_v_pred_loss_like_noise_pred": False,
        "v_pred_like_loss": 0.0,
        "debiased_estimation_loss": False,
        "resolution_reference_tokens": 4096,
        "resolution_reference_mode": "manual",
        "resolution_reference_tokens_resolved": None,
        "infonoise_enabled": False,
        "infonoise_bins": 16,
        "infonoise_warmup_steps": 8,
        "infonoise_refresh_every": 4,
        "infonoise_ema_decay": 0.9,
        "infonoise_exploration": 0.1,
        "infonoise_adaptive_mix": 0.8,
        "infonoise_min_samples": 32,
        "infonoise_min_coverage": 0.25,
        "infonoise_gate_sigma": 0.15,
    },
    # Linear layers only, with no separate convolution rank; T-LoRA settings at their defaults.
    "adapter": {"layer_types": "linear", "conv_rank": None, "conv_alpha": None,
                "dora_compute_mode": "standard", "dora_merge_dtype": "auto",
                "tlora_min_rank": None, "tlora_power": 1.0, "tlora_ortho": True},
    # Optional VAE memory and precision switches, off; one image per VAE call.
    "memory": {
        "vae_attention_chunking": False,
        "no_half_vae": False,
        "vae_tiling": False,
        "cache_encode_tiled": False,
        "vae_encode_batch_size": 1,
    },
    # Default sampling settings added after earlier checkpoints.
    "sampling": {"noise": "comfyui", "adapter_merge_dtype": "auto"},
}


# Hash-relevant schema history since 2026-09-13, newest first. ``registered``: settings registered above
# only after resume points had hashed them at their default. ``added``: settings that resume points
# written before them never hashed, with the value a config without them reads as today; ``section``: a
# whole section of that kind.
_HASH_HISTORY: tuple[tuple[str, str, Any], ...] = (
    ("registered", "memory", ("vae_attention_chunking",)),  # hashed 2026-10-01 to 2026-10-03
    ("added", "adapter", {"dora_axis": "input"}),  # 2026-09-28
    ("registered", "adapter", ("tlora_min_rank", "tlora_power", "tlora_ortho")),  # hashed from 2026-09-27
    ("added", "loop", {"distributed_strategy": "ddp"}),  # 2026-09-15
    ("added", "loop", {"gpu_count": 1}),  # 2026-09-15
    ("section", "training", {
        "mode": "adapter", "train_backbone": True, "train_text_encoder": False, "resume_weights": None,
    }),  # 2026-09-14
    ("added", "optimizer", {
        "beta2": 0.999, "beta3": None, "clip_threshold": 1.0, "d0": 1e-06, "d_coef": 1.0, "d_limiter": True,
        "decouple": True, "factored": True, "factored_fp32": True, "growth_rate": None, "lr_bump": 1e-06,
        "max_lr": 0.001, "min_lr": 1e-07, "prodigy_steps": 0, "safeguard_warmup": False,
        "schedulefree_c": 0.0, "slice_p": 1, "split_groups": True, "split_groups_mean": False,
        "stochastic_rounding": True, "use_adopt": False, "use_bias_correction": False,
        "use_cautious": False, "use_focus": False, "use_grams": False, "use_orthograd": False,
        "use_schedulefree": True, "use_speed": False, "use_stableadamw": True, "weight_decay_by_lr": True,
    }),  # 2026-09-14
    ("added", "model", {"krea2_variant": "raw"}),  # 2026-09-14
)


def config_hash(config: TrainConfig | Mapping[str, Any]) -> str:
    return _hashed(_fingerprint(config))


def config_hash_variants(config: TrainConfig | Mapping[str, Any]) -> frozenset[str]:
    """Every hash this unchanged config carries in resume points written by earlier versions."""
    kept = {
        (section, key) for kind, section, keys in _HASH_HISTORY if kind == "registered" for key in keys
    }
    absent: list[tuple[str, Any]] = []
    hashes = {config_hash(config)}
    for entry in (None, *_HASH_HISTORY):
        if entry is not None:
            kind, section, values = entry
            if kind == "registered":
                kept -= {(section, key) for key in values}
            else:
                absent.append(entry)
        data = _fingerprint(config, kept=kept)
        for kind, section, values in absent:
            current = data.get(section)
            if kind == "section" and current == values:
                del data[section]
            elif kind == "added" and isinstance(current, Mapping) and all(
                current.get(key, value) == value for key, value in values.items()
            ):
                data[section] = {key: value for key, value in current.items() if key not in values}
            else:
                # The config holds a setting that did not exist yet, so no older version wrote it.
                return frozenset(hashes)
        hashes.add(_hashed(data))
    return frozenset(hashes)


def _hashed(data: Mapping[str, Any]) -> str:
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.blake2b(blob, digest_size=8).hexdigest()


def _fingerprint(
    config: TrainConfig | Mapping[str, Any], *, kept: set[tuple[str, str]] | frozenset = frozenset()
) -> dict[str, Any]:
    """The hashed form: legacy settings at their legacy value are left out, except ``kept`` ones."""
    data = project_legacy_intervals(config.to_dict() if isinstance(config, TrainConfig) else config)
    optimizer = data.get("optimizer")
    if isinstance(optimizer, Mapping) and optimizer_key(optimizer.get("type", "adamw")) != "automagic3":
        data["optimizer"] = {k: v for k, v in optimizer.items() if k != "polarity_history"}
    objective = data.get("objective")
    if isinstance(objective, Mapping):
        objective = dict(objective)
        if objective.get("timestep_sampling") == "resolution_sqrt" and objective.get("resolution_reference_mode") == "auto":
            # Automatic runs consume the frozen value, not the editor's manual draft.
            objective.pop("resolution_reference_tokens", None)
        else:
            objective.pop("resolution_reference_tokens_resolved", None)
            objective.pop("resolution_reference_mode", None)
        data["objective"] = objective
    task = data.get("training", {}).get("task", "standard")
    slider_mode = data.get("slider", {}).get("mode", "text")
    text_slider = task == "slider" and slider_mode == "text"
    companion = "reference_dir" if task == "edit" else "pair_path" if task == "slider" and slider_mode == "image" else None
    if task != "slider":
        data.pop("slider", None)
    sampling = data.get("sampling")
    if isinstance(sampling, Mapping) and "prompts" in sampling:
        data["sampling"] = {**sampling, "prompts": [
            {k: v for k, v in prompt.items() if k != "reference_images" or v}
            for prompt in sampling["prompts"]
        ]}
    dataset = data.get("dataset")
    if isinstance(dataset, Mapping) and not resize_algorithm_applies(
        task, slider_mode, dataset.get("resolution_mode"), dataset.get("native_overflow"),
    ):
        data["dataset"] = dataset = {key: value for key, value in dataset.items() if key != "resize_algorithm"}
    if isinstance(dataset, Mapping) and (
        dataset.get("resolution_mode", "bucket") != "native"
        or dataset.get("native_batching_version", 1) == 1
        or dataset.get("native_batch_mode", "physical") == "physical"
    ):
        # The new selection must not change either historical strategy's identity.
        data["dataset"] = dataset = {key: value for key, value in dataset.items() if key != "native_batch_mode"}
    if isinstance(dataset, Mapping) and (
        dataset.get("resolution_mode", "bucket") != "native"
        or dataset.get("native_batching_version", 1) == 1
    ):
        # Bucket execution is unchanged; version 1 identifies the original native
        # strategy. Later versions must never authenticate an old native config hash.
        data["dataset"] = {key: value for key, value in dataset.items() if key != "native_batching_version"}
    for section, legacy in _LEGACY_VALUES.items():
        values = data.get(section)
        if isinstance(values, Mapping):
            data[section] = {
                key: value for key, value in values.items()
                if key not in legacy or value != legacy[key] or (section, key) in kept
            }
    # A caption override uses the same schema as the task-wide caption settings.
    def legacy_caption(value):
        if isinstance(value, Mapping):
            defaults = {"weighted": False, "content_type": "auto", "structured_mode": "native",
                        "moss_caption_weights": [1.0, 1.0, 1.0]}
            return {key: item for key, item in value.items() if key not in defaults or item != defaults[key]}
        return value

    for section in ("dataset", "validation"):
        if isinstance(data.get(section), Mapping):
            value = dict(data[section])
            if "caption" in value:
                value["caption"] = legacy_caption(value["caption"])
            if "sources" in value:
                value["sources"] = [
                    {**source, "caption": legacy_caption(source["caption"])}
                    if isinstance(source, Mapping) and "caption" in source else source
                    for source in value["sources"]
                ]
            data[section] = value
    for section in ("dataset", "validation"):
        if isinstance(data.get(section), Mapping) and "sources" in data[section]:
            data[section]["sources"] = [] if text_slider else [
                {k: v for k, v in source.items()
                 if k not in {"pair_path", "reference_dir"} or k == companion and v is not None}
                for source in data[section]["sources"]
            ]
    # Checkpoints from before the DoRA axis option trained the output axis; without DoRA it does nothing.
    adapter = data.get("adapter")
    if isinstance(adapter, Mapping) and (
        not adapter.get("dora") or adapter.get("dora_compute_mode", "standard") == "standard"
    ):
        data["adapter"] = adapter = {
            key: value for key, value in adapter.items()
            if key not in {"dora_compute_mode", "dora_merge_dtype"}
        }
    if isinstance(adapter, Mapping) and (adapter.get("dora_axis") == "output" or not adapter.get("dora")):
        data["adapter"] = {key: value for key, value in adapter.items() if key != "dora_axis"}
    return data


def absolute_paths(config: TrainConfig) -> TrainConfig:
    """Freeze local paths against the submitting process cwd before a service job changes cwd."""
    cfg = config.model_copy(deep=True)
    fields = [
        (cfg.model, "dit_path"),
        (cfg.model, "text_encoder_path"),
        (cfg.model, "text_encoder_2_path"),
        (cfg.model, "vae_path"),
        (cfg.model, "tokenizer_path"),
        (cfg.dataset, "cache_dir"),
        (cfg.adapter, "resume_weights"),
        (cfg.training, "resume_weights"),
        (cfg.checkpoint, "output_dir"),
        (cfg.checkpoint, "state_dir"),
        (cfg.checkpoint, "resume"),
        (cfg.sampling, "prompts_file"),
        (cfg.sampling, "output_dir"),
        (cfg.logging, "events_path"),
        (cfg.logging, "output_dir"),
        *((src, "path") for src in cfg.dataset.sources),
        *((src, "path") for src in cfg.validation.sources),
        *((src, name) for src in [*cfg.dataset.sources, *cfg.validation.sources] for name in ("pair_path", "reference_dir")),
    ]
    for obj, name in fields:
        value = getattr(obj, name)
        if value:
            setattr(obj, name, str(Path(value).expanduser().resolve()))
    for prompt in cfg.sampling.prompts:
        prompt.reference_images = [str(Path(path).expanduser().resolve()) for path in prompt.reference_images]
    return cfg


_NULL_PATHS_KEY = "__ypuddin_nulls__"


def parse_toml(text: str) -> dict[str, Any]:
    """Read ordinary TOML and restore explicit nulls from our lossless export metadata.

    A missing setting in an ordinary/legacy TOML file still uses its schema default.
    Values explicitly added to an exported table take precedence over stale null metadata.
    """
    data = tomllib.loads(text)
    paths = data.pop(_NULL_PATHS_KEY, [])
    if not isinstance(paths, list):
        raise ValueError(f"{_NULL_PATHS_KEY} must be an array of key/index paths")
    for path in paths:
        if not isinstance(path, list) or not path or any(type(part) not in (str, int) for part in path):
            raise ValueError(f"invalid explicit-null path: {path!r}")
        current: Any = data
        for part in path[:-1]:
            if isinstance(current, dict) and isinstance(part, str) and part in current:
                current = current[part]
            elif isinstance(current, list) and type(part) is int and 0 <= part < len(current):
                current = current[part]
            else:
                raise ValueError(f"explicit-null metadata refers to a missing parent: {path!r}")
        final = path[-1]
        if isinstance(current, dict) and isinstance(final, str):
            current.setdefault(final, None)
        elif isinstance(current, list) and type(final) is int and 0 <= final < len(current):
            # TOML cannot represent a null array element. The exporter leaves an empty
            # string placeholder; an explicitly edited nonempty value takes precedence.
            if current[final] == "":
                current[final] = None
        else:
            raise ValueError(f"explicit-null metadata refers to an invalid target: {path!r}")
    return data


def _schema_default_none(schema: Any, path: list[str | int]) -> bool:
    """Only named model fields have schema defaults; arbitrary mapping keys do not."""
    origin = get_origin(schema)
    if origin is Annotated:
        return _schema_default_none(get_args(schema)[0], path)
    if origin in (Union, UnionType):
        choices = [item for item in get_args(schema) if item is not type(None)]
        return len(choices) == 1 and _schema_default_none(choices[0], path)
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        field = schema.model_fields.get(path[0]) if isinstance(path[0], str) else None
        if field is None:
            return False
        if len(path) == 1:
            return field.default is None
        return _schema_default_none(field.annotation, path[1:])
    if origin is list and type(path[0]) is int and len(path) > 1:
        return _schema_default_none(get_args(schema)[0], path[1:])
    return False


def dump_toml(
    config: TrainConfig | Mapping[str, Any], *, for_export: bool = False,
    null_mode: Literal["lossless", "config", "preset"] | None = None,
) -> str:
    """Keep internal snapshots lossless; public full configs omit default-null metadata.

    Presets retain every explicit null because they can clear a value during merging.
    Already-projected mappings can select ``null_mode="config"`` explicitly.
    """
    if null_mode is None:
        null_mode = ("config" if isinstance(config, TrainConfig) else "preset") if for_export else "lossless"
    if null_mode not in {"lossless", "config", "preset"}:
        raise ValueError(f"unknown TOML null mode: {null_mode!r}")
    paths: list[list[str | int]] = []

    def pack(obj: Any, path: list[str | int]) -> Any:
        if isinstance(obj, dict):
            result = {}
            for key, value in obj.items():
                if value is None:
                    if null_mode != "config" or not _schema_default_none(TrainConfig, [*path, key]):
                        paths.append([*path, key])
                else:
                    result[key] = pack(value, [*path, key])
            return result
        if isinstance(obj, list):
            result = []
            for index, value in enumerate(obj):
                if value is None:
                    paths.append([*path, index])
                    result.append("")
                else:
                    result.append(pack(value, [*path, index]))
            return result
        return obj

    if for_export:
        from .export import project_config_for_export

        data = project_config_for_export(config)
    else:
        data = config.to_dict() if isinstance(config, TrainConfig) else dict(config)
    values = pack(data, [])
    if paths:
        values = {_NULL_PATHS_KEY: paths, **values}
    comment = "# Explicit nulls are preserved below because TOML has no null value.\n" if paths or null_mode == "lossless" else ""
    return comment + tomli_w.dumps(values)


def write_config(
    config: TrainConfig, path: str | Path, *, for_export: bool = False, for_execution: bool = False,
) -> None:
    if for_export and for_execution:
        raise ValueError("select either an exported recipe or an execution snapshot")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if for_execution:
        from .export import project_config_for_execution

        data = project_config_for_execution(config)
        text = (json.dumps(data, indent=2, ensure_ascii=False) if p.suffix.lower() == ".json"
                else dump_toml(data, null_mode="config"))
        p.write_text(text, encoding="utf-8")
        return
    if p.suffix.lower() == ".json":
        from .export import project_config_for_export

        data = project_config_for_export(config) if for_export else config.to_dict()
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        p.write_text(dump_toml(config, for_export=for_export), encoding="utf-8")
