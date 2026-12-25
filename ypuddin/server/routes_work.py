"""Projects / datasets / jobs / artifacts endpoints."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import shutil
import tempfile
import unicodedata
import zipfile
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import psutil
from fastapi import APIRouter, BackgroundTasks, Depends, Header, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from starlette.background import BackgroundTask

from ypuddin.config import DatasetSourceConfig, TrainConfig, deep_merge
from ypuddin.config.export import EXECUTION_CONFIG_VERSION, project_config_for_execution
from ypuddin.config.io import absolute_paths
from ypuddin.data import IndexDB, scan_sources

from . import models as m
from .context import ServiceContext
from .dataset_uploads import UploadBatch, read_upload, server_zip, staged_upload
from .db import new_id, now
from .environment import maintenance_reason
from .errors import ApiError, NotFound
from .gpu_metrics import device_metric_series
from .gpu_selection import GpuSelection, planning_devices, planning_memory, selection_error
from .hardware import gpu_info
from .import_progress import ImportProgress
from .job_logs import failure_record_bytes, missing_failure_record, read_log
from .job_paths import event_file, log_file, owned_job_directories
from .project_covers import cover_path, cover_url, read_cover_upload, remove_cover, replace_cover, thumbnail
from .sample_events import read_events, samples_with_loss
from .upload_sessions import CHUNK_BYTES, UploadSession, UploadSessionBody
from .versions import (
    ACTIVE_JOBS,
    assert_not_deleting,
    assert_version_writable,
    reference_lease,
    reject_deleting_references,
    version_row,
)

router = APIRouter()


def ctx(request: Request) -> ServiceContext:
    return request.app.state.ctx


def _page(items: list[Any], page: int, page_size: int) -> dict[str, Any]:
    start = (page - 1) * page_size
    return {
        "items": items[start : start + page_size],
        "total": len(items),
        "page": page,
        "page_size": page_size,
    }


# --------------------------------------------------------------------------- projects
class ProjectFields(BaseModel):
    id: str | None = Field(None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_]+$")
    name: str
    note: str = ""
    category: str | None = Field(None, max_length=64)

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value):
        return _category(value)

    @field_validator("id")
    @classmethod
    def safe_project_id(cls, value):
        if value is not None and re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", value):
            raise ValueError("project id cannot be a Windows device name")
        return value


class ProjectBody(ProjectFields):
    project_type: Literal["image"] = "image"
    family: Literal["anima", "krea2", "sdxl", "flux2", "flux3", "moss_image", "toy"] = "anima"


class TtsProjectBody(ProjectFields):
    model_config = ConfigDict(extra="forbid")
    project_type: Literal["tts"]
    engine: Literal["voxcpm1.5", "gpt-sovits-v5"] = "voxcpm1.5"


class ProjectPatch(BaseModel):
    project_type: Literal["image", "tts"] | None = None
    name: str | None = None
    note: str | None = None
    archived: bool | None = None
    active_version_id: str | None = None
    category: str | None = Field(None, max_length=64)

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value):
        return _category(value)


def _category(value: Any) -> Any:
    if value is None or not isinstance(value, str):
        return value
    value = unicodedata.normalize("NFC", value).strip()
    if any(unicodedata.category(char).startswith("C") for char in value):
        raise ValueError("category cannot contain control characters")
    return value or None


def _training_images(datasets: list[dict[str, Any]]) -> int | None:
    """Training images of the active version, or None while any source is not indexed."""
    total = 0
    for row in datasets:
        if row["is_reg"]:
            continue
        stats = json.loads(row["stats_json"] or "{}")
        if row["index_status"] != "ready" or not isinstance(stats.get("images"), int):
            return None
        total += stats["images"]
    return total


def _latest_training(c: ServiceContext, project_id: str, project_type: str = "image") -> dict[str, Any] | None:
    """The run a project card reports: an active one first, then waiting, then the newest."""
    job = c.db.fetchone(
        "SELECT id,name,status,progress_json,created_at,finished_at,error FROM jobs"
        " WHERE project_id=? AND type=? ORDER BY CASE"
        " WHEN status IN ('running','pausing','cancelling') THEN 0 WHEN status IN ('paused','interrupted') THEN 1"
        " WHEN status IN ('queued','scheduled') THEN 2 ELSE 3 END, created_at DESC, id DESC LIMIT 1",
        (project_id, "tts_train" if project_type == "tts" else "train"),
    )
    if not job:
        return None
    progress = json.loads(job["progress_json"] or "{}")
    return {
        "id": job["id"],
        "name": job["name"],
        "status": job["status"],
        "step": progress.get("step"),
        "total_steps": progress.get("total_steps"),
        "created_at": job["created_at"],
        "finished_at": job["finished_at"],
        "error": job["error"],
    }


def _project_row(c: ServiceContext, r: dict[str, Any]) -> dict[str, Any]:
    from .artifact_inventory import artifact_count
    from .family_config import version_family
    from .project_deletion import public_state
    from .tts_projects import version_engine

    speech = r["project_type"] == "tts"
    ds = c.db.fetchall(
        "SELECT id,is_reg,stats_json,index_status FROM datasets WHERE version_id=?", (r["active_version_id"],)
    )
    jobs = c.db.fetchone("SELECT COUNT(*) AS n FROM jobs WHERE project_id=?", (r["id"],))["n"]
    arts = artifact_count(c.db, project_id=r["id"])
    version = (
        c.db.fetchone("SELECT name,number,display_family FROM project_versions WHERE id=?", (r["active_version_id"],))
        if r["active_version_id"]
        else None
    )
    return {
        **{key: value for key, value in r.items() if key != "cover_key"},
        "category": r.get("category"),
        "cover_url": cover_url(c, r),
        "active_family": None if speech else version_family(c, c.resolve_version(r["id"], r["active_version_id"])),
        "active_display_family": version["display_family"] if version and not speech else None,
        "active_engine": version_engine(c, r["id"], r["active_version_id"]) if speech else None,
        "audio_stats": c.tts_sources.audio_stats(r["id"], r["active_version_id"]) if speech else None,
        "active_version_name": version["name"] if version else None,
        "active_version_number": version["number"] if version else None,
        "archived": bool(r["archived"]),
        "dataset_ids": [d["id"] for d in ds],
        "image_count": None if speech else _training_images(ds),
        "version_count": c.db.fetchone(
            "SELECT count(*) n FROM project_versions WHERE project_id=?", (r["id"],)
        )["n"],
        "stats": {"jobs": jobs, "artifacts": arts},
        "latest_job": _latest_training(c, r["id"], r["project_type"]),
        # A deletion running in the background, or one that stopped and can be retried.
        "deletion": public_state(c, r["id"]),
    }


@router.get("/projects", response_model=list[m.Project] | m.ProjectPage, response_model_exclude_unset=True)
def list_projects(
    include_archived: bool = False,
    q: str = Query("", max_length=500),
    category: str | None = Query(None, max_length=64),
    uncategorized: bool = False,
    archived: bool | None = None,
    page: int | None = Query(None, ge=1),
    page_size: int = Query(24, ge=1, le=200),
    project_type: Literal["image", "tts"] | None = None,
    c: ServiceContext = Depends(ctx),
) -> list[dict[str, Any]] | dict[str, Any]:
    where, values = [], []
    if project_type is not None:
        where.append("project_type=?")
        values.append(project_type)
    if archived is not None or not include_archived:
        where.append("archived=?")
        values.append(int(bool(archived)))
    if q.strip():
        where.append("(name LIKE ? ESCAPE '\\' OR id LIKE ? ESCAPE '\\' OR note LIKE ? ESCAPE '\\')")
        pattern = "%" + q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        values.extend([pattern] * 3)
    try:
        normalized = _category(category)
    except ValueError as exc:
        raise ApiError(str(exc), code="project.category") from exc
    if normalized and uncategorized:
        raise ApiError("choose one category filter", code="project.category")
    if normalized:
        where.append("category=?")
        values.append(normalized)
    elif uncategorized:
        where.append("category IS NULL")
    sql = " FROM projects" + (" WHERE " + " AND ".join(where) if where else "")
    with c.db.lock:
        total = c.db.fetchone("SELECT count(*) n" + sql, tuple(values))["n"]
        ordered = "SELECT *" + sql + " ORDER BY created_at DESC,id"
        rows = c.db.fetchall(
            ordered + (" LIMIT ? OFFSET ?" if page is not None else ""),
            tuple(values) + ((page_size, (page - 1) * page_size) if page is not None else ()),
        )
        items = [_project_row(c, row) for row in rows]
        return (
            {"items": items, "total": total, "page": page, "page_size": page_size}
            if page is not None
            else items
        )


@router.get("/project-categories", response_model=m.ProjectCategories)
def project_categories(c: ServiceContext = Depends(ctx)) -> dict:
    with c.db.lock:
        return {
            "items": c.db.fetchall(
                "SELECT category name,count(*) count FROM projects WHERE category IS NOT NULL GROUP BY category ORDER BY lower(category),category"
            ),
            "uncategorized": c.db.fetchone("SELECT count(*) n FROM projects WHERE category IS NULL")["n"],
            "total": c.db.fetchone("SELECT count(*) n FROM projects")["n"],
        }


@router.post(
    "/projects", status_code=201, response_model=m.Project, response_model_exclude_unset=True,
    responses={code: {"model": m.ApiErrorResponse} for code in (400, 409, 422)},
)
def create_project(body: ProjectBody | TtsProjectBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    with c.db.lock:
        pid = body.id or new_id("p")
        container = c.data_root / "project"
        target = container / pid
        if c.db.fetchone("SELECT id FROM projects WHERE lower(id)=lower(?)", (pid,)) or (
            container.exists() and any(path.name.casefold() == pid.casefold() for path in container.iterdir())
        ):
            raise ApiError("project id or directory already exists", code="project.duplicate", status=409)
        if container.is_symlink():
            raise ApiError(
                "project directory cannot be redirected with symbolic links", code="project.path", status=409
            )
        t = now()
        created = False
        c.db.execute("SAVEPOINT create_project")
        try:
            c.db.insert(
                "projects",
                {
                    "id": pid,
                    "name": body.name,
                    "note": body.note,
                    "category": body.category,
                    "project_type": body.project_type,
                    "archived": 0,
                    "layout_version": 2,
                    "created_at": t,
                    "updated_at": t,
                },
            )
            vid = new_id("v")
            c.db.insert(
                "project_versions",
                {
                    "id": vid,
                    "project_id": pid,
                    "number": 1,
                    "tts_engine": body.engine if body.project_type == "tts" else None,
                    "tts_variant": "v5dev" if body.project_type == "tts" and body.engine == "gpt-sovits-v5" else None,
                    "name": "v1",
                    "note": "",
                    "created_at": t,
                    "updated_at": t,
                },
            )
            c.db.update("projects", pid, {"active_version_id": vid})
            target.mkdir(parents=True, exist_ok=False)
            created = True
            root = c.version_dir(pid, vid)
            for name in ("traindata", "reg", "samples", "output", "jobs", "cache"):
                (root / name).mkdir(parents=True, exist_ok=True)
            from .family_config import initial_family_config

            if body.project_type == "tts":
                from ypuddin.tts.version_config import TtsConfigEnvelope, default_config, write_envelope

                write_envelope(c.tts_config_path(pid, vid), TtsConfigEnvelope(revision=1, config=default_config(body.engine)))
            else:
                initial = initial_family_config(c, body.family)
                initial = deep_merge(
                    initial,
                    {
                        "checkpoint": {"output_dir": str(c.default_runs_dir(pid, vid))},
                        "dataset": {"cache_dir": str(c.version_dir(pid, vid) / "cache")},
                    },
                )
                _write_project_config(c, pid, initial, vid)
            c.db.execute("RELEASE SAVEPOINT create_project")
        except BaseException:
            c.db.execute("ROLLBACK TO SAVEPOINT create_project")
            c.db.execute("RELEASE SAVEPOINT create_project")
            if created:
                shutil.rmtree(target, ignore_errors=True)
            raise
        return _project_row(c, c.db.fetchone("SELECT * FROM projects WHERE id=?", (pid,)))


def _get_project(c: ServiceContext, pid: str) -> dict[str, Any]:
    r = c.db.fetchone("SELECT * FROM projects WHERE id=?", (pid,))
    if not r:
        raise NotFound(f"project {pid} not found", code="project.not_found")
    return r


def _assert_not_deleting(c: ServiceContext, pid: str) -> None:
    assert_not_deleting(c, pid)


@router.get("/projects/{pid}", response_model=m.Project, response_model_exclude_unset=True)
def get_project(pid: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    return _project_row(c, _get_project(c, pid))


@router.patch(
    "/projects/{pid}", response_model=m.Project, response_model_exclude_unset=True,
    responses={code: {"model": m.ApiErrorResponse} for code in (404, 409, 422)},
)
def patch_project(pid: str, body: ProjectPatch, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    if "project_type" in body.model_fields_set:
        raise ApiError("创建后不能修改项目类型。", code="project.type_immutable", status=422)
    with c.db.lock:
        _get_project(c, pid)
        _assert_not_deleting(c, pid)
        if body.archived is False:
            assert_not_deleting(c, pid, _get_project(c, pid)["active_version_id"])
        if body.archived and _get_project(c, pid)["project_type"] == "tts" and c.db.fetchone(
            "SELECT id FROM tts_sources WHERE project_id=? AND state='checking'", (pid,)
        ):
            raise ApiError("请等待语音数据检查完成后再归档项目。", code="project.busy", status=409)
        if body.archived and _get_project(c, pid)["project_type"] == "tts":
            if c.db.fetchone("SELECT id FROM project_versions WHERE project_id=? AND (status='copying' OR busy IS NOT NULL)", (pid,)):
                raise ApiError("请等待版本复制或处理完成后再归档项目。", code="project.busy", status=409)
            jobs = c.db.fetchall("SELECT * FROM jobs WHERE project_id=?", (pid,))
            if any(row["status"] in {"queued", "scheduled", "running", "cancelling", "pausing", "interrupted"} or c.supervisor.is_running(row["id"]) for row in jobs):
                raise ApiError("请先等待语音任务结束或取消任务。", code="project.jobs_busy", status=409)
        fields = {
            k: (int(v) if isinstance(v, bool) else v) for k, v in body.model_dump().items() if v is not None
        }
        if "category" in body.model_fields_set:
            fields["category"] = body.category
        if body.active_version_id:
            assert_version_writable(c, pid, body.active_version_id)
        fields["updated_at"] = now()
        c.db.update("projects", pid, fields)
        result = _project_row(c, _get_project(c, pid))
    c.bus.publish("projects.changed", {"project_id": pid})
    return result


@router.post(
    "/projects/{pid}/cover",
    response_model=m.Project,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "crop": {
                                "type": "string",
                                "description": (
                                    "Optional JSON object with normalized x, y, width and height (0–1), "
                                    "relative to the EXIF-oriented image."
                                ),
                                "example": '{"x":0,"y":0.1,"width":1,"height":0.8}',
                            },
                        },
                    }
                }
            },
        }
    },
)
async def upload_project_cover(pid: str, request: Request, c: ServiceContext = Depends(ctx)) -> dict:
    original = _get_project(c, pid)
    data, crop = await read_cover_upload(request)
    encoded = await run_in_threadpool(thumbnail, data, crop)

    def save():
        with c.db.lock:
            row = _get_project(c, pid)
            _assert_not_deleting(c, pid)
            if row["created_at"] != original["created_at"]:
                raise ApiError(
                    "project was replaced during upload; retry", code="project.cover_conflict", status=409
                )
            try:
                replace_cover(c, row, encoded)
            except OSError as exc:
                raise ApiError(
                    "could not save the cover; the existing cover is preserved",
                    code="project.cover_write",
                    status=500,
                ) from exc
            return _project_row(c, _get_project(c, pid))

    return await run_in_threadpool(save)


@router.get(
    "/projects/{pid}/cover",
    response_class=Response,
    responses={200: {"content": {"image/webp": {"schema": {"type": "string", "format": "binary"}}}}},
)
def get_project_cover(pid: str, c: ServiceContext = Depends(ctx)) -> Response:
    with c.db.lock:
        path = cover_path(c, _get_project(c, pid))
        if path is None:
            raise NotFound("project has no cover", code="project.cover_not_found")
        data = path.read_bytes()
    return Response(
        data,
        media_type="image/webp",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.delete("/projects/{pid}/cover", response_model=m.Project)
def delete_project_cover(pid: str, c: ServiceContext = Depends(ctx)) -> dict:
    with c.db.lock:
        _assert_not_deleting(c, pid)
        remove_cover(c, _get_project(c, pid))
        return _project_row(c, _get_project(c, pid))


@router.get("/projects/{pid}/storage", response_model=m.ProjectStorage, response_model_exclude_unset=True)
def project_storage(pid: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    """Every folder deleting the project removes, with sizes and what keeps any of them."""
    from .project_deletion import deletions

    return deletions(c).storage(pid)


@router.delete(
    "/projects/{pid}", response_model=m.ProjectDeletionStarted, response_model_exclude_unset=True
)
def delete_project(
    pid: str,
    delete_files: bool = False,
    skip: list[str] = Query([], description="Listed folders the user chose to keep, such as an unplugged drive."),
    c: ServiceContext = Depends(ctx),
) -> dict[str, Any]:
    from .project_deletion import _project_busy, deletions

    service = deletions(c)
    if delete_files:
        # Files go in the background; the project is marked as deleting until its records go too.
        return {"ok": True, "task_id": service.start(pid, skip)}
    with c.db.lock:
        project = _get_project(c, pid)
        if error := _project_busy(c, pid, project):
            raise error
        records = [_records_path(c, row["id"]) for row in c.db.fetchall("SELECT id FROM datasets WHERE project_id=?", (pid,))]
        for source in c.db.fetchall("SELECT * FROM jobs WHERE project_id=? AND type='tts_train'", (pid,)):
            _preserve_tts_source(c, source)
        c.db.execute("DELETE FROM jobs WHERE project_id=?", (pid,))
        c.db.execute("DELETE FROM artifacts WHERE project_id=?", (pid,))
        c.db.execute("DELETE FROM project_deletions WHERE project_id=?", (pid,))
        c.db.execute("DELETE FROM version_deletions WHERE project_id=?", (pid,))
        c.db.delete("projects", pid)
    for record in records:
        record.unlink(missing_ok=True)
    c.bus.publish("projects.changed", {"project_id": pid})
    c.bus.publish("versions.changed", {"project_id": pid})
    return {"ok": True}


@router.get("/projects/{pid}/config")
def get_project_config(
    pid: str, c: ServiceContext = Depends(ctx), version_id: str | None = None
) -> dict[str, Any]:
    c.require_project_type(pid, "image")
    version = c.resolve_version(pid, version_id)
    if version["status"] != "ready":
        raise ApiError("version configuration is not ready", code="version.not_ready", status=409)
    f = c.config_path(pid, version_id)
    if f.exists():
        from ypuddin.config.export import project_config_for_storage

        from .source_roles import normalize_source_roles

        raw = json.loads(f.read_text(encoding="utf-8"))
        return project_config_for_storage(normalize_source_roles(c, pid, raw, version["id"]))
    from .environment import environment_attention_default

    cfg = TrainConfig()
    cfg.model.attention = environment_attention_default(c)
    return deep_merge(
        cfg.to_dict(),
        {
            "checkpoint": {"output_dir": str(c.default_runs_dir(pid, version_id))},
            "dataset": {"cache_dir": str(c.version_dir(pid, version_id) / "cache")},
        },
    )


@router.put("/projects/{pid}/config")
def put_project_config(
    pid: str, body: dict[str, Any], c: ServiceContext = Depends(ctx), version_id: str | None = None
) -> dict[str, Any]:
    c.require_project_type(pid, "image")
    from ypuddin.config.export import project_config_for_storage
    from ypuddin.train.native_resolution import clear_native_vram_resolution

    checkpoint = body.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("resume"):
        body = clear_native_vram_resolution(body)
    body = project_config_for_storage(body)
    reindex = []
    with c.db.lock:
        version = assert_version_writable(c, pid, version_id)
        from .source_roles import normalize_source_roles

        body = normalize_source_roles(c, pid, body, version["id"])
        reject_deleting_references(c, body)
        configured = {}
        purposes = {}
        for section in ("dataset", "validation"):
            value = body.get(section)
            for source in value.get("sources", []) if isinstance(value, dict) else []:
                if isinstance(source, dict) and source.get("path"):
                    path = str(Path(source["path"]).expanduser().resolve())
                    extension = _validate_caption_extension(source.get("caption_ext", "auto"))
                    if path in configured and configured[path] != extension:
                        raise ApiError(
                            "one source folder cannot have conflicting training/validation caption extensions",
                            code="dataset.caption_ext",
                        )
                    configured[path] = extension
                    if "is_reg" in source:
                        purpose = bool(source["is_reg"])
                        if path in purposes and purposes[path] != purpose:
                            raise ApiError(
                                "one source folder cannot have conflicting training/validation purposes",
                                code="dataset.purpose",
                            )
                        purposes[path] = purpose
        for dataset in c.db.fetchall(
            "SELECT id,path,caption_ext FROM datasets WHERE project_id=? AND version_id=?",
            (pid, version["id"]),
        ):
            extension = configured.get(str(Path(dataset["path"]).expanduser().resolve()))
            if extension is not None and extension != dataset["caption_ext"]:
                reindex.append((dataset["id"], extension))
        if reindex:
            assert_version_writable(c, pid, version["id"], data=True)
        _write_project_config(c, pid, body, version["id"])
        for dataset in c.db.fetchall(
            "SELECT id,path FROM datasets WHERE project_id=? AND version_id=?", (pid, version["id"])
        ):
            purpose = purposes.get(str(Path(dataset["path"]).expanduser().resolve()))
            if purpose is not None:
                c.db.update("datasets", dataset["id"], {"is_reg": int(purpose)})
        for did, extension in reindex:
            c.db.update("datasets", did, {"caption_ext": extension, "index_status": "indexing"})
            _records_path(c, did).unlink(missing_ok=True)
        c.db.update("project_versions", version["id"], {"updated_at": now()})
        c.db.update("projects", pid, {"updated_at": now()})
    for did, _ in reindex:
        _index_dataset(c, did)
    return body


class SourceRoleBody(BaseModel):
    config: dict[str, Any]


class SourceRole(BaseModel):
    path: str
    section: str
    is_reg: bool
    managed: bool
    root: str | None
    origin: str
    images: int | None


@router.post("/projects/{pid}/source-roles", response_model=list[SourceRole])
def project_source_roles(
    pid: str, body: SourceRoleBody, c: ServiceContext = Depends(ctx), version_id: str | None = None
) -> list[dict]:
    from .source_roles import describe_source_roles

    c.require_project_type(pid, "image")
    return describe_source_roles(c, pid, body.config, version_id)


class OutputBinding(BaseModel):
    directory_template: str
    name: str
    automatic_name: bool
    inherits_output_dir: bool


@router.post("/projects/{pid}/output-binding", response_model=OutputBinding)
def project_output_binding(
    pid: str, body: SourceRoleBody, c: ServiceContext = Depends(ctx), version_id: str | None = None
) -> dict[str, Any]:
    from .output_binding import output_binding

    c.require_project_type(pid, "image")
    return output_binding(c, pid, body.config, version_id)


def _validate_caption_extension(value: str) -> str:
    from ypuddin.data.index import IMAGE_EXTS

    if value == "auto":
        return value
    if (
        not isinstance(value, str)
        or not re.fullmatch(r"\.[A-Za-z0-9][A-Za-z0-9._-]{0,31}", value)
        or value.lower() in IMAGE_EXTS
        or value.lower() in {".mask", ".mask.png"}
    ):
        raise ApiError(
            "caption_ext must be auto or a sidecar suffix such as .txt or .json, not an image, mask or path",
            code="dataset.caption_ext",
        )
    return value


def _write_project_config(
    c: ServiceContext, pid: str, body: dict[str, Any], version_id: str | None = None
) -> None:
    """Caller holds the DB lock to serialize config edits with dataset source registration."""
    from ypuddin.config.export import project_config_for_storage

    body = project_config_for_storage(body)
    d = c.config_path(pid, version_id).parent
    d.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=d, suffix=".tmp", delete=False) as fp:
        temporary = Path(fp.name)
        try:
            json.dump(body, fp, indent=2, ensure_ascii=False)
        except BaseException:
            fp.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(d / "config.json")
    finally:
        temporary.unlink(missing_ok=True)


# --------------------------------------------------------------------------- datasets
class VersionBody(BaseModel):
    # Keep extra keys for owner-specific checks; image copies still ignore them.
    model_config = ConfigDict(extra="allow")
    name: str = Field(min_length=1, max_length=100, pattern=r".*\S.*")
    note: str = Field("", max_length=4000)
    source_version_id: str | None = None
    data_mode: Literal["copy", "empty"] = "copy"
    copy_config: bool = True
    family: Literal["anima", "krea2", "sdxl", "flux2", "flux3", "moss_image", "toy"] | None = None
    engine: Literal["voxcpm1.5", "gpt-sovits-v5"] | None = None
    variant: Literal["v5dev", "v5turbo"] | None = None


class VersionPatch(BaseModel):
    project_type: Literal["image", "tts"] | None = None
    name: str | None = Field(None, min_length=1, max_length=100, pattern=r".*\S.*")
    note: str | None = Field(None, max_length=4000)
    archived: bool | None = None
    display_family: Literal["anima", "krea2", "sdxl", "flux2", "flux3", "moss_image", "toy"] | None = None


@router.get("/archived-versions", response_model=list[m.ArchivedProjectVersion] | m.ArchivedVersionPage)
def archived_versions(
    q: str = Query("", max_length=500),
    project_id: str | None = None,
    project_type: Literal["image", "tts"] | None = None,
    sort: Literal["updated", "created", "name"] = "updated",
    page: int | None = Query(None, ge=1),
    page_size: int = Query(24, ge=1, le=200),
    c: ServiceContext = Depends(ctx),
) -> list[dict] | dict:
    where, values = ["v.archived=1"], []
    if project_id is not None:
        where.append("v.project_id=?")
        values.append(project_id)
    if project_type is not None:
        where.append("p.project_type=?")
        values.append(project_type)
    if q.strip():
        columns = ("v.name", "v.id", "v.note", "p.name", "p.id")
        where.append("(" + " OR ".join(f"{column} LIKE ? ESCAPE '\\'" for column in columns) + ")")
        pattern = "%" + q.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        values.extend([pattern] * len(columns))
    source = " FROM project_versions v JOIN projects p ON p.id=v.project_id WHERE " + " AND ".join(where)
    order = {"updated": "v.updated_at DESC", "created": "v.created_at DESC", "name": "lower(v.name),v.name"}[sort]
    with c.db.lock:
        total = c.db.fetchone("SELECT count(*) n" + source, tuple(values))["n"]
        rows = c.db.fetchall(
            "SELECT v.*" + source + f" ORDER BY {order},v.id" + (" LIMIT ? OFFSET ?" if page is not None else ""),
            tuple(values) + ((page_size, (page - 1) * page_size) if page is not None else ()),
        )
        projects = {}
        items = []
        for row in rows:
            pid = row["project_id"]
            if pid not in projects:
                projects[pid] = _get_project(c, pid)
            project = projects[pid]
            items.append({
                **version_row(c, row),
                "project_name": project["name"],
                "project_archived": bool(project["archived"]),
                "project_category": project["category"],
                "project_cover_url": cover_url(c, project),
            })
        return {"items": items, "total": total, "page": page, "page_size": page_size} if page is not None else items


@router.get("/projects/{pid}/versions", response_model=list[m.ProjectVersion])
def list_versions(pid: str, include_archived: bool = True, c: ServiceContext = Depends(ctx)) -> list[dict]:
    with c.db.lock:
        _get_project(c, pid)
        sql = "SELECT * FROM project_versions WHERE project_id=?" + (
            "" if include_archived else " AND archived=0"
        )
        return [version_row(c, r) for r in c.db.fetchall(sql + " ORDER BY created_at", (pid,))]


@router.post(
    "/projects/{pid}/versions", status_code=202, response_model=m.ProjectVersion,
    responses={code: {"model": m.ApiErrorResponse} for code in (400, 404, 409, 422)},
)
def create_version(pid: str, body: VersionBody, c: ServiceContext = Depends(ctx)) -> dict:
    speech = _get_project(c, pid)["project_type"] == "tts"
    if speech and {"family", "display_family"} & body.model_fields_set:
        raise ApiError("语音版本不能设置图像模型类型。", code="project.type_mismatch", status=409)
    if not speech and {"engine", "variant"} & body.model_fields_set:
        raise ApiError("图像版本不能设置语音模型类型。", code="project.type_mismatch", status=409)
    return c.versions.create(
        pid,
        body.name.strip(),
        body.note,
        body.source_version_id,
        body.data_mode,
        body.copy_config,
        family=body.family,
        engine=body.engine,
        variant=body.variant,
        variant_provided="variant" in body.model_fields_set,
    )


@router.get("/projects/{pid}/versions/{vid}", response_model=m.ProjectVersion)
def get_version(pid: str, vid: str, c: ServiceContext = Depends(ctx)) -> dict:
    with c.db.lock:
        return version_row(c, c.resolve_version(pid, vid))


@router.get("/projects/{pid}/versions/{vid}/delete-preview", response_model=m.ProjectStorage)
def version_delete_preview(pid: str, vid: str, c: ServiceContext = Depends(ctx)) -> dict:
    from .project_deletion import deletions

    return deletions(c).storage(pid, version_id=vid)


@router.delete("/projects/{pid}/versions/{vid}", status_code=202, response_model=m.ProjectDeletionStarted)
def delete_version(
    pid: str,
    vid: str,
    skip: list[str] = Query([], description="Listed locations to keep."),
    c: ServiceContext = Depends(ctx),
) -> dict:
    from .project_deletion import deletions

    return {"ok": True, "task_id": deletions(c).start(pid, skip, version_id=vid)}


@router.patch(
    "/projects/{pid}/versions/{vid}", response_model=m.ProjectVersion,
    responses={code: {"model": m.ApiErrorResponse} for code in (400, 404, 409, 422)},
)
def patch_version(pid: str, vid: str, body: VersionPatch, c: ServiceContext = Depends(ctx)) -> dict:
    with c.db.lock:
        row = c.resolve_version(pid, vid)
        assert_not_deleting(c, pid, vid)
        if "project_type" in body.model_fields_set:
            raise ApiError("版本类型由项目决定。", code="project.type_immutable", status=422)
        project = _get_project(c, pid)
        if project["archived"]:
            raise ApiError("项目已归档，请先恢复项目再修改版本。", code="project.archived", status=409)
        if project["project_type"] == "tts":
            if "display_family" in body.model_fields_set:
                raise ApiError("语音版本不能设置图像模型类型。", code="project.type_mismatch", status=409)
        if row["busy"] or row["status"] == "copying":
            raise ApiError("wait for version copy to finish", code="version.busy", status=409)
        fields = {
            k: (int(v) if isinstance(v, bool) else v.strip() if k == "name" else v)
            for k, v in body.model_dump().items()
            if v is not None
        }
        if "display_family" in body.model_fields_set:
            fields["display_family"] = body.display_family
        if fields.get("name") and c.db.fetchone(
            "SELECT id FROM project_versions WHERE project_id=? AND name=? AND id<>?",
            (pid, fields["name"], vid),
        ):
            raise ApiError("a version with this name already exists", code="version.duplicate", status=409)
        next_active = None
        if body.archived:
            if c.db.fetchone("SELECT id FROM tts_sources WHERE version_id=? AND state='checking'", (vid,)):
                raise ApiError("请等待语音数据检查完成后再归档版本。", code="version.busy", status=409)
            if c.db.fetchone(f"SELECT id FROM jobs WHERE version_id=? AND status IN {ACTIVE_JOBS[:-1]},'interrupted')", (vid,)):
                raise ApiError("version has queued or running jobs", code="version.jobs_busy", status=409)
            if _get_project(c, pid)["project_type"] == "tts" and any(
                c.supervisor.is_running(item["id"]) for item in c.db.fetchall("SELECT id FROM jobs WHERE version_id=?", (vid,))
            ):
                raise ApiError("请等待语音任务进程退出。", code="version.jobs_busy", status=409)
            if _get_project(c, pid)["active_version_id"] == vid:
                fallback = c.db.fetchone(
                    "SELECT id FROM project_versions WHERE project_id=? AND id<>? AND archived=0 "
                    "AND status='ready' AND busy IS NULL "
                    "AND id NOT IN (SELECT version_id FROM version_deletions) ORDER BY created_at DESC LIMIT 1",
                    (pid, vid),
                )
                if not fallback:
                    raise ApiError(
                        "keep at least one ready, unarchived version", code="version.active", status=409
                    )
                next_active = fallback["id"]
        fields["updated_at"] = now()
        c.db.execute("BEGIN IMMEDIATE")
        try:
            if next_active:
                c.db.update("projects", pid, {"active_version_id": next_active, "updated_at": now()})
            c.db.update("project_versions", vid, fields)
            c.db.execute("COMMIT")
        except BaseException:
            c.db.execute("ROLLBACK")
            raise
        result = version_row(c, c.resolve_version(pid, vid))
    c.bus.publish("projects.changed", {"project_id": pid, "version_id": vid})
    c.bus.publish("versions.changed", {"project_id": pid, "version_id": vid})
    return result


class DatasetBody(BaseModel):
    version_id: str | None = None
    path: str
    folder_name: str = Field("", max_length=100)
    repeats: int = Field(1, ge=1, le=1_000_000)
    caption_ext: str = "auto"
    is_reg: bool = False
    prior_weight: float = Field(1.0, ge=0)
    class_prompt: str | None = None

    @field_validator("folder_name")
    @classmethod
    def valid_folder_name(cls, value: str) -> str:
        from .dataset_uploads import import_folder_name

        return import_folder_name(value)


def _dataset_config(
    c: ServiceContext, pid: str, version_id: str | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg = get_project_config(pid, c, version_id)
    dataset = cfg.setdefault("dataset", {})
    if not isinstance(dataset, dict):
        raise ApiError("project dataset config must be an object", code="config.invalid")
    sources = dataset.setdefault("sources", [])
    if not isinstance(sources, list) or any(not isinstance(item, dict) for item in sources):
        raise ApiError("project dataset.sources must be a list of objects", code="config.invalid")
    return cfg, sources


def _same_source(path: Any, expected: str) -> bool:
    return isinstance(path, str) and Path(path).expanduser().resolve() == Path(expected).resolve()


def _check_dataset_companions(c: ServiceContext, source: dict, field: str) -> tuple[str, dict[str, str]]:
    from ypuddin.data.pairs import paired_paths

    path = Path(source[field]).expanduser()
    if not c.is_allowed(path):
        raise ApiError("配对图片目录不在允许访问的范围内。", code="fs.forbidden", status=403)
    if path.is_symlink():
        raise ApiError("配对图片目录不能是符号链接。", code="dataset.pairing", status=422)
    source[field] = str(path.resolve())
    try:
        return field, paired_paths(DatasetSourceConfig.model_validate(source), field)
    except (ValueError, OSError) as error:
        raise ApiError(str(error), code="dataset.pairing", status=422) from error


def _register_dataset(
    c: ServiceContext,
    pid: str,
    body: DatasetBody,
    *,
    did: str | None = None,
    version_id: str | None = None,
    internal: bool = False,
    origin_path: str | None = None,
    caption: dict[str, Any] | None = None,
) -> str:
    """Register the source and add it to the project's training draft under one lock."""
    p = Path(body.path).expanduser().resolve()
    if not p.is_dir():
        raise NotFound(f"directory not found: {p}", code="fs.not_found")
    source = body.model_dump(exclude={"version_id", "folder_name"}) | {"path": str(p)}
    did = did or new_id("d")
    with c.db.lock:
        version = c.resolve_version(pid, version_id or body.version_id)
        reject_deleting_references(c, source)
        if not internal:
            assert_version_writable(c, pid, version["id"], data=True)
        if any(
            _same_source(row["path"], str(p))
            for row in c.db.fetchall("SELECT path FROM datasets WHERE version_id=?", (version["id"],))
        ):
            raise ApiError(
                "this dataset directory is already registered", code="dataset.duplicate", status=409
            )
        config, sources = _dataset_config(c, pid, version["id"])
        previous = json.loads(json.dumps(config))
        matching = [
            item
            for item in [*sources, *config.get("validation", {}).get("sources", [])]
            if _same_source(item.get("path"), str(p))
            or (origin_path is not None and _same_source(item.get("path"), origin_path))
        ]
        if not matching:
            sources.append(source)
        else:
            explicit = body.model_dump(exclude={"version_id", "folder_name"}, exclude_unset=True) | {"path": str(p)}
            for item in matching:
                item.update(explicit)  # Preserve each source's role and all unedited advanced settings.
            source = {key: matching[0].get(key, value) for key, value in source.items()}
        _validate_caption_extension(source["caption_ext"])
        from .source_roles import managed_source_role

        role = managed_source_role(c, pid, version["id"], str(p))
        if role is not None:
            source["is_reg"] = role[0]
            for item in [*sources, *config.get("validation", {}).get("sources", [])]:
                if _same_source(item.get("path"), str(p)):
                    item["is_reg"] = role[0]
        if caption is not None:
            from ypuddin.config.schema import CaptionConfig

            source["caption"] = CaptionConfig.model_validate(caption).model_dump()
            for item in matching:
                item["caption"] = source["caption"]
        c.db.execute("BEGIN IMMEDIATE")
        written = False
        try:
            c.db.insert(
                "datasets",
                {
                    "id": did,
                    "project_id": pid,
                    "version_id": version["id"],
                    "origin_path": origin_path,
                    **{key: value for key, value in source.items() if key not in {"caption", "pair_path", "reference_dir"}},
                    "is_reg": int(source["is_reg"]),
                    "created_at": now(),
                    "index_status": "indexing",
                    "stats_json": "{}",
                },
            )
            _write_project_config(c, pid, config, version["id"])
            written = True
            c.db.update("projects", pid, {"updated_at": now()})
            from .dataset_edit_status import register_baseline

            register_baseline(c, did)
            c.db.execute("COMMIT")
        except BaseException:
            c.db.execute("ROLLBACK")
            if written:
                _write_project_config(c, pid, previous, version["id"])
            raise
    c.bus.publish(
        "dataset.changed", {"dataset_id": did, "project_id": pid, "version_id": version["id"], "reason": "added"}
    )
    return did


def _register_upload(
    c: ServiceContext,
    pid: str,
    batch: UploadBatch,
    version_id: str | None = None,
    progress: ImportProgress | None = None,
) -> list[str]:
    from .dataset_edit_status import image_paths, register_baseline

    with c.versions.mutation(pid, version_id) as version:
        prior_paths = {row["id"]: image_paths(row["path"]) for row in c.db.fetchall(
            "SELECT id,path FROM datasets WHERE version_id=?", (version["id"],)
        )}
        with staged_upload(
            c.version_dir(pid, version["id"]),
            batch,
            dataset_root=c.dataset_dir(pid, version["id"], is_reg=batch.is_reg),
            progress=progress,
        ) as directories:
            if progress:
                progress.set_phase("registering")
            with c.db.lock:
                managed_root = c.dataset_dir(pid, version["id"], is_reg=batch.is_reg).resolve()
                config, sources = _dataset_config(c, pid, version["id"])
                previous = json.loads(json.dumps(config))
                rows = c.db.fetchall("SELECT * FROM datasets WHERE version_id=?", (version["id"],))
                configured = [*sources, *config.get("validation", {}).get("sources", [])]
                selected: dict[str, dict] = {}
                additions = []
                for directory in directories:
                    directory = directory.resolve()
                    # An existing source already recurses into this directory. Reuse
                    # it and keep its caption/repeat/regularization options unchanged.
                    ancestors = [row for row in rows if directory.is_relative_to(Path(row["path"]).resolve())]
                    if len(ancestors) > 1:
                        raise ApiError(
                            f"overlapping dataset sources already cover {directory.name}",
                            code="dataset.overlap",
                            status=409,
                        )
                    if ancestors:
                        if not Path(ancestors[0]["path"]).resolve().is_relative_to(managed_root):
                            raise ApiError(
                                "an existing source spans the training and regularization directories",
                                code="dataset.overlap",
                                status=409,
                            )
                        selected[ancestors[0]["id"]] = ancestors[0]
                        continue
                    if any(Path(row["path"]).resolve().is_relative_to(directory) for row in rows):
                        raise ApiError(
                            f"a child of {directory.name} is already a dataset; import that child folder instead",
                            code="dataset.overlap",
                            status=409,
                        )
                    matching = [
                        source
                        for source in configured
                        if isinstance(source.get("path"), str)
                        and source["path"].strip()
                        and directory.is_relative_to(Path(source["path"]).expanduser().resolve())
                    ]
                    # A draft may already reference the managed root without an index
                    # record. Index that same source instead of adding a duplicate child.
                    source_path = directory
                    if matching:
                        paths = {Path(source["path"]).expanduser().resolve() for source in matching}
                        if len(paths) != 1:
                            raise ApiError(
                                f"overlapping configured sources cover {directory.name}",
                                code="dataset.overlap",
                                status=409,
                            )
                        source_path = paths.pop()
                        if not source_path.is_relative_to(managed_root):
                            raise ApiError(
                                "a configured source spans the training and regularization directories",
                                code="dataset.overlap",
                                status=409,
                            )
                        if any(Path(row["path"]).resolve().is_relative_to(source_path) for row in rows):
                            raise ApiError(
                                f"configured source {source_path.name} overlaps an indexed child dataset",
                                code="dataset.overlap",
                                status=409,
                            )
                        existing = next(
                            (row for row in selected.values() if Path(row["path"]) == source_path), None
                        )
                        if existing:
                            continue
                    elif any(
                        isinstance(source.get("path"), str)
                        and source["path"].strip()
                        and Path(source["path"]).expanduser().resolve().is_relative_to(directory)
                        for source in configured
                    ):
                        raise ApiError(
                            f"a child of {directory.name} is already configured; import that child folder instead",
                            code="dataset.overlap",
                            status=409,
                        )
                    source = DatasetBody(
                        path=str(source_path),
                        repeats=batch.repeats,
                        is_reg=batch.is_reg,
                        prior_weight=batch.prior_weight,
                        class_prompt=batch.class_prompt,
                        caption_ext=batch.caption_ext,
                    ).model_dump(exclude={"version_id", "folder_name"})
                    if matching:
                        source.update({key: matching[0][key] for key in source if key in matching[0]})
                        source["path"] = str(source_path)
                        source["is_reg"] = batch.is_reg
                    else:
                        sources.append(source)
                    _validate_caption_extension(source["caption_ext"])
                    row = {
                        "id": new_id("d"),
                        "project_id": pid,
                        "version_id": version["id"],
                        "origin_path": None,
                        **{key: value for key, value in source.items() if key not in {"pair_path", "reference_dir"}},
                        "is_reg": int(source["is_reg"]),
                        "created_at": now(),
                        "index_status": "indexing",
                        "stats_json": "{}",
                    }
                    additions.append(row)
                    selected[row["id"]] = row
                # One transaction covers every concept and the draft. The staging
                # context restores only this upload's new files if registration fails.
                c.db.execute("BEGIN IMMEDIATE")
                written = False
                try:
                    for row in additions:
                        c.db.insert("datasets", row)
                    for did in selected:
                        c.db.update("datasets", did, {"index_status": "indexing"})
                    _write_project_config(c, pid, config, version["id"])
                    written = True
                    c.db.update("projects", pid, {"updated_at": now()})
                    for did, row in selected.items():
                        register_baseline(c, did, rel_paths=image_paths(row["path"]) - prior_paths.get(did, set()))
                    c.db.execute("COMMIT")
                except BaseException:
                    c.db.execute("ROLLBACK")
                    if written:
                        _write_project_config(c, pid, previous, version["id"])
                    raise
    for did in selected:
        c.bus.publish(
            "dataset.changed",
            {"dataset_id": did, "project_id": pid, "version_id": version["id"], "reason": "imported"},
        )
    return list(selected)


def _records_path(c: ServiceContext, did: str) -> Path:
    return c.data_root / "datasets" / f"{did}.json"


def _refresh_dataset(c: ServiceContext, row: dict[str, Any], *, force: bool = False) -> dict[str, Any]:
    """Return the dataset as indexed now; files changed elsewhere are re-indexed in the background."""
    from .dataset_refresh import refresher

    refresher(c).request(row, force=force)
    return row


def _index_error(error: Exception) -> str:
    if isinstance(error, (FileNotFoundError, NotADirectoryError)):
        return "数据集目录不存在或无法访问。"
    if isinstance(error, PermissionError):
        return "没有权限读取数据集目录。"
    return str(error)


def _index_dataset(
    c: ServiceContext,
    did: str,
    *,
    listing: Any = None,
    signature: str | None = None,
    refresh: bool = False,
    task: str | None = None,
) -> None:
    """Rebuild a dataset's index records.

    ``refresh`` marks a re-index started by a read: it leaves the dataset editable and gives way to
    an index someone requested meanwhile. ``listing`` and ``signature`` reuse the walk that found the
    change, so the folder is listed once.
    """
    from .dataset_refresh import dataset_signature, indexed_mask, refresher

    service = refresher(c)
    with service.index_lock(did):
        row = c.db.fetchone("SELECT * FROM datasets WHERE id=?", (did,))
        if not row or refresh and row["index_status"] == "indexing":
            return
        src = DatasetSourceConfig(
            path=row["path"],
            repeats=row["repeats"],
            caption_ext=row["caption_ext"],
            is_reg=bool(row["is_reg"]),
            prior_weight=row["prior_weight"],
            class_prompt=row["class_prompt"],
        )
        if signature is None:
            signature, listing = dataset_signature(row)
        service.checked(did)

        def progress(done: int, total: int) -> None:
            c.bus.publish("job.cache_progress", {"job_id": did, "kind": "index", "done": done, "total": total})
            if task is not None and c.background_tasks is not None:
                c.background_tasks.update(task, done=done, total=total)

        def superseded(current: dict[str, Any] | None) -> bool:
            return (
                current is None
                or any(current[key] != row[key] for key in ("path", "caption_ext"))
                or refresh and current["index_status"] == "indexing"
            )

        temporary = None
        try:
            db = IndexDB(c.service_cache_dir("index") / "index.sqlite")
            try:
                records = scan_sources(
                    [src],
                    index_db=db,
                    progress=progress,
                    listings={row["path"]: listing} if listing is not None else None,
                )
            finally:
                db.close()
            res: dict[tuple[int, int], int] = {}
            ars: dict[str, int] = {}
            for r in records:
                res[(r.width, r.height)] = res.get((r.width, r.height), 0) + 1
                ar = round(r.width / r.height, 1)
                ars[str(ar)] = ars.get(str(ar), 0) + 1
            indexed = [r.to_dict() | {"has_mask": indexed_mask(r.mask_path)} for r in records]
            stats = {
                "images": len(records),
                "captioned": sum(1 for r in records if r.caption_path),
                "resolutions": [
                    {"w": w, "h": h, "count": n} for (w, h), n in sorted(res.items(), key=lambda x: -x[1])[:50]
                ],
                "ar_hist": [{"ar": k, "count": v} for k, v in sorted(ars.items(), key=lambda x: float(x[0]))],
                "masks": sum(r["has_mask"] for r in indexed),
                # The pre-scan signature leaves concurrent filesystem changes detectable on the next check.
                "_source_signature": signature,
            }
            path = _records_path(c, did)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(indexed, stream)
            with c.db.lock:
                if superseded(c.db.fetchone("SELECT * FROM datasets WHERE id=?", (did,))):
                    return
                temporary.replace(path)
                c.db.update("datasets", did, {"index_status": "ready", "stats_json": json.dumps(stats)})
        except Exception as e:  # noqa: BLE001
            with c.db.lock:
                current = c.db.fetchone("SELECT * FROM datasets WHERE id=?", (did,))
                if superseded(current):
                    return
                stats = json.loads(current["stats_json"] or "{}")
                stats.update(error=_index_error(e), _source_signature=signature)
                c.db.update("datasets", did, {"index_status": "failed", "stats_json": json.dumps(stats)})
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    c.bus.publish("dataset.changed", {
        "dataset_id": did, "project_id": row["project_id"], "version_id": row.get("version_id"),
        "reason": "indexed",
    })


def _dataset_row(c: ServiceContext, r: dict[str, Any], *, include_cache: bool = True) -> dict[str, Any]:
    from .routes_dataset_management import can_rename, included, source_states
    from .source_roles import managed_source_role
    states = source_states(c, r)
    exact = next((state[3] for state in states if state[0] == Path(r["path"]).resolve()), None)
    stats = json.loads(r["stats_json"] or "{}")
    stats.pop("_source_signature", None)
    if r["index_status"] == "ready":
        records = _records(c, r["id"])
        stats["training_images"] = sum(included(record["path"], states) for record in records)
        stats["held_out_images"] = len(records) - stats["training_images"]
    role = managed_source_role(c, r["project_id"], r.get("version_id"), r["path"])
    source = {
        "id": r["id"],
        "project_id": r["project_id"],
        "version_id": r.get("version_id"),
        "path": r["path"],
        "repeats": exact.get("repeats", r["repeats"]) if exact else r["repeats"],
        "can_rename": can_rename(c, r),
        "can_append": bool(role and Path(r["path"]).absolute() == Path(r["path"]).resolve()),
        "caption_ext": r["caption_ext"],
        "is_reg": role[0] if role is not None else bool(r["is_reg"]),
        "prior_weight": r["prior_weight"],
        "class_prompt": r["class_prompt"],
        "pair_path": exact.get("pair_path") if exact else None,
        "reference_dir": exact.get("reference_dir") if exact else None,
        "created_at": r["created_at"],
    }
    from .dataset_refresh import refresher

    return {
        "source": source,
        "masked_loss": bool(get_project_config(r["project_id"], c, r.get("version_id")).get("dataset", {}).get("masked_loss", False)) if r.get("project_id") else False,
        "stats": stats,
        "index_status": r["index_status"],
        # Files changed outside the studio are being indexed; the dataset stays editable meanwhile.
        "refreshing": refresher(c).refreshing(r["id"]),
        "cache": _cache_stats(c, r) if include_cache else {},
    }


def _cache_stats(c: ServiceContext, r: dict[str, Any]) -> dict[str, Any]:
    """Latent-cache coverage of this dataset under the project's current draft config.

    Keys depend on the training resolutions, bucketing and the family's latent fingerprint, so the
    project draft (or defaults) decides what counts as cached. Text encodings are keyed by the
    transformed caption variants and are only knowable at train time, so they are not reported.
    """
    if not r.get("project_id"):
        return {}
    try:
        from ypuddin.data import BucketManager, LatentCache
        from ypuddin.data.dataset import expand_items
        from ypuddin.data.index import ImageRecord
        from ypuddin.models import get_family

        raw = get_project_config(r["project_id"], c, r.get("version_id"))
        source_path = Path(r["path"]).expanduser().resolve()
        matching = [
            src
            for src in raw.get("dataset", {}).get("sources", [])
            if Path(src["path"]).expanduser().resolve() == source_path
        ]
        raw.setdefault("dataset", {})["sources"] = matching or [{"path": r["path"], "repeats": r["repeats"]}]
        cfg = TrainConfig.model_validate(raw)
        if (
            cfg.dataset.resolution_mode == "native"
            and cfg.dataset.native_max_pixels_mode == "auto_vram"
            and cfg.dataset.native_max_pixels_resolved is None
        ):
            return {"status": "not_ready", "reason": "native_area_unresolved"}
        family = get_family(cfg.model.family)
        recs = [
            ImageRecord(**{k: v for k, v in rec.items() if k in ImageRecord.__dataclass_fields__})
            for rec in _records(c, r["id"])
        ]
        from .routes_dataset_management import included, source_states

        # Exclusions belong to this dataset's configured source. A dataset outside the
        # configured sources is measured whole, like the path fallback above.
        states = [state for state in source_states(c, r) if state[0] == source_path]
        if states:
            recs = [record for record in recs if included(record.path, states)]
        if not recs:
            return {}
        ds = cfg.dataset
        from dataclasses import replace

        recs = [replace(rec, source_index=i) for i in range(len(ds.sources)) for rec in recs]
        bm = BucketManager(
            []
            if ds.resolution_mode == "native"
            else sorted(
                {resolution for src in ds.sources for resolution in (src.resolutions or ds.resolutions)}
            ),
            align=family.spec.latent.align,
            step=family.spec.latent.align if ds.resolution_mode == "native" else ds.bucket_step,
            aspect_ratio_limit=ds.aspect_ratio_limit,
            area_tolerance=ds.area_tolerance,
            no_upscale=ds.bucket_no_upscale,
        )
        items = expand_items(recs, ds.sources, ds, bm)
        cache_root = c.cache_dir(r["project_id"], r.get("version_id"))
        if cfg.training.task == "edit" or cfg.training.task == "slider" and cfg.slider.mode == "image":
            from ypuddin.data.dataset import prepare_data_layout
            from ypuddin.data.index import IndexDB

            field = "reference_dir" if cfg.training.task == "edit" else "pair_path"
            for source in ds.sources:
                path = getattr(source, field)
                if path and not c.is_allowed(Path(path)):
                    raise ValueError("配对图片目录不在允许访问的范围内。")
            local_cfg = cfg.model_copy(deep=True)
            local_cfg.validation.enabled = False
            index = IndexDB(cache_root / "index.sqlite")
            try:
                items = prepare_data_layout(local_cfg, family.spec.latent, index_db=index).items
            finally:
                index.close()
        import torch

        from ypuddin.models.fingerprints import fingerprint_cache

        devices = gpu_info()
        from ypuddin.models.precision import model_load_precision

        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[model_load_precision(cfg.model)]
        if cfg.memory.no_half_vae or not devices or devices[0]["kind"] == "mps":
            dtype = torch.float32
        with fingerprint_cache(cache_root / "fingerprints"):
            latent_identity = family.latent_fingerprint(cfg.model, dtype=dtype)
            if cfg.model.family in {"anima", "krea2", "flux3", "moss_image"}:
                from ypuddin.models.vae_tiling import tiled_latent_fingerprint

                latent_identity = tiled_latent_fingerprint(
                    latent_identity,
                    vae_tiling=cfg.memory.vae_tiling,
                    cache_encode_tiled=cfg.memory.cache_encode_tiled,
                )
        lc = LatentCache(cache_root / "latents")
        from ypuddin.data.dataset import item_latent_key

        keys = {
            item_latent_key(it, latent_identity, flip)
            for main in items
            for it in (main, *[peer for peer in (main.pair, main.reference) if peer is not None])
            for flip in ((False, True) if ds.flip else (False,))
        }
        cached = sum(1 for k in keys if lc.has(k))
        return {"status": "ready", "latents": {"cached": cached, "total": len(keys)}, "cache_dir": str(cache_root)}
    except Exception as e:  # noqa: BLE001 - statistics must never break the dataset endpoint
        return {"status": "error", "error": str(e)}


@router.get("/projects/{pid}/datasets", response_model=list[m.DatasetInfo], response_model_exclude_unset=True)
def list_datasets(
    pid: str,
    c: ServiceContext = Depends(ctx),
    version_id: str | None = None,
    include_cache: bool = True,
    refresh: bool = Query(False, description="Check the folders for changes now instead of when next due."),
) -> list[dict[str, Any]]:
    c.require_project_type(pid, "image")
    version = c.resolve_version(pid, version_id)
    return [
        _dataset_row(c, _refresh_dataset(c, r, force=refresh), include_cache=include_cache)
        for r in c.db.fetchall(
            "SELECT * FROM datasets WHERE version_id=? ORDER BY created_at", (version["id"],)
        )
    ]


def _imported_datasets(c: ServiceContext, ids: list[str], background_tasks: BackgroundTasks) -> dict[str, Any]:
    datasets = []
    for did in ids:
        background_tasks.add_task(_index_dataset, c, did)
        datasets.append(_dataset_row(c, _get_dataset(c, did)))
    return {**datasets[0], "datasets": datasets}


@router.post(
    "/projects/{pid}/datasets",
    status_code=201,
    response_model=m.DatasetUploadInfo,
    response_model_exclude_unset=True,
)
def add_dataset(
    pid: str,
    body: DatasetBody,
    background_tasks: BackgroundTasks,
    c: ServiceContext = Depends(ctx),
    version_id: str | None = None,
    progress_id: str | None = None,
) -> dict[str, Any]:
    c.require_project_type(pid, "image")
    with c.import_admission(), c.import_progress.track(pid, progress_id, "validating") as progress:
        version = c.resolve_version(pid, version_id or body.version_id)
        path = Path(body.path).expanduser()
        with server_zip(c, path) as archive:
            if archive is None:
                ids = [c.versions.import_directory(pid, version["id"], body, progress=progress)]
            else:
                _validate_caption_extension(body.caption_ext)
                batch = UploadBatch(
                    files=[archive], name=path.stem, **body.model_dump(exclude={"path", "version_id"})
                )
                ids = _register_upload(c, pid, batch, version["id"], progress)
    return _imported_datasets(c, ids, background_tasks)


@router.get("/projects/{pid}/datasets/import-progress/{progress_id}", response_model=m.DatasetImportProgress)
async def dataset_import_progress(pid: str, progress_id: str, request: Request) -> dict[str, Any]:
    # This route intentionally performs no database lookup or thread-pool dependency:
    # callers can poll while a dataset registration holds the database lock.
    return request.app.state.ctx.import_progress.get(pid, progress_id)


@router.post(
    "/projects/{pid}/datasets/upload",
    response_model=m.DatasetUploadInfo,
    response_model_exclude_unset=True,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["files"],
                        "properties": {
                            "files": {"type": "array", "items": {"type": "string", "format": "binary"}},
                            "name": {"type": "string", "maxLength": 100},
                            "repeats": {"type": "integer", "minimum": 1, "maximum": 1_000_000, "default": 1},
                            "is_reg": {"type": "boolean", "default": False},
                            "prior_weight": {"type": "number", "minimum": 0, "default": 1},
                            "class_prompt": {"type": "string"},
                            "caption_ext": {"type": "string", "default": "auto"},
                            "folder_name": {"type": "string", "default": ""},
                        },
                    }
                }
            },
        }
    },
)
async def upload_dataset(
    pid: str,
    request: Request,
    background_tasks: BackgroundTasks,
    c: ServiceContext = Depends(ctx),
    version_id: str | None = None,
    progress_id: str | None = None,
) -> dict[str, Any]:
    c.require_project_type(pid, "image")
    with c.import_admission(), c.import_progress.track(pid, progress_id, "receiving") as progress:
        version = await run_in_threadpool(assert_version_writable, c, pid, version_id, data=True)
        async with read_upload(request, progress) as batch:
            ids = await run_in_threadpool(_register_upload, c, pid, batch, version["id"], progress)
    return _imported_datasets(c, ids, background_tasks)


def _get_dataset(c: ServiceContext, did: str) -> dict[str, Any]:
    r = c.db.fetchone("SELECT * FROM datasets WHERE id=?", (did,))
    if not r:
        raise NotFound(f"dataset {did} not found", code="dataset.not_found")
    return r


def _assert_upload_session_target(c: ServiceContext, session: UploadSession) -> None:
    c.require_project_type(session.pid, "image")
    assert_version_writable(c, session.pid, session.vid, data=True)
    if session.body.target_dataset_id:
        row = _get_dataset(c, session.body.target_dataset_id)
        if row["project_id"] != session.pid or row["version_id"] != session.vid:
            raise NotFound("上传目标不存在。", code="dataset.not_found")


@router.post("/projects/{pid}/datasets/upload-sessions", response_model=m.DatasetUploadSession)
def create_upload_session(pid: str, body: UploadSessionBody, c: ServiceContext = Depends(ctx)) -> dict:
    c.require_project_type(pid, "image")
    with c.import_admission():
        vid = body.version_id
        if body.target_dataset_id:
            row = _get_dataset(c, body.target_dataset_id)
            if row["project_id"] != pid or (vid and vid != row["version_id"]):
                raise NotFound("上传目标不存在。", code="dataset.not_found")
            vid = row["version_id"]
            body = body.model_copy(update={"caption_ext": row["caption_ext"]})
        version = assert_version_writable(c, pid, vid, data=True)
        session = c.upload_sessions.create(pid, version["id"], body)
    return {"id": session.id, "chunk_bytes": CHUNK_BYTES}


@router.put(
    "/projects/{pid}/datasets/upload-sessions/{sid}/files/{index}",
    response_model=m.DatasetUploadChunk,
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
    }}},
)
async def put_upload_chunk(
    pid: str, sid: str, index: int, request: Request, offset: int = Query(ge=0),
    c: ServiceContext = Depends(ctx),
) -> dict:
    from .upload_sessions import assert_receivable

    with c.import_admission(), c.upload_sessions.use(pid, sid) as session:
        # Other imports and index runs may hold the version meanwhile; only "complete" needs it.
        await run_in_threadpool(assert_receivable, c, session)
        if not 0 <= index < len(session.manifest):
            raise ApiError("上传文件编号无效。", code="upload.file_index", status=404)
        if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
            raise ApiError("上传分片需要使用 application/octet-stream。", code="upload.content_type", status=415)
        length = request.headers.get("content-length")
        if length is not None:
            try:
                declared = int(length)
            except ValueError as exc:
                raise ApiError("上传分片长度无效。", code="upload.invalid") from exc
            if declared < 0 or declared > CHUNK_BYTES:
                raise ApiError("上传分片超过大小限制。", code="upload.chunk_size", status=413)
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > CHUNK_BYTES:
                raise ApiError("上传分片超过大小限制。", code="upload.chunk_size", status=413)
            data.extend(chunk)
        received = await run_in_threadpool(session.put, index, offset, bytes(data))
        return {"received": received}


@router.post(
    "/projects/{pid}/datasets/upload-sessions/{sid}/complete",
    response_model=m.DatasetUploadInfo, response_model_exclude_unset=True,
)
def complete_upload_session(
    pid: str, sid: str, background_tasks: BackgroundTasks, c: ServiceContext = Depends(ctx),
) -> dict:
    with c.import_admission(), c.upload_sessions.use(pid, sid) as session:
        def publish(batch: UploadBatch, progress: ImportProgress) -> dict:
            _assert_upload_session_target(c, session)
            if session.body.target_dataset_id:
                result = _append_upload(c, session.body.target_dataset_id, batch, progress)
                return {**result, "datasets": [result]}
            ids = _register_upload(c, pid, batch, session.vid, progress)
            datasets = [_dataset_row(c, _get_dataset(c, did), include_cache=False) for did in ids]
            for did in ids:
                background_tasks.add_task(_index_dataset, c, did)
            return {**datasets[0], "datasets": datasets}

        return session.finish(publish)


@router.delete("/projects/{pid}/datasets/upload-sessions/{sid}", response_model=m.Ok)
def delete_upload_session(pid: str, sid: str, c: ServiceContext = Depends(ctx)) -> dict:
    with c.import_admission():
        # Only this session's staging files/receipt are removed, even if training has since started.
        c.upload_sessions.delete(pid, sid)
    return {"ok": True}


def _append_upload(c: ServiceContext, did: str, batch: UploadBatch, progress: ImportProgress | None) -> dict:
    from .dataset_edit_status import image_paths, register_baseline
    from .source_roles import managed_source_role

    original = _get_dataset(c, did)
    with c.versions.mutation(original["project_id"], original["version_id"]) as version:
        row = _get_dataset(c, did)
        root = Path(row["path"])
        role = managed_source_role(c, row["project_id"], version["id"], str(root))
        if not role or root.absolute() != root.resolve() or not root.is_dir():
            raise ApiError("只能向当前版本内的数据集添加图片。", code="dataset.unmanaged", status=409)
        batch.caption_ext = row["caption_ext"]
        prior_paths = image_paths(root)
        protected = tuple(
            Path(item["path"]).resolve()
            for item in c.db.fetchall(
                "SELECT path FROM datasets WHERE version_id=? AND id<>?", (version["id"], did)
            )
            if Path(item["path"]).resolve().is_relative_to(root.resolve())
        )
        with staged_upload(
            c.version_dir(row["project_id"], version["id"]), batch,
            dataset_root=root, append=True, protected_roots=protected, progress=progress,
        ):
            with c.db.lock:
                c.db.update("datasets", did, {"index_status": "indexing"})
                c.db.update("projects", row["project_id"], {"updated_at": now()})
                register_baseline(c, did, rel_paths=image_paths(root) - prior_paths)
        _index_dataset(c, did)
        return _dataset_row(c, _get_dataset(c, did), include_cache=False)


@router.post(
    "/datasets/{did}/upload", response_model=m.DatasetInfo, response_model_exclude_unset=True,
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["files"], "properties": {
            "files": {"type": "array", "items": {"type": "string", "format": "binary"}},
            "caption_ext": {"type": "string", "default": "auto"},
        },
    }}}}},
)
async def append_dataset_images(
    did: str, request: Request, c: ServiceContext = Depends(ctx), progress_id: str | None = None
) -> dict[str, Any]:
    row = _get_dataset(c, did)
    with c.import_admission(), c.import_progress.track(row["project_id"], progress_id, "receiving") as progress:
        await run_in_threadpool(assert_version_writable, c, row["project_id"], row["version_id"], data=True)
        async with read_upload(request, progress) as batch:
            return await run_in_threadpool(_append_upload, c, did, batch, progress)


@router.get("/datasets/{did}", response_model=m.DatasetInfo, response_model_exclude_unset=True)
def get_dataset(did: str, c: ServiceContext = Depends(ctx), include_cache: bool = True) -> dict[str, Any]:
    return _dataset_row(c, _refresh_dataset(c, _get_dataset(c, did)), include_cache=include_cache)


@router.post("/datasets/{did}/rescan", response_model=m.Ok, response_model_exclude_unset=True)
async def rescan_dataset(did: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    with c.db.lock:
        row = _get_dataset(c, did)
        assert_version_writable(c, row["project_id"], row["version_id"])
        if row["index_status"] == "indexing":
            return {"ok": True}
        assert_version_writable(c, row["project_id"], row["version_id"], data=True)
        c.db.update("datasets", did, {"index_status": "indexing"})
    asyncio.get_running_loop().run_in_executor(None, _index_dataset, c, did)
    return {"ok": True}


@router.delete("/datasets/{did}", response_model=m.Ok, response_model_exclude_unset=True)
def delete_dataset(did: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    with c.db.lock:
        row = _get_dataset(c, did)
        pid = row["project_id"]
        assert_version_writable(c, pid, row["version_id"], data=True)
        config, sources = _dataset_config(c, pid, row["version_id"]) if pid else (None, [])
        previous = json.loads(json.dumps(config)) if config is not None else None
        if config is not None:
            config["dataset"]["sources"] = [
                item for item in sources if not _same_source(item.get("path"), row["path"])
            ]
            if isinstance(config.get("validation"), dict):
                config["validation"]["sources"] = [
                    item
                    for item in config["validation"].get("sources", [])
                    if not _same_source(item.get("path"), row["path"])
                ]
        written = False
        c.db.execute("BEGIN IMMEDIATE")
        try:
            c.db.delete("datasets", did)
            if config is not None:
                _write_project_config(c, pid, config, row["version_id"])
                written = True
                c.db.update("projects", pid, {"updated_at": now()})
            c.db.execute("COMMIT")
        except BaseException:
            c.db.execute("ROLLBACK")
            if written:
                _write_project_config(c, pid, previous, row["version_id"])
            raise
    _records_path(c, did).unlink(missing_ok=True)
    c.bus.publish(
        "dataset.changed",
        {"dataset_id": did, "project_id": pid, "version_id": row["version_id"], "reason": "deleted"},
    )
    return {"ok": True}


def _records(c: ServiceContext, did: str) -> list[dict[str, Any]]:
    p = _records_path(c, did)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def _image_in_source(row: dict, record: dict) -> bool:
    root, image = Path(row["path"]), Path(record["path"])
    try:
        return (
            not root.is_symlink()
            and image.is_relative_to(root)
            and image.resolve().is_relative_to(root.resolve())
            and image.is_file()
        )
    except (OSError, RuntimeError):
        return False


def _current_caption_path(
    row: dict, record: dict, directory_cache: dict, *, create: bool = False,
    caption_file: Literal["default", "txt", "json", "gbc"] | None = None,
) -> Path | None:
    from ypuddin.data.index import caption_for, caption_target

    if not _image_in_source(row, record):
        raise ApiError("image is outside its dataset or no longer exists", code="dataset.image_path")
    image, root = Path(record["path"]), Path(row["path"]).resolve()
    if caption_file is not None and (image.is_symlink() or any(
        parent.is_symlink() for parent in image.parents if parent.is_relative_to(Path(row["path"]))
    )):
        raise ApiError("image must remain inside its dataset", code="dataset.image_path")
    extension = (".gbc.json" if caption_file == "gbc" else "." + caption_file
                 if caption_file in {"txt", "json"} else row["caption_ext"])
    if caption_file in {"txt", "json", "gbc"} and image.with_suffix(extension).is_symlink():
        raise ApiError("caption must remain inside its dataset", code="dataset.caption_path")
    selected = (
        caption_target(image, extension, directory_cache=directory_cache)
        if create
        else caption_for(image, extension, directory_cache=directory_cache)
    )
    if selected is None:
        return None
    path = Path(selected)
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ApiError("caption must remain inside its dataset", code="dataset.caption_path")
    return path


def _editor_caption_fields(row: dict, record: dict, directory_cache: dict, caption_file: str,
                           *, strict: bool = False, detail: bool = False) -> dict:
    from ypuddin.data.caption_json import (
        StructuredCaption,
        load_caption_structure,
        parse_caption,
        render,
        unique,
    )
    from ypuddin.data.index import caption_for
    from ypuddin.data.spatial_captions import SpatialCaption
    from ypuddin.data.tag_edits import _tokens

    image, root = Path(record["path"]), Path(row["path"]).resolve()
    files = []
    path, structure, file_format = None, None, None
    try:
        path = _current_caption_path(row, record, directory_cache, caption_file=caption_file)
        physical = path or _current_caption_path(row, record, directory_cache, caption_file=caption_file, create=True)
        file_format = physical.name[len(image.stem):].lstrip(".")
        for kind, suffix in (("txt", ".txt"), ("json", ".json"), ("gbc", ".gbc.json")):
            found = caption_for(image, suffix, directory_cache=directory_cache)
            if found and not Path(found).is_symlink() and Path(found).resolve().is_relative_to(root):
                files.append(kind)
        if path is None:
            raw, tokens = "", ()
        elif path.suffix.lower() == ".json":
            structure = load_caption_structure(path)
            if structure is None:
                raise FileNotFoundError("Caption no longer exists; reload and retry")
            if caption_file == "gbc" and structure["format"] != "gbc":
                raise ValueError("the .gbc.json sidecar must contain a GBC graph")
            if structure["format"] == "unknown" and not detail:
                raise ValueError(f"Invalid JSON caption {path.name}: unrecognized caption format")
            raw = parse_caption(structure["document"], filename=path.name)
            fields = sorted(structure["fields"], key=lambda field: field["role"] != "trigger")
            tokens = unique(token for field in fields if field["role"] != "nl"
                            for token in _tokens(field["value"], trigger=field["role"] == "trigger"))
        else:
            payload = path.read_bytes()
            raw = payload.decode("utf-8", errors="replace").strip()
            tokens = unique(_tokens(payload.decode("utf-8-sig")))
        cap = raw.text() if isinstance(raw, (StructuredCaption, SpatialCaption)) else raw
        editable = "" if isinstance(raw, SpatialCaption) else render(tokens, "") if isinstance(raw, StructuredCaption) else raw
        description = raw.text() if isinstance(raw, SpatialCaption) else raw.nl if isinstance(raw, StructuredCaption) else ""
        status = "captioned" if cap.strip() else "missing"
        if not cap and caption_file == "default":
            cap = row["class_prompt"] or ""
        if isinstance(raw, SpatialCaption) and not detail:
            structure = None
        error = None
    except (ValueError, OSError, ApiError) as exc:
        if strict:
            raise
        cap, editable, description, tokens, status = "", "", "", (), "invalid"
        error = str(exc) if isinstance(exc, ValueError) else "Could not read this caption safely"
    return {
        "caption": cap, "caption_tags": editable, "caption_description": description,
        "caption_structure": structure, "caption_format": file_format,
        "caption_files": files, "caption_error": error, "caption_status": status, "_tokens": tokens,
    }


def _dataset_image_items(
    c: ServiceContext, row: dict, *, caption_file: str | None = None,
    metadata_only: bool = False, directory_cache: dict | None = None,
) -> list[dict]:
    from ypuddin.data.caption_json import StructuredCaption, load_caption_structure, render
    from ypuddin.data.captions import read_training_caption
    from ypuddin.data.spatial_captions import SpatialCaption
    from ypuddin.data.tag_edits import caption_tags

    from .routes_dataset_management import included, source_states
    states = source_states(c, row)
    config = get_project_config(row["project_id"], c, row.get("version_id")) if row.get("project_id") else {}
    task = config.get("training", {}).get("task", "standard")
    field = ("reference_dir" if task == "edit"
             else "pair_path" if task == "slider" and config.get("slider", {}).get("mode", "text") == "image"
             else None)
    root = Path(row["path"])
    companion_maps = []
    for source_root, _excluded, _prefixes, source in states:
        if not field or not source.get(field):
            continue
        try:
            _, paths = _check_dataset_companions(c, dict(source), field)
            companion_maps.append((source_root, field, paths, None))
        except ApiError as error:
            companion_maps.append((source_root, None, {}, str(error)))
    items = []
    directory_cache = {} if directory_cache is None else directory_cache
    seen = set()
    for r in _records(c, row["id"]):
        # Index files are source-local snapshots. Never follow a stale or redirected
        # record into another source/version, and count each image path once.
        if r["path"] in seen or not _image_in_source(row, r):
            continue
        seen.add(r["path"])
        pairing = {}
        for source_root, field, paths, pairing_error in companion_maps:
            if not Path(r["path"]).resolve().is_relative_to(source_root):
                continue
            path = paths.get(r["path"])
            pairing = {
                "pair_path": path if field == "pair_path" else None,
                "reference_paths": [path] if path and field == "reference_dir" else [],
                "pairing_error": pairing_error,
            }
            break
        item = {
            "hash": r["content_hash"], "rel_path": str(Path(r["path"]).relative_to(root)),
            "width": r["width"], "height": r["height"], "has_mask": r.get("has_mask", bool(r["mask_path"])),
            "training_enabled": included(r["path"], states), **pairing,
        }
        if metadata_only:
            items.append(item | {"_record": r})
            continue
        if caption_file is not None:
            items.append(item | _editor_caption_fields(row, r, directory_cache, caption_file))
            continue
        error = None
        caption_path = None
        structure = None
        try:
            # Rediscover sidecars once per directory so additions/removals and auto
            # JSON preference are visible immediately, without a metadata rescan.
            caption_path = _current_caption_path(row, r, directory_cache)
            structure = load_caption_structure(caption_path)
            # Retain the source document for the read-only editor, but classify
            # unsupported JSON exactly as training does instead of calling it empty.
            raw = read_training_caption(caption_path, require_known_format=True)
            cap = raw.text() if isinstance(raw, (StructuredCaption, SpatialCaption)) else raw
            tokens = caption_tags(caption_path)
            editable = "" if isinstance(raw, SpatialCaption) else render(tokens, "") if isinstance(raw, StructuredCaption) else raw
            description = raw.text() if isinstance(raw, SpatialCaption) else raw.nl if isinstance(raw, StructuredCaption) else ""
            status = "captioned" if cap.strip() else "missing"
            if not cap:
                cap = row["class_prompt"] or ""
        except (ValueError, OSError, ApiError) as exc:
            cap, editable, description, tokens, status = "", "", "", (), "invalid"
            error = str(exc) if isinstance(exc, ValueError) else "Could not read this caption safely"
        items.append(
            {
                **item,
                "caption": cap,
                "caption_tags": editable,
                "caption_description": description,
                "caption_structure": structure,
                "caption_format": caption_path.suffix.lower().lstrip(".") if caption_path else None,
                "caption_error": error,
                "caption_status": status,
                "_tokens": tokens,
            }
        )
    return items


@router.get("/datasets/{did}/caption-stats", response_model=m.DatasetCaptionStats)
def caption_stats(did: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    items = _dataset_image_items(c, _get_dataset(c, did))
    formats: dict[str, int] = {}
    counts: dict[str, dict] = {}
    result = {"images": len(items), "captioned": 0, "missing": 0, "invalid": 0}
    for item in items:
        result[item["caption_status"]] += 1
        if fmt := item["caption_format"]:
            formats[fmt] = formats.get(fmt, 0) + 1
        for token in item["_tokens"]:
            key = token.casefold()
            entry = counts.setdefault(key, {"tag": token, "count": 0})
            entry["count"] += 1
    return {
        **result,
        "formats": formats,
        "unique_tags": len(counts),
        "tags": sorted(
            counts.values(), key=lambda item: (-item["count"], item["tag"].casefold(), item["tag"])
        ),
    }


@router.get("/datasets/{did}/images", response_model=m.ImagePage, response_model_exclude_unset=True)
def list_images(
    did: str,
    page: int = 1,
    page_size: int = 50,
    q: str = "",
    c: ServiceContext = Depends(ctx),
    tag: str | None = None,
    caption_status: Literal["captioned", "missing", "invalid"] | None = None,
    membership: Literal["all", "training", "unused"] = "all",
    sort: Literal["filename", "folder", "modified"] = "filename",
    include_edit_status: bool = False,
    caption_file: Literal["default", "txt", "json", "gbc"] | None = None,
) -> dict[str, Any]:
    from .dataset_sort import sort_images

    row = _get_dataset(c, did)
    items = []
    query, exact_tag = q.casefold(), tag.strip().casefold() if tag else ""
    early_page = caption_file is not None and not (query or exact_tag or caption_status)
    directory_cache = {}
    candidates = (_dataset_image_items(c, row) if caption_file is None else
                  _dataset_image_items(c, row, caption_file=caption_file,
                                       metadata_only=early_page, directory_cache=directory_cache))
    for item in candidates:
        if membership != "all" and item["training_enabled"] != (membership == "training"):
            continue
        if early_page:
            items.append(item)
            continue
        if query and query not in item["caption"].casefold() and query not in item["rel_path"].casefold():
            continue
        if caption_status and item["caption_status"] != caption_status:
            continue
        if exact_tag and exact_tag not in {token.casefold() for token in item["_tokens"]}:
            continue
        item.pop("_tokens")
        items.append(item)
    result = _page(sort_images(items, row["path"], sort), page, page_size)
    if early_page:
        for item in result["items"]:
            item.update(_editor_caption_fields(row, item.pop("_record"), directory_cache, caption_file))
            item.pop("_tokens")
    if include_edit_status:
        from .dataset_edit_status import saved_statuses

        statuses = saved_statuses(c, row, [item["rel_path"] for item in result["items"]])
        for item in result["items"]:
            item["saved_edit_status"] = statuses[item["rel_path"]]
    return result


def _record_by_hash(c: ServiceContext, did: str, h: str, rel_path: str | None = None) -> dict[str, Any]:
    root = Path(_get_dataset(c, did)["path"]) if rel_path is not None else None
    for r in _records(c, did):
        if r["content_hash"] == h and (root is None or Path(r["path"]) == root / rel_path):
            return r
    raise NotFound("image not found", code="image.not_found")


@router.get("/datasets/{did}/images/{h}/thumb")
def thumb(
    did: str, h: str, size: int = Query(256, ge=16, le=2048), c: ServiceContext = Depends(ctx),
    orient: bool = False,
) -> Response:
    r = _record_by_hash(c, did, h)
    return Response(
        c.thumbnails.image(r["path"], h, size, orient=orient),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/datasets/{did}/images/{h}/file")
def image_file(did: str, h: str, c: ServiceContext = Depends(ctx)) -> Response:
    r = _record_by_hash(c, did, h)
    return FileResponse(r["path"])


class CaptionFieldEdit(BaseModel):
    path: list[str] = Field(min_length=1)
    value: str | list[str]


class CaptionBody(BaseModel):
    caption: str | None = None
    description: str | None = None
    caption_fields: list[CaptionFieldEdit] | None = None
    caption_revision: str | None = None


@router.get("/datasets/{did}/images/{h}/caption", response_model=m.Caption, response_model_exclude_unset=True)
def get_caption(
    did: str, h: str, c: ServiceContext = Depends(ctx), rel_path: str | None = None,
    sidecar: Literal["gbc"] | None = None,
    caption_file: Literal["default", "txt", "json", "gbc"] | None = None,
) -> dict[str, Any]:
    from ypuddin.data import read_caption
    from ypuddin.data.caption_json import load_caption_structure

    row = _get_dataset(c, did)
    if sidecar is not None and caption_file not in (None, "gbc"):
        raise ApiError("sidecar and caption_file select different captions", code="dataset.caption_format", status=422)
    selected = "gbc" if sidecar == "gbc" else caption_file
    if selected is not None and rel_path is not None and (
        Path(rel_path).is_absolute() or ".." in Path(rel_path).parts or "\\" in rel_path
    ):
        raise ApiError("invalid image relative path", code="dataset.image_path")
    r = _record_by_hash(c, did, h, rel_path)
    try:
        if selected is not None:
            fields = _editor_caption_fields(row, r, {}, selected, strict=True, detail=True)
            return {"caption": fields["caption"], "caption_structure": fields["caption_structure"]}
        path = _current_caption_path(row, r, {})
        return {
            "caption": read_caption(path, row["class_prompt"]),
            "caption_structure": load_caption_structure(path),
        }
    except (ValueError, OSError) as exc:
        raise ApiError(str(exc), code="dataset.caption_invalid", status=422) from exc


@router.put("/datasets/{did}/images/{h}/caption", response_model=m.Caption, response_model_exclude_unset=True)
def put_caption(
    did: str, h: str, body: CaptionBody, c: ServiceContext = Depends(ctx), rel_path: str | None = None,
    caption_file: Literal["default", "txt", "json"] | None = None,
) -> dict[str, Any]:
    from ypuddin.data.caption_json import CaptionConflictError, load_caption_structure
    from ypuddin.data.captions import read_caption, write_caption

    from .dataset_refresh import image_entry, note_own_edit

    row = _get_dataset(c, did)
    if caption_file is not None and rel_path is not None and (
        Path(rel_path).is_absolute() or ".." in Path(rel_path).parts or "\\" in rel_path
    ):
        raise ApiError("invalid image relative path", code="dataset.image_path")
    if body.caption is None and body.description is None and body.caption_fields is None:
        raise ApiError(
            "caption, description or caption_fields is required", code="dataset.caption_invalid", status=422
        )
    with c.versions.mutation(row["project_id"], row["version_id"]):
        row = _get_dataset(c, did)
        r = _record_by_hash(c, did, h, rel_path)
        cap_path = _current_caption_path(row, r, {}, create=True, caption_file=caption_file)
        if caption_file is not None:
            _current_caption_path(row, r, {})
        if body.description is not None and cap_path.suffix.lower() != ".json":
            raise ApiError(
                "separate descriptions require a JSON caption", code="dataset.caption_format", status=422
            )
        # Only a newly selected caption file changes what the index records about the image.
        selected = r["caption_path"] != str(cap_path)
        before = image_entry(row, Path(r["path"])) if selected or caption_file is not None else None
        try:
            write_caption(
                cap_path,
                body.caption,
                description=body.description,
                fields=[field.model_dump() for field in body.caption_fields]
                if body.caption_fields is not None
                else None,
                revision=body.caption_revision,
            )
        except CaptionConflictError as exc:
            raise ApiError(str(exc), code="dataset.caption_conflict", status=409) from exc
        except (ValueError, OSError) as exc:
            raise ApiError(str(exc), code="dataset.caption_invalid", status=422) from exc
        actual = _current_caption_path(row, r, {}) if caption_file is not None else cap_path
        selected = r["caption_path"] != (str(actual) if actual else None)
        if selected:
            recs = _records(c, did)
            for rec in recs:
                if rec["path"] == r["path"]:
                    rec["caption_path"] = str(actual) if actual else None
            _records_path(c, did).write_text(json.dumps(recs), encoding="utf-8")
        if selected or caption_file is not None:
            note_own_edit(c, did, [before], [image_entry(row, Path(r["path"]))])
        c.bus.publish("dataset.changed", {
            "dataset_id": did, "project_id": row["project_id"], "version_id": row["version_id"], "reason": "caption",
        })
        return {"caption": read_caption(cap_path), "caption_structure": load_caption_structure(cap_path)}


class TagReplacement(BaseModel):
    old: str
    new: str

    @field_validator("old", "new")
    @classmethod
    def nonempty_tag(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("tag must not be empty")
        return value


class TagBatch(BaseModel):
    hashes: list[str] = Field(default_factory=list)
    rel_paths: list[str] | None = None
    scope: Literal["selection", "dataset"] = "selection"
    add: list[str] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)
    position: Literal["start", "end"] = "end"
    replace: list[TagReplacement] = Field(default_factory=list)
    deduplicate: bool = False

    @field_validator("add", "remove")
    @classmethod
    def nonempty_tags(cls, values: list[str]) -> list[str]:
        return [TagReplacement.nonempty_tag(value) for value in values]

    @model_validator(mode="after")
    def distinct_scope_and_replacements(self):
        if self.scope == "dataset" and (self.hashes or self.rel_paths):
            raise ValueError("dataset scope cannot also name selected images")
        keys = [item.old.casefold() for item in self.replace]
        if len(keys) != len(set(keys)):
            raise ValueError("each old tag may have only one replacement")
        return self


@router.post("/datasets/{did}/tags/batch", response_model=m.TagBatchResult, response_model_exclude_unset=True)
def tags_batch(did: str, body: TagBatch, c: ServiceContext = Depends(ctx)) -> dict[str, int]:
    import os

    from ypuddin.data.tag_edits import edit_caption_tags

    from .dataset_refresh import image_entry, note_own_edit

    row = _get_dataset(c, did)
    with c.versions.mutation(row["project_id"], row["version_id"]):
        row = _get_dataset(c, did)
        changed = 0
        created = 0
        # Images whose record gains a caption file; the stored folder signature follows them.
        selected: list[Path] = []
        wanted = set(body.hashes)
        wanted_paths = set(body.rel_paths or [])
        replacements = {item.old.casefold(): item.new for item in body.replace}
        recs = _records(c, did)
        updates: dict[Path, dict[str, Any]] = {}
        unchanged: set[Path] = set()
        seen_images: set[str] = set()
        caption_directories = {}
        staged_files: set[Path] = set()
        applied: list[dict[str, Any]] = []

        def stage(path: Path, content: bytes) -> Path:
            # Same-directory staging keeps both publication and rollback atomic per file,
            # including legacy data that lives on another filesystem.
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.batch-", suffix=".tmp", dir=path.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                staged_files.add(temporary)
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            return temporary

        try:
            # Parse and serialize every selected caption before changing even the first file.
            for r in recs:
                if r["path"] in seen_images or not _image_in_source(row, r):
                    continue
                seen_images.add(r["path"])
                if body.scope == "selection":
                    if not wanted and not wanted_paths:
                        continue
                    if wanted and r["content_hash"] not in wanted:
                        continue
                    if body.rel_paths is not None and Path(r["path"]).relative_to(row["path"]).as_posix() not in wanted_paths:
                        continue
                cap_path = _current_caption_path(row, r, caption_directories, create=True)
                if cap_path in unchanged:
                    continue
                if cap_path not in updates:
                    original = cap_path.read_bytes() if cap_path.exists() else None
                    content = edit_caption_tags(
                        cap_path, original, add=body.add, remove=body.remove,
                        replacements=replacements, position=body.position, deduplicate=body.deduplicate,
                        fallback=row["class_prompt"] or "",
                    )
                    if content is None:
                        unchanged.add(cap_path)
                        continue
                    updates[cap_path] = {
                        "path": cap_path,
                        "before": original,
                        "after": content,
                    }
                if r["caption_path"] != str(cap_path):
                    r["caption_path"] = str(cap_path)
                    created += 1
                    selected.append(Path(r["path"]))
                changed += 1
            before_folders: dict = {}
            before = [image_entry(row, image, before_folders) for image in selected]
            if created:
                index_path = _records_path(c, did)
                updates[index_path] = {
                    "path": index_path,
                    "before": index_path.read_bytes() if index_path.exists() else None,
                    "after": json.dumps(recs).encode("utf-8"),
                }
            # Prepare rollback bytes before publication; an I/O error here leaves data intact.
            for update in updates.values():
                update["staged"] = stage(update["path"], update["after"])
                if update["before"] is not None:
                    update["backup"] = stage(update["path"], update["before"])
            for update in updates.values():
                path = update["path"]
                current = path.read_bytes() if path.exists() else None
                if current != update["before"]:
                    raise ApiError(
                        "A caption changed outside the editor; reload and retry",
                        code="dataset.caption_conflict",
                        status=409,
                    )
                os.replace(update["staged"], path)
                applied.append(update)
        except (OSError, ValueError, ApiError) as exc:
            recovery = {}
            for update in reversed(applied):
                path = update["path"]
                try:
                    if path.read_bytes() != update["after"]:
                        raise OSError("file changed after publication")
                    if update["before"] is None:
                        path.unlink()
                    else:
                        os.replace(update["backup"], path)
                except OSError:
                    # Do not erase recovery copies or overwrite a concurrent external edit.
                    backup = update.get("backup")
                    if backup:
                        staged_files.discard(backup)
                    recovery[str(path)] = (
                        str(backup) if backup else "remove the newly created caption after reviewing it"
                    )
            if recovery:
                raise ApiError(
                    "Caption update failed and some files need recovery from the retained backups",
                    code="dataset.caption_recovery",
                    status=500,
                    details={"recovery": recovery},
                ) from exc
            if isinstance(exc, ApiError):
                raise
            raise ApiError(
                f"Could not update captions: {exc}",
                code="dataset.caption_invalid" if isinstance(exc, ValueError) else "dataset.caption_io",
                status=422,
            ) from exc
        finally:
            for temporary in staged_files:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass  # Cleanup must not hide the original error; these are isolated temp files.
        if selected:
            after_folders: dict = {}
            note_own_edit(c, did, before, [image_entry(row, image, after_folders) for image in selected])
        if changed:
            c.bus.publish("dataset.changed", {
                "dataset_id": did, "project_id": row["project_id"], "version_id": row["version_id"], "reason": "tags",
            })
        return {"changed": changed}


# --------------------------------------------------------------------------- jobs
class JobBody(GpuSelection):
    type: str = "train"
    name: str
    project_id: str | None = None
    version_id: str | None = None
    config: dict[str, Any] | None = None
    priority: int = 0
    scheduled_at: float | None = None
    dora_precision_confirmed: bool = False


class JobPatch(GpuSelection):
    # Validation depends on the saved job type; image coercion remains unchanged.
    priority: Any = Field(None, json_schema_extra={"anyOf": [{"type": "integer"}, {"type": "null"}]})
    name: str | None = None
    # True moves a finished job to the archive and keeps its files; False brings it back.
    archived: bool | None = None


FINISHED = ("completed", "failed", "cancelled")


def _job_training_mode(job: dict[str, Any]) -> Literal["adapter", "full"] | None:
    if job.get("type") != "train":
        return None
    try:
        config = json.loads(job.get("config_json") or "null")
    except (TypeError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    training = config.get("training", {})
    if not isinstance(training, dict):
        return None
    mode = training.get("mode", "adapter")
    return mode if mode in ("adapter", "full") else None


_JOB_TRAINING_MODE_SQL = """CASE
    WHEN j.type='train' AND json_valid(j.config_json) THEN CASE
        WHEN json_type(j.config_json)='object' THEN CASE
            WHEN json_type(j.config_json, '$.training') IS NULL THEN 'adapter'
            WHEN json_type(j.config_json, '$.training')='object' THEN CASE
                WHEN json_type(j.config_json, '$.training.mode') IS NULL THEN 'adapter'
                WHEN json_extract(j.config_json, '$.training.mode') IN ('adapter', 'full')
                    THEN json_extract(j.config_json, '$.training.mode')
            END
        END
    END
END"""


def _job_model_type(job: dict[str, Any]) -> str | None:
    """The model family an image job runs, or the engine of a speech job, as its config snapshot names it."""
    try:
        config = json.loads(job.get("config_json") or "null")
    except (TypeError, ValueError):
        return None
    section, key = ("tts", "engine") if job.get("type") in {"tts_train", "tts_sample"} else ("model", "family")
    value = config.get(section) if isinstance(config, dict) else None
    value = value.get(key) if isinstance(value, dict) else None
    return value if isinstance(value, str) and value else None


_JOB_MODEL_TYPE_SQL = """CASE WHEN json_valid(j.config_json) THEN CASE
    WHEN j.type IN ('tts_train', 'tts_sample') THEN json_extract(j.config_json, '$.tts.engine')
    ELSE json_extract(j.config_json, '$.model.family')
END END"""


def _job_row(r: dict[str, Any], c: ServiceContext | None = None) -> dict[str, Any]:
    out = dict(r)
    out["training_mode"] = _job_training_mode(r)
    out["model_type"] = _job_model_type(r)
    out["progress"] = json.loads(r.get("progress_json") or "{}")
    out["latest"] = json.loads(r.get("latest_json") or "{}")
    out["gpu_devices"] = json.loads(out.pop("gpu_devices_json", None) or "[]")
    out.pop("progress_json", None)
    out.pop("latest_json", None)
    out.pop("config_json", None)
    if c is not None and r.get("type") in {"tts_train", "tts_sample"}:
        from .tts_job_actions import present

        out.update(present(c, r))
    if c is not None and (
        (r.get("status") == "interrupted" and r.get("type") not in {"tts_train", "tts_sample"})
        or (r.get("status") == "failed" and r.get("type") in {"train", "cache"})
    ):
        from .job_recovery import recovery

        out["recovery"] = recovery(r, worker_alive=c.supervisor.is_running(r["id"]))
    return out


@router.get("/jobs", response_model=m.JobPage, response_model_exclude_unset=True)
def list_jobs(
    status: str | None = None,
    project_id: str | None = None,
    version_id: str | None = None,
    page: int = 1,
    page_size: int = 50,
    c: ServiceContext = Depends(ctx),
    group: Literal["active", "waiting", "history", "failed", "archive"] | None = None,
    type: Literal["train", "cache", "xyz", "tts_train", "tts_sample"] | None = None,
    training_mode: Literal["adapter", "full"] | None = None,
    model_type: str | None = None,
    q: str | None = None,
) -> dict[str, Any]:
    sql = " FROM jobs j LEFT JOIN projects p ON p.id=j.project_id LEFT JOIN project_versions v ON v.id=j.version_id"
    params = []
    conds = []
    if status:
        conds.append("j.status IN ({})".format(",".join("?" for _ in status.split(","))))
        params += status.split(",")
    # Archived jobs are listed only in the archive, as if deleted everywhere else.
    conds.append("j.archived_at IS NOT NULL" if group == "archive" else "j.archived_at IS NULL")
    if group and group != "archive":
        groups = {
            "active": ("running", "pausing", "cancelling", "paused", "interrupted"),
            "waiting": ("queued", "scheduled"),
            "history": ("completed", "cancelled"),
            "failed": ("failed",),
        }
        conds.append("j.status IN ({})".format(",".join("?" for _ in groups[group])))
        params += groups[group]
    if group in {"history", "failed", "archive"}:
        conds.append("j.type!='xyz'")
    if type:
        conds.append("j.type=?")
        params.append(type)
    if training_mode:
        conds.append(f"({_JOB_TRAINING_MODE_SQL})=?")
        params.append(training_mode)
    if model_type:
        conds.append(f"({_JOB_MODEL_TYPE_SQL})=?")
        params.append(model_type)
    if project_id:
        conds.append("j.project_id=?")
        params.append(project_id)
    if version_id:
        conds.append("j.version_id=?")
        params.append(version_id)
    if q and q.strip():
        # instr treats user input literally, including SQL LIKE wildcard characters.
        conds.append(
            "instr(lower(j.name || ' ' || j.id || ' ' || coalesce(p.name,'') || ' ' || coalesce(j.project_id,'') || ' ' || coalesce(v.name,'')), lower(?)) > 0"
        )
        params.append(q.strip())
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    page, page_size = max(1, page), max(1, min(200, page_size))
    total = c.db.fetchone("SELECT count(*) AS n" + sql, tuple(params))["n"]
    order = (
        "j.archived_at DESC, j.id DESC"
        if group == "archive"
        else "j.created_at DESC, j.id DESC"
        if group in {"history", "failed"}
        else "CASE j.status WHEN 'running' THEN 0 WHEN 'pausing' THEN 0 WHEN 'cancelling' THEN 0 WHEN 'queued' THEN 1 WHEN 'scheduled' THEN 2 ELSE 3 END, j.priority DESC, CASE WHEN j.status IN ('queued','scheduled') THEN j.created_at END ASC, j.created_at DESC, j.id ASC"
    )
    rows = c.db.fetchall(
        "SELECT j.*, p.name AS project_name, v.name AS version_name, v.number AS version_number"
        + sql
        + " ORDER BY "
        + order
        + " LIMIT ? OFFSET ?",
        (*params, page_size, (page - 1) * page_size),
    )
    return {"items": [_job_row(r, c) for r in rows], "total": total, "page": page, "page_size": page_size}


@router.post("/jobs", status_code=201, response_model=m.Job, response_model_exclude_unset=True)
def create_job(body: JobBody, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    if body.type not in ("train", "cache"):
        raise ApiError(f"unsupported job type {body.type}", code="job.bad_type")
    if body.project_id:
        c.require_project_type(body.project_id, "image")
    version = assert_version_writable(c, body.project_id, body.version_id) if body.project_id else None
    if body.version_id and not body.project_id:
        raise ApiError("version_id requires project_id", code="version.project_required")
    vid = version["id"] if version else None
    config = body.config
    if config is None and body.project_id:
        config = get_project_config(body.project_id, c, vid)
    if config is None:
        raise ApiError("config is required", code="job.no_config")
    from ypuddin.config.export import project_config_for_storage

    config = project_config_for_storage(config)
    with reference_lease(c, config):
        return _create_image_job(body, c, version, config)


def _create_image_job(body: JobBody, c: ServiceContext, version: dict | None, config: dict) -> dict:
    vid = version["id"] if version else None
    from ypuddin.train.native_resolution import clear_native_vram_resolution, resolve_native_vram_config
    from ypuddin.train.resolution_reference import (
        clear_resolution_reference,
        resolve_resolution_reference_config,
    )

    checkpoint = config.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("resume"):
        config = clear_native_vram_resolution(config)
        config = clear_resolution_reference(config)
        if isinstance(config.get("dataset"), dict) and config["dataset"].get("resolution_mode") == "native":
            config = {**config, "dataset": {
                **config["dataset"],
                "native_batching_version": 3 if config["dataset"].get("native_batch_mode") == "area" else 2,
            }}
    if body.project_id:
        from .output_binding import bind_output_name
        from .source_roles import normalize_source_roles

        config = normalize_source_roles(c, body.project_id, config, vid)
        config = bind_output_name(c, body.project_id, config, vid)
    for section, key in (
        ("checkpoint", "state_dir"),
        ("checkpoint", "output_dir"),
        ("sampling", "output_dir"),
        ("logging", "output_dir"),
        ("logging", "events_path"),
        ("dataset", "cache_dir"),
    ):
        group = config.get(section, {})
        if not isinstance(group, dict) or group.get(key) is not None and not isinstance(group[key], str):
            raise ApiError(
                "保存路径必须是字符串。",
                code="config.invalid",
                status=422,
                details={"errors": [{"loc": f"{section}.{key}", "msg": "path must be a string"}]},
            )
    jid = new_id("j")
    from .job_layout import makes_products

    # Products go to output/<job>; the job's own records, logs and resume points to jobs/<job>.
    # A job outside any project keeps everything in one folder.
    products = c.job_output_dir(body.project_id, vid, jid, config.get("checkpoint", {}).get("output_dir"))
    run_dir = c.job_records_dir(body.project_id, vid, jid) if body.project_id else products
    output_dir = products if makes_products(body.type) else run_dir
    samples_dir = c.job_storage_dir(
        body.project_id, vid, jid, "samples_dir", run_dir, config.get("sampling", {}).get("output_dir")
    )
    state_dir = c.job_storage_dir(
        body.project_id, vid, jid, "state_dir", run_dir, config.get("checkpoint", {}).get("state_dir")
    )
    requested_events = config.get("logging", {}).get("events_path")
    logs_dir = c.job_storage_dir(
        body.project_id,
        vid,
        jid,
        "logs_dir",
        run_dir,
        config.get("logging", {}).get("output_dir")
        or (str(Path(requested_events).parent) if requested_events else None),
    )
    events_name = Path(requested_events).name if requested_events else "events.jsonl"
    if events_name.casefold() == "run.log":
        raise ApiError(
            "事件日志文件不能命名为 run.log，该文件用于控制台日志。", code="config.invalid", status=422
        )

    config = deep_merge(
        config,
        {
            "checkpoint": {"output_dir": str(output_dir), "state_dir": str(state_dir)},
            "logging": {"events_path": str(logs_dir / events_name), "output_dir": str(logs_dir), "level": "debug"},
        },
    )
    training_loop = config.get("loop", {})
    if body.type == "cache":
        # Cache preparation has its own single-device worker, even when the
        # project's following training run is configured for several GPUs.
        config = deep_merge(config, {"loop": {"gpu_count": 1, "distributed_strategy": "ddp"}})
    config = deep_merge(
        config,
        {
            "dataset": {
                "cache_dir": str(
                    c.training_cache_dir(body.project_id, vid, (config.get("dataset") or {}).get("cache_dir"))
                )
            }
        },
    )
    from pydantic import ValidationError

    from ypuddin.config.issues import validation_issues

    try:
        cfg = absolute_paths(TrainConfig.model_validate(config))
    except ValidationError as e:
        raise ApiError(
            "invalid config",
            code="config.invalid",
            details={"errors": validation_issues(e)},
        ) from e
    if cfg.sampling.enabled or cfg.checkpoint.resume and cfg.sampling.output_dir is not None:
        cfg.sampling.output_dir = str(samples_dir)
    elif not cfg.checkpoint.resume:
        cfg.sampling.output_dir = None
    from ypuddin.train.native_batch_contract import resolve_native_batching_config
    from ypuddin.training_seeds import PREVIEW_SEED_VERSION, resolve_training_seeds

    try:
        cfg = resolve_training_seeds(cfg)
        cfg = resolve_native_batching_config(cfg)
    except (OSError, ValueError) as e:
        raise ApiError(
            str(e), code="config.invalid", status=422,
            details={"errors": [{"loc": "checkpoint.resume", "msg": str(e)}]},
        ) from e
    from ypuddin.train.plan import plan

    planning_cfg = cfg
    if body.type == "cache" and cfg.dataset.resolution_mode == "native" and cfg.dataset.native_max_pixels_mode == "auto_vram":
        # Cache the exact canvases the later training run uses, including its multi-GPU budget.
        try:
            planning_cfg = TrainConfig.model_validate({**cfg.to_dict(), "loop": {**training_loop, "seed": cfg.loop.seed}})
        except ValidationError as e:
            raise ApiError("invalid config", code="config.invalid", details={"errors": validation_issues(e)}) from e
    devices = gpu_info()
    from .supervisor import training_device_error

    if error := training_device_error(planning_cfg.loop.gpu_count, devices, strategy=planning_cfg.loop.distributed_strategy):
        raise ApiError(
            error,
            code="config.invalid",
            details={"errors": [{"loc": "loop.gpu_count", "msg": error}]},
        )
    if error := selection_error(body.gpu_devices, planning_cfg.loop.gpu_count, devices):
        raise ApiError(error, code="job.gpu_selection", status=422)
    selected = planning_devices(
        devices, planning_cfg.loop.gpu_count, body.gpu_devices,
        prefer_available=(
            planning_cfg.dataset.resolution_mode == "native"
            and planning_cfg.dataset.native_max_pixels_mode == "auto_vram"
            and planning_cfg.dataset.native_max_pixels_resolved is None
            and not planning_cfg.checkpoint.resume
        ),
    )
    memory_target = planning_memory(selected)
    # The shared image index lets an unchanged dataset skip re-reading and hashing every image,
    # as the parameter check's plan already does.
    preflight = plan(
        planning_cfg,
        check_compile=body.type == "train",
        index_db_path=c.service_cache_dir("index") / "index.sqlite",
        **memory_target,
    )
    memory = preflight.get("memory") or {}
    from .memory_fit import admission_estimate, capacity_shortfall, host_memory_error, shortfall_error

    estimated_peak_mb = admission_estimate(memory, cache_only=body.type == "cache")
    estimated_host_mb = memory.get("host_memory_mb_estimate") if body.type == "train" else None

    check_memory = c.db.get_kv("queue.settings", {}).get("memory_admission", True)
    if body.type != "train" and check_memory and (
        shortfall := capacity_shortfall(estimated_peak_mb, selected or devices, cfg.loop.gpu_count)
    ):
        preflight["errors"].append(shortfall_error(shortfall))
        preflight["ok"] = False
    if check_memory and (
        issue := host_memory_error(estimated_host_mb, psutil.virtual_memory().available / 2**20)
    ):
        preflight["errors"].append(issue)
        preflight["ok"] = False
    if not preflight["ok"]:
        raise ApiError(
            "training preflight failed", code="config.invalid", details={"errors": preflight["errors"]}
        )
    from ypuddin.data.dataset import DataConfigError

    try:
        cfg = resolve_native_vram_config(
            cfg, device=memory_target["device"], plan_result=preflight,
        )
        cfg = resolve_resolution_reference_config(cfg, plan_result=preflight)
    except DataConfigError as error:
        raise ApiError(
            str(error), code="config.invalid",
            details={"errors": [{"loc": error.loc, "msg": str(error)}]},
        ) from error
    dora = preflight.get("dora")
    if body.type == "train" and dora and dora["confirmation_required"] and not body.dora_precision_confirmed:
        raise ApiError(
            dora["confirmation_message"],
            code="dora.confirmation_required",
            status=409,
            details={"dora": dora},
        )
    if cfg.checkpoint.resume:
        state = Path(cfg.checkpoint.resume).expanduser()
        if not (state / "state.json").is_file():
            raise ApiError(
                "resume must point to a complete state directory",
                code="config.invalid",
                details={"errors": [{"loc": "checkpoint.resume", "msg": "complete checkpoint not found"}]},
            )
    with c.db.lock:
        if version:
            assert_version_writable(c, body.project_id, vid)
        reject_deleting_references(c, cfg.to_dict())
        status = "scheduled" if body.scheduled_at and body.scheduled_at > now() else "queued"
        c.db.insert(
            "jobs",
            {
                "id": jid,
                "type": body.type,
                "name": body.name,
                "project_id": body.project_id,
                "version_id": vid,
                "status": status,
                "priority": body.priority,
                "gpu_devices_json": json.dumps(body.gpu_devices[:1] if body.type == "cache" else body.gpu_devices),
                "scheduled_at": body.scheduled_at,
                "created_at": now(),
                "run_dir": str(run_dir),
                "samples_dir": str(samples_dir),
                "config_json": json.dumps(project_config_for_execution(cfg)),
                "progress_json": json.dumps({"estimated_peak_mb": estimated_peak_mb, "estimated_host_mb": estimated_host_mb,
                                             "execution_config_version": EXECUTION_CONFIG_VERSION,
                                             "preview_seeds": {"preview_seed_version": PREVIEW_SEED_VERSION}}),
                "latest_json": "{}",
            },
        )
    c.bus.publish("queue.changed", {})
    row = c.db.fetchone("SELECT * FROM jobs WHERE id=?", (jid,))
    c.bus.publish("job.state", {"job_id": jid, "status": status})
    return _job_row(row, c)


def _get_job(c: ServiceContext, jid: str) -> dict[str, Any]:
    r = c.db.fetchone("SELECT * FROM jobs WHERE id=?", (jid,))
    if not r:
        raise NotFound(f"job {jid} not found", code="job.not_found")
    return r


@router.get("/jobs/{jid}", response_model=m.Job, response_model_exclude_unset=True)
def get_job(jid: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    row = c.db.fetchone(
        "SELECT j.*, p.name AS project_name, v.name AS version_name, v.number AS version_number"
        " FROM jobs j LEFT JOIN projects p ON p.id=j.project_id"
        " LEFT JOIN project_versions v ON v.id=j.version_id"
        " WHERE j.id=?",
        (jid,),
    )
    if not row:
        raise NotFound(f"job {jid} not found", code="job.not_found")
    return _job_row(row, c)


@router.patch("/jobs/{jid}", response_model=m.Job, response_model_exclude_unset=True,
              responses={code: {"model": m.ApiErrorResponse} for code in (403, 404, 409, 422)})
def patch_job(jid: str, body: JobPatch, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    from .job_paths import deleting_jobs

    inspected = None
    if body.gpu_devices is not None and "gpu_devices" in body.model_fields_set:
        with c.db.lock:
            selected_job = _get_job(c, jid)
            if selected_job["type"] in {"tts_train", "tts_sample"}:
                from .tts_job_actions import assert_action

                if jid in deleting_jobs:
                    raise ApiError("这个任务正在删除。", code="job.deleting", status=409)
                assert_action(c, selected_job, "change_gpu")
                inspected = selected_job
        if inspected is not None:
            from .routes_tts import _devices
            from .tts_sample_jobs import _check_environment

            devices = _devices(body.gpu_devices)
            payload = json.loads(inspected["config_json"])
            _check_environment(c, payload["tts"], sample=inspected["type"] == "tts_sample",
                               gpu_devices=devices, environment=payload.get("tts_environment"))
    with c.db.lock:
        job = _get_job(c, jid)
        if job.get("project_id"):
            assert_not_deleting(c, job["project_id"], job.get("version_id"))
        if inspected is not None and any(job.get(key) != inspected.get(key) for key in ("config_json", "gpu_devices_json", "status", "archived_at")):
            raise ApiError("任务在显卡检查期间发生变化，请重新操作。", code="job.changed", status=409)
        if jid in deleting_jobs:
            raise ApiError("这个任务正在删除。", code="job.deleting", status=409)
        patch = {k: v for k, v in body.model_dump(exclude_unset=True).items() if v is not None}
        speech = job["type"] in {"tts_train", "tts_sample"}
        if "priority" in patch:
            if speech:
                value = patch["priority"]
                if type(value) is not int or not -(2**53 - 1) <= value <= 2**53 - 1:
                    from ypuddin.tts.issues import TtsIssue

                    issue = TtsIssue(code="tts.priority_invalid", loc=["priority"], message="优先级须为安全范围内的整数。")
                    raise ApiError(issue.message, code=issue.code, status=422, details={"issues": [issue.model_dump()]})
            else:
                try:
                    patch["priority"] = TypeAdapter(int).validate_python(patch["priority"])
                except ValidationError as exc:
                    errors = [{**item, "loc": ("body", "priority")} for item in exc.errors()]
                    raise RequestValidationError(errors) from exc
        if speech:
            from .tts_job_actions import assert_action

            for field, action in (("priority", "change_priority"), ("gpu_devices", "change_gpu")):
                if field in patch:
                    assert_action(c, job, action)
            if "archived" in patch:
                assert_action(c, job, "archive" if patch["archived"] else "unarchive")
        if "gpu_devices" in patch:
            if job["status"] not in {
                "queued",
                "scheduled",
                "paused",
                "interrupted",
                "failed",
                "cancelled",
            } or c.supervisor.is_running(jid):
                raise ApiError("请先暂停或取消任务，再更换显卡。", code="job.running", status=409)
            if error := selection_error(body.gpu_devices, c.supervisor._gpu_count(job), gpu_info()):
                raise ApiError(error, code="job.gpu_selection", status=422)
            if job["type"] in {"tts_train", "tts_sample"}:
                from .routes_tts import _devices

                _devices(body.gpu_devices)
            patch["gpu_devices_json"] = json.dumps(patch.pop("gpu_devices"))
        if "archived" in patch:
            archived = patch.pop("archived")
            if archived and (job["status"] not in FINISHED or c.supervisor.is_running(jid)):
                raise ApiError(
                    "只能归档已结束的任务，请先取消或等待任务结束。", code="job.not_finished", status=409
                )
            patch["archived_at"] = (job.get("archived_at") or now()) if archived else None
        c.db.update("jobs", jid, patch)
    c.bus.publish("queue.changed", {})
    return _job_row(_get_job(c, jid), c)


def _jobs_using(
    c: ServiceContext,
    owner_id: str,
    folders: list[Path],
    *,
    owner_type: Literal["job", "project", "version"] = "job",
) -> list[dict[str, Any]]:
    """Unfinished jobs whose saved paths point into these folders, such as a resume from them."""
    roots = [folder.resolve() for folder in folders]

    def uses(value: Any) -> bool:
        if isinstance(value, str):
            try:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    return False
                path = path.resolve()
            except (OSError, ValueError, RuntimeError):
                return False
            return any(path == root or path.is_relative_to(root) for root in roots)
        if isinstance(value, dict):
            return any(uses(item) for item in value.values())
        return isinstance(value, list) and any(uses(item) for item in value)

    column = {"project": "project_id", "version": "version_id", "job": "id"}[owner_type]
    rows = c.db.fetchall(
        "SELECT id, name, config_json, resume_from FROM jobs"
        f" WHERE ({column} IS NULL OR {column}!=?) AND status IN {ACTIVE_JOBS[:-1]},'paused','interrupted')",
        (owner_id,),
    )
    known = {row["id"] for row in rows}
    rows += [
        row for row in c.db.fetchall(
            "SELECT id, name, config_json, resume_from FROM jobs"
            f" WHERE ({column} IS NULL OR {column}!=?)", (owner_id,)
        )
        if row["id"] not in known and c.supervisor.is_running(row["id"])
    ]
    from .xyz import file_reference_config

    return [row for row in rows if uses(row["resume_from"]) or uses(file_reference_config(json.loads(row["config_json"] or "{}")))]


def _folder_size(folder: Path) -> tuple[int, int]:
    total = files = 0
    pending = [folder]
    while pending:
        try:
            entries = list(os.scandir(pending.pop()))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    total += entry.stat(follow_symlinks=False).st_size
                    files += 1
            except OSError:
                continue
    return total, files


@router.get("/jobs/{jid}/storage", response_model=m.JobStorage, response_model_exclude_unset=True)
def job_storage(jid: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    """The folders deleting this job removes, with their sizes, so the archive can say so first."""
    from .artifact_inventory import artifact_count
    from .job_paths import output_directory, state_directory

    r = _get_job(c, jid)
    roles = [
        ("products", output_directory(r)),
        ("records", Path(r["run_dir"])),
        ("resume", state_directory(r)),
        ("logs", log_file(r).parent),
        ("samples", Path(r["samples_dir"]) if r.get("samples_dir") else None),
    ]
    folders = []
    for folder in owned_job_directories(r):
        kinds = [role for role, path in roles if path is not None and path == folder]
        # Resume points and logs saved inside the records folder go with it.
        kinds += [
            role for role, path in roles if path is not None and role not in kinds and folder in path.parents
        ]
        size, count = _folder_size(folder) if folder.is_dir() else (0, 0)
        folders.append(
            {"path": str(folder), "kinds": kinds, "exists": folder.is_dir(), "bytes": size, "files": count}
        )
    artifacts = artifact_count(c.db, job_id=jid)
    return {"folders": folders, "total_bytes": sum(f["bytes"] for f in folders), "artifacts": artifacts}


def _preserve_tts_source(c: ServiceContext, source: dict) -> None:
    if source["type"] != "tts_train":
        return
    key = "tts.source_summary:" + source["id"]
    if c.db.get_kv(key, None) is None:
        c.db.set_kv(key, {"job_id": source["id"], "name": source["name"]})


@router.delete("/jobs/{jid}", response_model=m.Ok, response_model_exclude_unset=True,
               responses={code: {"model": m.ApiErrorResponse} for code in (403, 404, 409, 500)})
def delete_job(jid: str, delete_files: bool = False, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    from .job_paths import deleting_jobs, removal_problem
    from .project_deletion import deleting
    from .tts_references import reject_job_file_references
    from .xyz import dependent_tests, preserve_source

    folders: list[Path] = []
    if delete_files:
        # The disk is checked before taking the lock; the folders a job records never change.
        folders = owned_job_directories(_get_job(c, jid))
        problem = removal_problem(c, jid, folders)
        if problem == "outside":
            raise ApiError("任务目录不在允许访问的范围内。", code="job.path", status=403)
        if problem == "shared":
            raise ApiError("目录中包含其他任务的文件，无法删除。", code="job.files_in_use", status=409)
        reject_job_file_references(c, folders)
    with c.db.lock:
        r = _get_job(c, jid)
        if r.get("project_id"):
            assert_not_deleting(c, r["project_id"], r.get("version_id"))
        if r["type"] in {"tts_train", "tts_sample"}:
            from .tts_job_actions import assert_action

            assert_action(c, r, "delete")
        if jid in deleting_jobs:
            raise ApiError("这个任务正在删除。", code="job.deleting", status=409)
        if r["status"] in ("running", "pausing", "cancelling") or c.supervisor.is_running(jid):
            raise ApiError("请先取消任务，再删除。", code="job.running", status=409)
        if not r.get("archived_at"):
            raise ApiError("请先归档任务，再永久删除。", code="job.archive_required", status=409)
        if r.get("project_id") and deleting(c, r["project_id"]):
            raise ApiError("这个任务所在的项目正在删除。", code="project.deleting", status=409)
        tests = dependent_tests(c, r)
        if not delete_files:
            # Written only once nothing can refuse the deletion.
            preserve_source(c, r, tests)
            _preserve_tts_source(c, r)
            c.db.delete("jobs", jid)
        else:
            if users := _jobs_using(c, jid, folders):
                raise ApiError(
                    f"任务“{users[0]['name']}”还要用到这个任务的文件，请等它结束或取消后再删除。",
                    code="job.files_in_use",
                    status=409,
                    details={"jobs": [row["id"] for row in users]},
                )
            reject_job_file_references(c, folders)
            # Its products go with its folders; a comparison started from now on no longer finds them.
            c.db.execute("DELETE FROM artifacts WHERE job_id=?", (jid,))
            deleting_jobs.add(jid)
    if delete_files:
        # Removed outside the lock, so other pages and live updates keep working meanwhile.
        try:
            for directory in folders:
                if directory.is_dir():
                    shutil.rmtree(directory)
        except OSError as exc:
            with c.db.lock:
                deleting_jobs.discard(jid)
            raise ApiError(
                "无法删除这个任务的全部文件，已保留归档的任务，可以重试。",
                code="job.delete_files_failed",
                status=500,
            ) from exc
        with c.db.lock:
            deleting_jobs.discard(jid)
            current = c.db.fetchone("SELECT * FROM jobs WHERE id=?", (jid,))
            if current is not None:
                if current["status"] not in FINISHED or c.supervisor.is_running(jid):
                    raise ApiError(
                        "删除文件时任务又开始运行了，请取消任务后再删除它的记录。", code="job.running", status=409
                    )
                # Written only once nothing can refuse the deletion.
                preserve_source(c, current, tests)
                _preserve_tts_source(c, current)
                c.db.delete("jobs", jid)
    c.bus.publish("queue.changed", {})
    return {"ok": True}


@router.post("/jobs/{jid}/{command}", response_model=m.Job, response_model_exclude_unset=True,
             responses={201: {"model": m.Job}, **{code: {"model": m.ApiErrorResponse} for code in (403, 404, 409, 410, 422)}})
def job_command(
    jid: str, command: str, response: Response,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key", description="Required UUID for TTS retry; replays return the original job."),
    c: ServiceContext = Depends(ctx),
) -> dict[str, Any]:
    if command not in ("pause", "resume", "cancel", "save", "retry", "force"):
        raise NotFound("unknown command", code="job.bad_command")
    job = c.db.fetchone("SELECT * FROM jobs WHERE id=?", (jid,))
    speech = job is not None and job["type"] in {"tts_train", "tts_sample"}
    if command == "retry" and (speech or (job is None and c.db.fetchone(
        "SELECT id FROM tts_requests WHERE action='retry' AND target_job_id=?", (jid,)
    ))):
        from .tts_sample_jobs import retry_job

        result, response.status_code = retry_job(c, jid, idempotency_key)
        return result
    try:
        return _job_row(c.supervisor.request(jid, command), c)
    except KeyError as e:
        raise NotFound(f"job {jid} not found", code="job.not_found") from e
    except ValueError as e:
        raise ApiError(str(e), code="job.bad_state", status=409) from e


@router.get("/jobs/{jid}/config")
def job_config(
    jid: str, c: ServiceContext = Depends(ctx), view: Literal["raw", "effective"] = "raw",
) -> dict[str, Any]:
    job = _get_job(c, jid)
    config = json.loads(job["config_json"] or "{}")
    if view == "effective" and job["type"] in {"train", "cache"}:
        from ypuddin.config.export import project_config_for_export
        from ypuddin.training_seeds import apply_preview_seed_snapshot

        display = project_config_for_export(config, preserve_resume_identity=False, omit_default_nulls=True)
        state = json.loads(job.get("progress_json") or "{}").get("preview_seeds")
        checkpoint = config.get("checkpoint") or {}
        has_state_path = job.get("run_dir") or job.get("resume_from") or checkpoint.get("resume") or checkpoint.get("state_dir")
        if (display.get("sampling", {}).get("enabled", True) and has_state_path
                and (not isinstance(state, dict) or not {"preview_seed", "preview_prompt_seeds"}.intersection(state))):
            state = c.supervisor._job_preview_seeds(job)
        apply_preview_seed_snapshot(display, state)
        return display
    return config


def _events_file(c: ServiceContext, jid: str) -> list[dict[str, Any]]:
    r = _get_job(c, jid)
    return read_events(event_file(r))


@router.get("/jobs/{jid}/metrics", response_model=m.JobMetrics, response_model_exclude_unset=True)
def job_metrics(jid: str, since_step: int = 0, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    steps, loss, loss_ema, grad, vram, its = [], [], [], [], [], []
    power, temperature, load = [], [], []
    lr: dict[str, list[float | None]] = {}
    validation = []
    vram_metric = None
    events = _events_file(c, jid)
    for ev in events:
        if ev.get("type") == "step" and ev["step"] > since_step:
            vram_metric = ev.get("vram_metric") or vram_metric
            steps.append(ev["step"])
            loss.append(ev.get("loss"))
            loss_ema.append(ev.get("loss_ema"))
            grad.append(ev.get("grad_norm"))
            vram.append(ev.get("vram_mb"))
            its.append(ev.get("it_s"))
            power.append(ev.get("gpu_power_w"))
            temperature.append(ev.get("gpu_temp_c"))
            load.append(ev.get("gpu_util_pct"))
            rates = ev.get("lr") or {}
            for group in rates:
                if group not in lr:
                    lr[group] = [None] * (len(steps) - 1)
            for group, values in lr.items():
                values.append(rates.get(group))
        elif ev.get("type") == "validation":
            validation.append({"step": ev["step"], "per_t": ev["per_t"], "mean": ev["mean"]})
    return {
        "steps": steps,
        "loss": loss,
        "loss_ema": loss_ema,
        "lr": lr,
        "grad_norm": grad,
        "vram_mb": vram,
        "vram_metric": vram_metric,
        "it_s": its,
        "validation": validation,
        # Older runs recorded no driver readings.
        "gpu_power_w": power if any(value is not None for value in power) else [],
        "gpu_temp_c": temperature if any(value is not None for value in temperature) else [],
        "gpu_util_pct": load if any(value is not None for value in load) else [],
        "gpu_devices": device_metric_series(events, since_step),
    }


# Recorded with each preview since sampling details are shown beside it.
SAMPLE_DETAILS = ("epoch", "negative", "sampler", "scheduler", "steps", "cfg", "shift", "guidance")


@router.get("/jobs/{jid}/samples", response_model=list[m.JobSample], response_model_exclude_unset=True)
def job_samples(jid: str, c: ServiceContext = Depends(ctx)) -> list[dict[str, Any]]:
    out = []
    for ev, loss in samples_with_loss(_events_file(c, jid)):
        name = Path(ev["path"]).name
        out.append(
            {
                "step": ev["step"],
                "prompt_index": ev["prompt_index"],
                "prompt": ev["prompt"],
                "seed": ev["seed"],
                "url": f"/api/jobs/{jid}/files?path={name}&kind=sample",
                "width": ev["width"],
                "height": ev["height"],
                "created_at": ev["ts"],
                "loss": loss,
                **{key: ev[key] for key in SAMPLE_DETAILS if ev.get(key) is not None},
            }
        )
    return out


@router.get(
    "/jobs/{jid}/checkpoints", response_model=list[m.JobCheckpoint], response_model_exclude_unset=True
)
def job_checkpoints(jid: str, c: ServiceContext = Depends(ctx)) -> list[dict[str, Any]]:
    from .artifact_types import export_type

    out = []
    job = _get_job(c, jid)
    arts = {
        a["path"]: a["id"] for a in c.db.fetchall("SELECT id, path FROM artifacts WHERE job_id=?", (jid,))
    }
    events = list(_events_file(c, jid))
    # Each artifact shows the first preview of its step and, for older runs, that step's logged loss.
    previews: dict[int, str] = {}
    for ev, _loss in samples_with_loss(events):
        previews.setdefault(ev["step"], f"/api/jobs/{jid}/files?path={Path(ev['path']).name}&kind=sample")
    step_losses = {
        ev["step"]: ev.get("loss")
        for ev in events
        if ev.get("type") == "step" and isinstance(ev.get("step"), int)
    }
    for ev in events:
        if ev.get("type") == "checkpoint.saved":
            p = Path(ev["path"])
            if not p.exists():
                continue  # Retention has removed this checkpoint; do not offer a dead download/resume.
            size = (
                p.stat().st_size
                if p.is_file()
                else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                if p.is_dir()
                else 0
            )
            out.append(
                {
                    "step": ev["step"],
                    "kind": ev["kind"],
                    "path": str(p),
                    "size": size,
                    "created_at": ev["ts"],
                    "artifact_id": arts.get(str(p)),
                    "export_type": export_type(ev["kind"], p, config_json=job.get("config_json")),
                    "ema": bool(ev.get("ema")),
                    "epoch": ev.get("epoch"),
                    "loss": ev["loss"] if ev.get("loss") is not None else step_losses.get(ev["step"]),
                    "sample_url": previews.get(ev["step"]),
                }
            )
    return out


@router.delete("/jobs/{jid}/checkpoints", response_model=m.Ok, response_model_exclude_unset=True)
def delete_job_checkpoint(jid: str, path: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    """Delete a saved output or resume point of this job from disk."""
    job = _get_job(c, jid)
    if job["type"] in {"tts_train", "tts_sample"}:
        raise ApiError("语音检查点随任务文件管理，请先归档任务。", code="tts.checkpoint_delete", status=409)
    saved = next(
        (
            ev
            for ev in _events_file(c, jid)
            if ev.get("type") == "checkpoint.saved" and str(Path(ev["path"])) == str(Path(path))
        ),
        None,
    )
    target = Path(path)
    if saved is None or not target.exists():
        raise NotFound("checkpoint not found", code="checkpoint.not_found")
    if saved.get("kind") != "full":
        artifact = c.db.fetchone("SELECT id FROM artifacts WHERE job_id=? AND path=?", (jid, str(target)))
        if artifact:
            return delete_artifact(artifact["id"], delete_file=True, c=c)
        if job["project_id"]:
            assert_version_writable(c, job["project_id"], job.get("version_id"))
        if target.is_file():
            target.unlink()
        return {"ok": True}
    if job["project_id"]:
        assert_version_writable(c, job["project_id"], job.get("version_id"))
    from .job_recovery import image_resume_state

    # Resume admission and checkpoint deletion share the database lock.
    with c.db.lock:
        waiting = c.db.fetchall(
            f"SELECT id FROM jobs WHERE status IN {ACTIVE_JOBS[:-1]},'paused','interrupted') "
            "AND (resume_from=? OR json_extract(config_json,'$.checkpoint.resume')=?)",
            (str(target), str(target)),
        )
        recovery_users = c.db.fetchall("SELECT * FROM jobs WHERE status='interrupted'")
        selected = any(
            point is not None and Path(point).resolve() == target.resolve()
            for point, _ in (image_resume_state(row) for row in recovery_users)
        )
        if waiting or selected or c.supervisor.is_running(jid):
            raise ApiError(
                "这个恢复点正被尚未结束的训练使用，任务结束或取消后才能删除。",
                code="checkpoint.in_use",
                status=409,
            )
        if target.is_symlink() or not target.is_dir() or not (target / "state.json").is_file():
            raise ApiError("not a resume point directory", code="checkpoint.invalid", status=409)
        shutil.rmtree(target)
    c.bus.publish("job.checkpoint", {"job_id": jid, "deleted": str(target)})
    return {"ok": True}


@router.get("/jobs/{jid}/files")
def job_file(jid: str, path: str, kind: str = "sample", c: ServiceContext = Depends(ctx)) -> Response:
    r = _get_job(c, jid)
    base = (
        (Path(r["samples_dir"]) if r.get("samples_dir") else Path(r["run_dir"]) / "samples")
        if kind == "sample"
        else Path(r["run_dir"])
    )
    target = (base / Path(path).name).resolve()
    if not target.exists() or base.resolve() not in target.parents:
        raise NotFound("file not found", code="file.not_found")
    return FileResponse(str(target))


@router.get("/jobs/{jid}/log", response_model=m.JobLog, response_model_exclude_unset=True)
def job_log(
    jid: str,
    offset: int = 0,
    limit: int = 1000,
    c: ServiceContext = Depends(ctx),
    tail: bool = False,
    before: int | None = None,
) -> dict[str, Any]:
    # The exit record is appended under this lock with the outcome it records, so a snapshot that
    # sees a stopped worker sees its final file; the page itself is read without holding the lock.
    with c.db.lock:
        r = _get_job(c, jid)
        # A live worker may be mid-line; a stopped one has written its final output.
        live = c.supervisor.is_running(jid) and r.get("exit_code") is None
        path = log_file(r)
        terminal = None if live else missing_failure_record(path, r)
    page = read_log(path, offset=offset, limit=limit, tail=tail, before=before, complete_only=live)
    # This separate record must never advance the worker file's byte cursor.
    page["terminal"] = terminal
    return page


@router.get(
    "/jobs/{jid}/log/raw",
    response_class=FileResponse,
    responses={200: {"content": {"text/plain": {}}, "description": "The complete job log, including saved supervisor failures"}},
)
def job_log_raw(jid: str, c: ServiceContext = Depends(ctx)) -> Response:
    with c.db.lock:
        r = _get_job(c, jid)
        path = log_file(r)
        live = c.supervisor.is_running(jid) and r.get("exit_code") is None
        terminal = None if live else missing_failure_record(path, r)
    if terminal is not None:
        def contents():
            last = b""
            remaining = terminal["offset"]
            try:
                with path.open("rb") as stream:
                    while remaining and (chunk := stream.read(min(remaining, 64 * 1024))):
                        remaining -= len(chunk)
                        last = chunk[-1:]
                        yield chunk
            except FileNotFoundError:
                pass
            if last and last != b"\n":
                yield b"\n"
            yield failure_record_bytes(terminal)

        return StreamingResponse(
            contents(),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{jid}-run.log"'},
        )
    if not path.is_file():
        raise NotFound("log file not found", code="file.not_found")
    return FileResponse(str(path), media_type="text/plain; charset=utf-8", filename=f"{jid}-run.log")


# --------------------------------------------------------------------------- queue settings
@router.get("/queue/settings", response_model=m.QueueSettings, response_model_exclude_unset=True)
def queue_settings(c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    return c.db.get_kv("queue.settings", {"held": False, "max_concurrent": None})


@router.get("/queue/devices", response_model=m.QueueDevices)
def queue_devices(c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    inventory = gpu_info()
    with c.db.lock:
        ownership = {}
        for jid, allocation in list(c.supervisor._devices.items()):
            job = c.db.fetchone("SELECT name,status FROM jobs WHERE id=?", (jid,))
            for device in c.supervisor._allocation(allocation):
                ownership[device] = {
                    "job_id": jid,
                    "job_name": job["name"] if job else jid,
                    "status": job["status"] if job else "running",
                }
        return {
            "devices": [gpu | ownership.get(gpu["device"], {}) for gpu in inventory],
            "max_concurrent": queue_settings(c).get("max_concurrent"),
            "blocked_reason": maintenance_reason(c.db),
            "restart_required": bool(c.db.get_kv("environment.maintenance", {}).get("restart_required")),
        }


@router.put("/queue/settings", response_model=m.QueueSettings, response_model_exclude_unset=True)
def put_queue_settings(body: m.QueueSettings, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    cur = queue_settings(c)
    cur.update(body.model_dump(exclude_unset=True))
    c.db.set_kv("queue.settings", cur)
    c.bus.publish("queue.changed", {})
    return cur


# --------------------------------------------------------------------------- artifacts
ADAPTER_ARTIFACT_KINDS = {"weights", "comfyui", "kohya"}


@lru_cache(maxsize=1024)
def _adapter_header(path: str, mtime_ns: int, size: int) -> tuple[tuple[str, ...], dict[str, str]]:
    """Tensor names and metadata of a safetensors file, read from its header alone."""
    del mtime_ns, size  # they key the cache, so a rewritten file is read again
    from safetensors import safe_open

    with safe_open(path, framework="pt") as file:
        return tuple(file.keys()), dict(file.metadata() or {})


def _artifact_row(r: dict[str, Any], c: ServiceContext | None = None) -> dict[str, Any]:
    from .artifact_types import export_type

    out = dict(r)
    meta = json.loads(r.get("meta_json") or "{}")
    out.pop("meta_json", None)
    path = Path(r["path"])
    if r["kind"] == "model" and path.is_dir():
        try:
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("format") == "ypuddin-full-model-v1":
                meta = {
                    "training_mode": "full",
                    "components": list(manifest.get("components", {})),
                    "frozen_assets": manifest.get("frozen_assets"),
                }
                out["family"] = manifest.get("family")
        except (OSError, ValueError):
            pass
    elif path.is_file():
        from ypuddin.adapters.convert import has_legacy_adapter_keys

        try:
            stat = path.stat()
            keys, header = _adapter_header(str(path), stat.st_mtime_ns, stat.st_size)
        except Exception:  # noqa: BLE001 - an unreadable file still lists; its download shows what it is
            keys, header = (), None
        if header is not None and r["kind"] in ADAPTER_ARTIFACT_KINDS:
            out["legacy_text_keys"] = has_legacy_adapter_keys(keys, header)
        if not meta and header is not None:
            meta = header
            args = {}
            for field in ("ss_network_args", "ypuddin.adapter"):
                try:
                    decoded = json.loads(header.get(field, "{}"))
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(decoded, dict):
                    args.update(decoded)
            rank = header.get("ss_network_dim", args.get("rank"))
            if isinstance(rank, str) and rank.isdecimal():
                rank = int(rank)
            alpha = header.get("ss_network_alpha", args.get("alpha"))
            if alpha != "full":
                try:
                    alpha = float(alpha)
                except (TypeError, ValueError):
                    alpha = None
                if alpha is not None and not math.isfinite(alpha):
                    alpha = None
            out.update(
                {
                    "algo": args.get("algo"),
                    "rank": rank,
                    "alpha": alpha,
                    "factor": args.get("factor"),
                    "family": header.get("ypuddin.family") or header.get("ss_base_model_version") or args.get("model_family"),
                }
            )
    out["metadata"] = {k: v for k, v in meta.items() if k != "ypuddin.targets"}
    out["export_type"] = export_type(r["kind"], path, family=out.get("family") or meta.get("ypuddin.family"))
    if out["export_type"] is None and r["kind"] == "model" and c and r.get("job_id"):
        job = c.db.fetchone("SELECT config_json FROM jobs WHERE id=?", (r["job_id"],))
        if job:
            out["export_type"] = export_type(r["kind"], path, config_json=job["config_json"])
    return out


@router.get("/artifacts", response_model=list[m.Artifact], response_model_exclude_unset=True)
def list_artifacts(
    project_id: str | None = None,
    c: ServiceContext = Depends(ctx),
    version_id: str | None = None,
    job_id: str | None = None,
) -> list[dict[str, Any]]:
    from .artifact_inventory import artifact_exists

    conditions, params = [], []
    for key, value in (("project_id", project_id), ("version_id", version_id), ("job_id", job_id)):
        if value:
            conditions.append(key + "=?")
            params.append(value)
    sql = "SELECT * FROM artifacts" + (" WHERE " + " AND ".join(conditions) if conditions else "")
    return [
        _artifact_row(r, c)
        for r in c.db.fetchall(sql + " ORDER BY created_at DESC", tuple(params))
        if artifact_exists(r)
    ]


def _get_artifact(c: ServiceContext, aid: str) -> dict[str, Any]:
    r = c.db.fetchone("SELECT * FROM artifacts WHERE id=?", (aid,))
    if not r:
        raise NotFound(f"artifact {aid} not found", code="artifact.not_found")
    return r


@router.get("/artifacts/{aid}", response_model=m.Artifact, response_model_exclude_unset=True)
def get_artifact(aid: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    return _artifact_row(_get_artifact(c, aid), c)


@router.delete("/artifacts/{aid}", response_model=m.Ok, response_model_exclude_unset=True)
def delete_artifact(aid: str, delete_file: bool = False, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    with c.db.lock:
        r = _get_artifact(c, aid)
        if r["project_id"]:
            assert_version_writable(c, r["project_id"], r.get("version_id"))
        references = c.db.fetchall(
            f"SELECT jobs.id, jobs.status IN {ACTIVE_JOBS} AS active FROM jobs "
            "JOIN json_each(jobs.config_json,'$.xyz.checkpoints') AS checkpoints "
            "WHERE jobs.type='xyz' AND checkpoints.key=?",
            (aid,),
        )
        if any(row["active"] or c.supervisor.is_running(row["id"]) for row in references):
            raise ApiError(
                "排队或运行中的模型测试正在使用此检查点，请先取消该测试并等待进程退出。",
                code="artifact.xyz_dependencies",
                status=409,
            )
        if delete_file:
            path = Path(r["path"])
            if r["kind"] == "model" and path.is_dir() and not path.is_symlink():
                try:
                    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    manifest = {}
                if manifest.get("format") != "ypuddin-full-model-v1":
                    raise ApiError(
                        "Model artifact manifest is missing or invalid", code="artifact.manifest", status=409
                    )
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        c.db.delete("artifacts", aid)
    return {"ok": True}


@router.get("/artifacts/{aid}/download")
def download_artifact(aid: str, c: ServiceContext = Depends(ctx)) -> Response:
    r = _get_artifact(c, aid)
    path = Path(r["path"])
    if r["kind"] == "model" and path.is_dir():
        if path.is_symlink() or not (path / "manifest.json").is_file():
            raise ApiError("Invalid model artifact directory", code="artifact.manifest", status=409)
        folder = Path(tempfile.mkdtemp(prefix="ypuddin-model-export-"))
        target = folder / (path.name + ".zip")
        try:
            with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
                for file in sorted(path.rglob("*")):
                    if file.is_symlink() or not file.resolve().is_relative_to(path.resolve()):
                        raise ApiError(
                            "Model artifact contains an external link", code="artifact.path", status=409
                        )
                    if file.is_file():
                        archive.write(file, str(Path(path.name) / file.relative_to(path)))
            return FileResponse(
                target,
                filename=target.name,
                background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True),
            )
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    return FileResponse(path, filename=path.name)


@router.post("/artifacts/{aid}/fix-text-keys", response_model=m.Artifact, response_model_exclude_unset=True)
def fix_artifact_text_keys(aid: str, c: ServiceContext = Depends(ctx)) -> dict[str, Any]:
    """Rename an older adapter's keys to the names ComfyUI reads; weights stay the same."""
    r = _get_artifact(c, aid)
    with (
        c.versions.mutation(r["project_id"], r.get("version_id"), data=False)
        if r["project_id"]
        else nullcontext()
    ):
        return _fix_text_keys(c, r)


def _fix_text_keys(c: ServiceContext, r: dict) -> dict[str, Any]:
    if r["kind"] not in ADAPTER_ARTIFACT_KINDS:
        raise ApiError(
            "仅适配器权重支持修复键名。", code="artifact.kind", status=422
        )
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from ypuddin.adapters.convert import modernize_adapter_keys

    path = Path(r["path"])
    if not path.is_file():
        raise NotFound("artifact file is missing", code="artifact.missing")
    # Compare file names directly: the training loader canonicalizes Klein aliases on read.
    tensors = load_file(str(path))
    with safe_open(str(path), framework="pt") as file:
        meta = dict(file.metadata() or {})
    try:
        renamed, renamed_meta = modernize_adapter_keys(tensors, meta)
    except ValueError as exc:
        raise ApiError(str(exc), code="artifact.duplicate_keys", status=422) from exc
    if renamed.keys() == tensors.keys() and renamed_meta == meta:
        return _artifact_row(r)
    staged = path.with_name(f".{path.name}.{new_id('k')}.tmp")
    try:
        save_file({k: v.contiguous() for k, v in renamed.items()}, str(staged), metadata=renamed_meta)
        # Whoever could read the file before still can, e.g. an inference tool under another account.
        os.chmod(staged, path.stat().st_mode & 0o7777)
        # The file is replaced in one step, so a reader sees either the old names or the new ones.
        os.replace(staged, path)
    except PermissionError as exc:
        raise ApiError(
            "the file is in use; try again when nothing reads it", code="artifact.busy", status=409
        ) from exc
    finally:
        staged.unlink(missing_ok=True)
    c.db.update("artifacts", r["id"], {"size": path.stat().st_size})
    return _artifact_row(c.db.fetchone("SELECT * FROM artifacts WHERE id=?", (r["id"],)))


_ = io
