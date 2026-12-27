"""Typed training configuration (single source of truth for CLI, service and UI)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import PureWindowsPath
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .intervals import INTERVAL_DEFAULTS, interval_disabled, normalize_interval_section
from .optimizer_rules import (
    optimizer_capabilities,
    optimizer_key,
    optimizer_policy,
    optimizer_specific_fields,
)
from .ui import F, ui

Algo = Literal["lora", "lokr", "loha", "ortho", "tlora", "full"]
RuleAlgo = Literal["lora", "lokr", "loha", "ortho", "tlora", "full", "none"]
DType = Literal["bf16", "fp16", "fp32"]
PositiveRank = Annotated[int, Field(ge=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class _IntervalConfig(_Strict):
    _interval_section: ClassVar[str]

    def __setattr__(self, name: str, value: Any) -> None:
        if name in INTERVAL_DEFAULTS[self._interval_section]:
            fallback = INTERVAL_DEFAULTS[self._interval_section][name][0]
            disabled = interval_disabled(value)
            super().__setattr__(name, fallback if disabled else value)
            super().__setattr__(f"{name}_enabled", not disabled)
            return
        super().__setattr__(name, value)

    @model_validator(mode="before")
    @classmethod
    def _legacy_intervals(cls, values: Any) -> Any:
        if isinstance(values, Mapping):
            return normalize_interval_section(cls._interval_section, values)
        return values


# --------------------------------------------------------------------------- model
class ModelConfig(_Strict):
    family: Literal["anima", "krea2", "sdxl", "flux", "flux2", "flux3", "moss_image", "toy"] = F(
        "anima",
        help="模型系列决定主模型、文本编码器和训练方式。",
        ui_=ui("model", order=0, control="select"),
    )
    dit_path: str | None = F(
        None,
        help="DiT 主干权重（safetensors；支持官方 bf16 与 ComfyUI fp8_scaled 文件）",
        ui_=ui("model", order=10, control="path"),
    )
    text_encoder_path: str | None = F(
        None,
        help="文本编码器（Anima：Qwen3-0.6B；Krea 2：Qwen3-VL-4B-Instruct）——HF 目录或单文件 safetensors",
        ui_=ui("model", order=20, control="path"),
    )
    text_encoder_2_path: str | None = F(
        None,
        help="SDXL 的第二文本编码器 CLIP-G，完整模型通常已内含。",
        ui_=ui("model", order=25, control="path", show_when="model.family == 'sdxl'"),
    )
    vae_path: str | None = F(None, help="VAE 权重", ui_=ui("model", order=30, control="path"))
    tokenizer_path: str | None = F(
        None,
        help="自定义分词器目录。SDXL 需指定同时包含 tokenizer/ 与 tokenizer_2/ 的根目录；Anima 可指定旧版 T5 spiece 目录。留空按模型自动选择，必要时使用内置资源。",
        ui_=ui("model", order=40, control="path", advanced=True),
    )
    dtype: Literal["auto", "bf16", "fp16", "fp32"] = F(
        "auto",
        help="跟随模型读取权重精度；受支持的 FP8 权重使用 BF16 计算，CPU/Apple 使用 FP32。也可手动指定加载精度。",
        ui_=ui("model", order=50, control="select", advanced=True),
    )
    attention: Literal["auto", "sdpa", "sage", "xformers", "flash_attn", "metal_flash"] = F(
        "auto",
        help="主模型计算注意力的方式，影响训练速度和显存占用，默认使用 PyTorch 内置的 SDPA。Apple Metal FlashAttention 只加速受支持的 FP32 主模型注意力，带 mask 或 dropout 的调用改用 SDPA。文本编码器和 VAE 保持原来的实现，SageAttention 只用于采样。",
        ui_=ui("model", order=60, control="select", advanced=True),
    )
    prediction_type: Literal["epsilon", "v_prediction"] = F(
        "epsilon",
        help="按 SDXL 模型的训练方式选择。常规 SDXL 使用 epsilon；只有明确标注 v-prediction 的模型才改成 v_prediction。选错会使训练和预览结果异常。",
        ui_=ui("model", order=70, control="select", show_when="model.family == 'sdxl'"),
    )
    zero_terminal_snr: bool = F(
        False,
        help="仅在 SDXL 模型明确要求 zero terminal SNR 时启用，需同时选择 v_prediction。",
        ui_=ui("model", order=80, control="switch", advanced=True, show_when="model.family == 'sdxl'"),
    )
    sdxl_max_token_length: Literal[75, 150, 225] = F(
        75,
        help="SDXL 标签长度，不含 BOS/EOS；150/225 按 75 token 分块编码，超出部分截断。训练与预览共用此长度；增加长度会增加显存和耗时，修改后需重建文本缓存。",
        ui_=ui("model", order=85, control="select", advanced=True, show_when="model.family == 'sdxl'"),
    )
    training_guidance: float = F(
        1.0,
        ge=0,
        le=30,
        help="旧 FLUX 模型的引导条件，仅为读取历史配置保留；Klein 不使用此参数。",
        ui_=ui("model", order=90, advanced=True, show_when="model.family == 'flux'"),
    )
    flux2_variant: Literal["auto", "dev", "klein-base-4b", "klein-base-9b"] = F(
        "auto",
        help="完整目录可自动读取类型；Klein 单文件请按发布说明选择基础版 4B 或 9B。蒸馏版不支持训练。",
        ui_=ui("model", order=5, control="select", show_when="model.family == 'flux2'"),
    )
    krea2_variant: Literal["raw", "auto", "turbo"] = F(
        "raw",
        help="已登记模型沿用其 Raw/Turbo 类型；无法识别的本地文件需要按发布说明确认。Turbo 仅用于采样。",
        ui_=ui("model", order=5, control="select", show_when="model.family == 'krea2'"),
    )

    @model_validator(mode="after")
    def check_prediction_schedule(self):
        if self.zero_terminal_snr and (self.family != "sdxl" or self.prediction_type != "v_prediction"):
            raise ValueError("zero_terminal_snr requires SDXL v_prediction")
        return self


# --------------------------------------------------------------------------- dataset
CaptionWeight = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class CaptionConfig(_Strict):
    content_type: Literal["auto", "text", "anima_json", "gbc", "moss_caption", "moss_layout"] = F(
        "auto", help="自动识别标签内容，或选择 TXT、Anima JSON、MOSS Caption JSON、MOSS Layout JSON。文件后缀由数据来源单独选择。",
        ui_=ui("caption", order=-20),
    )
    structured_mode: Literal["native", "gbc_to_moss", "natural_language"] = F(
        "native", help="原生格式直接使用标签；MOSS Layout JSON 可选择把 GBC 标注转为 MOSS Layout，仅用于 MOSS-Image。",
        ui_=ui("caption", order=-10),
    )
    moss_caption_weights: tuple[CaptionWeight, CaptionWeight, CaptionWeight] = F(
        (1.0, 1.0, 1.0),
        help="MOSS Caption JSON 的长、中、短描述抽取权重。每次训练取样随机选一条，0 表示不抽取该长度。",
        ui_=ui(
            "caption", order=-5,
            show_when="model.family == 'moss_image' && dataset.caption.content_type in ['moss_caption', 'auto']",
        ),
    )
    prefix: str = F("", help="加在 caption 前的文本", ui_=ui("caption", order=0, advanced=True))
    suffix: str = F("", help="加在 caption 后的文本", ui_=ui("caption", order=10, advanced=True))
    trigger_word: str | None = F(
        None, help="触发词：放在最前且不参与洗牌/丢弃", ui_=ui("caption", order=20, advanced=True)
    )
    keep_tokens: int = F(
        0,
        ge=0,
        help="仅用于 TXT：保留前 N 个标签，不参与打乱或标签丢弃。分类 JSON 按字段分组处理，不使用此计数。",
        ui_=ui(
            "caption",
            order=30,
            show_when="dataset.caption.shuffle == true || dataset.caption.tag_dropout > 0",
        ),
    )
    shuffle: bool = F(
        False,
        help="TXT 打乱未保留的标签；分类 JSON 仅分别打乱 appearance、tags、environment 组内的标签，固定信息及自然语言 nl 不动。使用文本缓存时从预生成的随机变体中选择。",
        ui_=ui("caption", order=40, control="switch"),
    )
    tag_dropout: float = F(
        0.0,
        ge=0,
        le=1,
        help="每个可变标签被丢弃的概率。分类 JSON 只作用于 appearance、tags、environment，允许整组丢空；固定信息和 nl 保留。",
        ui_=ui("caption", order=50, control="slider", step=0.01),
    )
    caption_dropout: float = F(
        0.0,
        ge=0,
        le=1,
        help="整条 caption 置空的概率（无条件训练，服务于 CFG）",
        ui_=ui("caption", order=60, control="slider", step=0.01),
    )
    weighted: bool = F(
        False,
        help="识别 (标签)、(标签:1.2) 和 [标签]，调整 SDXL 两个 CLIP 的文本特征权重。适用于整个训练任务，也用于采样提示词。",
        ui_=ui("caption", order=65, control="switch", advanced=True, show_when="model.family == 'sdxl'"),
    )
    separator: str = F(",", help="tag 分隔符", ui_=ui("caption", order=70, advanced=True))
    wildcard: bool = F(
        False, help="支持 {a|b} 通配符随机选择", ui_=ui("caption", order=80, control="switch", advanced=True)
    )
    cache_variants: int = F(
        8,
        ge=1,
        le=256,
        help="文本编码为 cached 时，每张图预缓存的 caption 随机变体数（仅 shuffle / tag_dropout / wildcard 生效时有意义）",
        ui_=ui("caption", order=90, advanced=True, show_when="dataset.text_encoding != 'online'"),
    )

    @field_validator("moss_caption_weights")
    @classmethod
    def check_caption_weights(cls, weights):
        if not any(weights) or not math.isfinite(sum(weights)):
            raise ValueError("长、中、短描述的权重总和必须大于 0 且为有限数。")
        return weights


class DatasetSourceConfig(_Strict):
    pair_path: str | None = F(None, help="图片滑块的负向图片目录，按相对路径去除扩展名后与训练图片一一配对。", ui_=ui(control="path"))
    reference_dir: str | None = F(None, help="编辑训练的参考图片目录，按相对路径去除扩展名后与目标图片一一配对。", ui_=ui(control="path"))
    excluded_files: list[str] = F(default_factory=list, help="暂不参与训练的相对文件路径")
    excluded_dirs: list[str] = F(default_factory=list, help="由独立来源管理的相对子目录")

    @field_validator("excluded_files", "excluded_dirs")
    @classmethod
    def _relative_exclusions(cls, paths: list[str]) -> list[str]:
        result = []
        for value in paths:
            path = value.replace("\\", "/").rstrip("/")
            if not path or path.startswith("/") or PureWindowsPath(path).drive or any(part in ("", ".", "..") for part in path.split("/")):
                raise ValueError("excluded paths must stay relative to the source directory")
            result.append(path)
        return sorted(set(result))

    path: str = F(..., help="图片目录（递归）", ui_=ui(control="path"))
    repeats: int = F(
        1,
        ge=1,
        help="该来源每张图在每轮出现的次数，默认 1；增大会提高该来源的出现频率，并增加每轮训练项，不会复制磁盘文件。多基准分辨率还会按分辨率数展开。",
    )
    caption_ext: str = F(
        "auto",
        help="auto 查找同名标签文件，JSON 优先于 TXT；指定 .txt、.json 或自定义后缀时只读取该格式。",
    )
    is_reg: bool = F(
        False,
        help="将该来源作为类别先验保持数据，默认关闭。启用后使用独立标签设置，不自动加入主体触发词，且不会被自动切入验证集；它仍参与训练。",
    )
    prior_weight: float = F(
        1.0,
        ge=0,
        help="仅正则来源生效的单图损失倍率，默认 1 与普通图等权，0 不提供该图的损失梯度；改变它不会改变正则图出现次数。出现频率由图片数和 repeats 决定。",
    )
    class_prompt: str | None = F(None, help="缺少 caption 文件时使用的默认 caption")
    caption: CaptionConfig | None = F(None, help="覆盖数据集级 caption 设置")
    resolutions: list[int] | None = F(None, help="覆盖数据集级分辩率列表")


def resize_algorithm_applies(
    task: str | None, slider_mode: str | None, resolution_mode: str | None, native_overflow: str | None,
) -> bool:
    """Edit references can shrink independently. Partial presets may not specify a task."""
    if task == "slider" and slider_mode == "text":
        return False
    return task in (None, "edit") or resolution_mode != "native" or native_overflow != "error"


class DatasetConfig(_Strict):
    sources: list[DatasetSourceConfig] = F(
        default_factory=list, help="数据源列表", ui_=ui("dataset", order=0)
    )
    resolutions: list[int] = F(
        [1024],
        help="单个分辨率填 1024；多个用逗号或空格分隔，如 1024, 1536。填写正整数边长，不写 1024×1024。1024 表示每桶约 1024×1024 像素，并非都裁成正方形。每张图会在每个基准分辨率各训练一次，增加总样本和步数。",
        ui_=ui("dataset", order=10, control="tags", show_when="dataset.resolution_mode == 'bucket'"),
    )
    resolution_mode: Literal["bucket", "native"] = F(
        "bucket",
        help="分桶在面积和比例限制内选择裁切或补边最少的尺寸；效果相同时优先减少缩放。原生保留每图尺寸，不放大小图，并按最终相同宽高合批。是否保留完整画面由下方图像适配方式控制，超出单图上限按策略缩小或报错。",
        ui_=ui("dataset", order=5, control="select"),
    )
    native_batch_mode: Literal["physical", "area"] = F(
        "physical",
        help="物理批次将相同宽高的图片一起计算；按面积拆分将同一批图片分次计算并汇总梯度，减少单次计算的显存占用。两种方式保留相同的批量大小和训练步数。",
        ui_=ui("dataset", order=8, control="select", show_when="dataset.resolution_mode == 'native'"),
    )
    native_batching_version: Literal[1, 2, 3] = F(
        2,
        help="原生训练批量策略版本，用于区分任务快照与恢复点。",
        ui_={"x-ui": {"hidden": True}},
    )
    image_fit: Literal["crop", "pad"] = F(
        "crop",
        help="保留完整画面：等比缩放后补边，补边区域不计入直接损失，但仍作为模型输入。裁切填满尺寸：等比缩放至填满后，按裁切保留位置裁剪。新项目默认保留完整画面；旧配置沿用原来的裁切设置。",
        ui_=ui("dataset", order=6, control="select"),
    )
    crop_anchor: Literal[
        "top_left", "top", "top_right", "left", "center", "right", "bottom_left", "bottom", "bottom_right"
    ] = F(
        "center",
        help="选择裁切时保留的位置。上中贴住原图顶部，从下方裁掉多余部分，适合保留头部；左右位置同理。原生尺寸与分桶裁切均生效，图片与遮罩使用相同位置。默认居中。",
        ui_=ui("dataset", order=7, control="select", show_when="dataset.image_fit == 'crop'"),
    )
    resize_algorithm: Literal["lanczos", "lanczos_hq", "dpid"] = F(
        "lanczos",
        help="选择训练图片缩小时的重采样算法。标准 Lanczos 为默认值，高保真 Lanczos 减少边缘光晕，DPID 突出细线和纹理。放大时使用标准 Lanczos，遮罩仍用双线性插值。",
        ui_=ui(
            "dataset", order=9, control="select",
            show_when="dataset.resolution_mode != 'native' || dataset.native_overflow != 'error' || training.task == 'edit'",
        ),
    )
    native_max_pixels_mode: Literal["auto", "auto_vram", "custom"] = F(
        "custom",
        help="分辨率优先按实际训练图片、最长边限制和模型对齐要求计算面积上限；显存优先在该上限内按显存估算选择面积；手动使用填写的像素上限。",
        ui_=ui("dataset", order=10, control="select", show_when="dataset.resolution_mode == 'native'"),
    )
    native_max_pixels_resolved: int | None = F(
        None, ge=1, le=67_108_864,
        help="显存优先任务已确定的图像面积上限；恢复训练沿用此值。",
        ui_={"x-ui": {"hidden": True}},
    )
    native_max_pixels: int = F(
        1_048_576,
        ge=1024,
        le=67_108_864,
        help="原生模式单张训练画布的像素上限，包含补边。按面积拆分时，也用此上限控制每次计算的图片总面积。最长边限制和模型对齐同时生效，调大通常需要更多显存。",
        ui_=ui("dataset", order=11, show_when="dataset.resolution_mode == 'native'"),
    )
    native_max_side: int = F(
        4096,
        ge=32,
        le=8192,
        help="原生模式单边长度上限，包含对齐补边；超限后按下方策略等比缩小或报错。",
        ui_=ui("dataset", advanced=True, order=12, show_when="dataset.resolution_mode == 'native'"),
    )
    native_overflow: Literal["downscale", "error"] = F(
        "downscale",
        help="图片超出像素或单边上限时，选择等比缩小或停止并提示调整。",
        ui_=ui(
            "dataset",
            order=13,
            control="select",
            show_when="dataset.resolution_mode == 'native'",
            advanced=True,
        ),
    )
    aspect_ratio_limit: float = F(
        2.0,
        ge=1.0,
        help="分桶最大长边/短边比，默认 2 对应最宽 2:1、最高 1:2。更狭长的原图进入最近的桶，按适配方式补边或裁切；大量长图可提高此值或改用原生模式减少补边。",
        ui_=ui("dataset", advanced=True, order=20, show_when="dataset.resolution_mode == 'bucket'"),
    )
    area_tolerance: float = F(
        0.10,
        ge=0,
        le=0.5,
        help="候选桶面积相对基准面积的允许偏差，默认 0.10 即 ±10%；用于容纳尺寸对齐后的不同长宽比，不是裁剪比例。通常保持默认。",
        ui_=ui("dataset", order=30, advanced=True, show_when="dataset.resolution_mode == 'bucket'"),
    )
    bucket_step: int | None = F(
        None,
        ge=8,
        help="候选桶宽高的间隔，留空通常为 64 像素，且必须是模型尺寸对齐值的倍数。较小间隔可产生更多形状，也会使同尺寸批次更分散；先用默认并查看数据计划。",
        ui_=ui("dataset", order=35, advanced=True, show_when="dataset.resolution_mode == 'bucket'"),
    )
    bucket_no_upscale: bool = F(
        False,
        help="默认允许小图放大；启用后先缩小并对齐候选桶，再选择裁切或补边最少的尺寸。短边小于模型对齐要求时需选保留完整画面。想逐图保留原始大小可选原生模式。",
        ui_=ui("dataset", advanced=True, order=40, control="switch", show_when="dataset.resolution_mode == 'bucket'"),
    )
    batch_size: int = F(
        1,
        ge=1,
        help="每张显卡一次前向与反向同时处理的图片数上限。分桶和原生模式均按最终相同宽高合批；同尺寸图片充足时达到此数量，尾批按实际图数执行，不复制补齐。梯度累积决定多少批次后更新参数；原生模式按参与更新的实际图片数归一化。",
        ui_=ui("dataset", order=50),
    )
    caption: CaptionConfig = F(
        default_factory=CaptionConfig, help="caption 处理", ui_=ui("dataset", order=60)
    )
    flip: bool = F(
        False, help="随机水平翻转（缓存双份 latent）", ui_=ui("dataset", order=70, control="switch")
    )
    masked_loss: bool = F(
        False, help="用 .mask.png 或 alpha 通道加权损失", ui_=ui("dataset", order=80, control="switch")
    )
    num_workers: int = F(
        2, ge=0, help="DataLoader 进程数（Windows 建议 0）", ui_=ui("dataset", order=90, advanced=True)
    )
    cache_dir: str | None = F(
        None,
        help="缓存目录（默认 <output_dir>/cache）",
        ui_={"x-ui": {"hidden": True}},
    )
    cache_latents: bool = F(
        True,
        help="训练前缓存图像编码并在后续复用；关闭后每批重新编码。",
        ui_=ui("dataset", order=110, control="switch", advanced=True),
    )
    text_encoding: Literal["auto", "online", "cached"] = F(
        "auto",
        help="自动按模型选择。每步处理适合动态标签；训练前缓存可卸载文本编码器，减少显存占用。",
        ui_=ui("dataset", order=120, control="select", advanced=True),
    )

    @field_validator("resolutions")
    @classmethod
    def _res(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("resolutions must not be empty")
        out = sorted({int(r) for r in v}, reverse=True)
        for r in out:
            if r < 32 or r > MAX_SIDE:
                raise ValueError(f"resolution {r} out of range [32, {MAX_SIDE}]")
        return out


# --------------------------------------------------------------------------- adapter
def _check_factor(value: int | None) -> int | None:
    if value is not None and value != -1 and value < 1:
        raise ValueError("factor must be -1 or a positive integer")
    return value


class AdapterRule(_Strict):
    match: str = F(..., help="模块名匹配：glob，或 're:' 前缀正则")
    algo: RuleAlgo | None = F(None, help="覆盖算法；none 表示排除")
    rank: PositiveRank | Literal["full"] | None = None
    alpha: float | None = F(None, gt=0)
    factor: int | None = None
    lr: float | None = F(None, ge=0, help="该组参数的学习率（覆盖 optimizer.lr）")
    dropout: float | None = F(None, ge=0, lt=1)
    rank_dropout: float | None = F(None, ge=0, lt=1)

    _factor = field_validator("factor")(_check_factor)


class AdapterConfig(_Strict):
    algo: Algo = F(
        "lokr",
        help="附加权重的结构：LoRA 最常用；LoKr 参数通常最少；LoHa 表达能力更强；OrthoLoRA 在底模的主方向上做正交旋转；T-LoRA 按噪声强度调整可用的秩。full 直接训练目标层的完整权重并导出差分。",
        ui_=ui("adapter", order=0, control="select"),
    )
    rank: PositiveRank | Literal["full"] = F(
        16,
        help="低秩分解的大小，默认 16：越大能学到的细节越多，文件也越大。LoKr 的 full 表示保留完整的两个 Kronecker 因子 W1/W2，不做低秩拆分，仍是 LoKr 适配器；整数秩过大时 LoKr 也会自动保留对应完整因子。",
        ui_=ui("adapter", order=10),
    )
    alpha: float = F(
        16.0,
        gt=0,
        help="适配器更新的缩放系数，通常按 alpha/rank 缩放；默认 alpha=rank=16 时为 1。rsLoRA 使用 alpha/√rank。LoKr 两个因子都为完整矩阵时缩放固定为 1，此值不生效。",
        ui_=ui("adapter", order=20),
    )
    factor: int = F(
        -1,
        help="LoKr 的整数分解方式：默认 -1 在每个层维度中选接近平方根的一对因子；正数优先按该因子分解，不能整除时取不大于它的可用因子并给出提示。它决定 W1/W2 的形状，不是训练秩。",
        ui_=ui("adapter", advanced=True, order=30, show_when="adapter.algo == 'lokr'"),
    )
    decompose_both: bool = F(
        False,
        help="在秩足够小时，也把 LoKr 较小的 W1 因子做低秩拆分。默认关闭；rank=full 时无效，整数秩不够小时也会保留完整 W1。",
        ui_=ui("adapter", order=40, control="switch", advanced=True, show_when="adapter.algo == 'lokr'"),
    )
    rs_lora: bool = F(
        False,
        help="rsLoRA：scale = alpha / sqrt(rank)",
        ui_=ui("adapter", order=50, control="switch", advanced=True),
    )
    dora: bool = F(
        False,
        help=(
            "DoRA 分别学习权重的幅度和方向，默认关闭；作用于 LoRA、LoHa、LoKr 和 OrthoLoRA 层，按规则使用 LyCORIS Full 或 T-LoRA 的层不启用。"
            "只有一个输出通道的层（如 Krea 2 的 txtfusion.projector）不使用 DoRA，按所选算法训练；继续训练时沿用原任务的设置。"
        ),
        ui_=ui("adapter", order=60, control="switch"),
    )
    dora_axis: Literal["input", "output"] = F(
        "input",
        help=(
            "input 每个输入通道一个幅度，是默认方向；ComfyUI、Forge 和 A1111 都能加载，LyCORIS 自带的工具不支持。"
            "output 每个输出通道一个幅度，是 LyCORIS 的默认方向；ComfyUI 和 Forge 能加载，A1111 不支持，"
            "Forge 与 ComfyUI 的出图不一致，Anima 上可能严重失真。"
            "继续训练时须与原权重方向一致。"
        ),
        ui_=ui("adapter", advanced=True, order=61, control="select", show_when="adapter.dora == true"),
    )
    dora_compute_mode: Literal["standard", "comfyui", "standard_fused"] = F(
        "standard",
        help=(
            "标准模式：使用 FP32 计算 DoRA，不考虑权重保存和融合时的精度变化；未写此项的旧配置按标准模式读取。"
            "标准融合模式：保持 FP32 范数计算，在支持的 CUDA 线性层上使用融合内核；其他情况使用标准计算，恢复时沿用原后端。"
            "兼容模式：训练时考虑权重保存和融合过程中的精度变化，减少导出前后的计算差异，是新配置的默认值。"
            "按输出通道时，兼容模式也不能让 Forge 与 ComfyUI 的出图一致。"
        ),
        ui_=ui("adapter", advanced=True, order=62, control="select", show_when="adapter.dora == true"),
    )
    dora_merge_dtype: Literal["auto", "bf16", "fp16", "fp32"] = F(
        "auto",
        help="底模与 DoRA 权重合并时的计算精度。自动根据当前底模和加载设置确定。它不改变可训练参数精度或权重保存精度。",
        ui_=ui("adapter", advanced=True, order=63, control="select",
               show_when="adapter.dora == true && adapter.dora_compute_mode == 'comfyui'"),
    )
    init: Literal["default", "scalar"] = F(
        "default",
        help="初始化：default（一侧置零）/ scalar（全随机 + 可训练标量从 0 起）",
        ui_=ui("adapter", order=70, control="select", advanced=True),
    )
    tlora_min_rank: int | None = F(
        None,
        ge=1,
        help="噪声最大时仍然使用的秩。噪声越小可用的秩越多，接近干净图时用满 Rank；留空为 Rank 的一半。",
        ui_=ui("adapter", advanced=True, order=72, show_when="adapter.algo == 'tlora'"),
    )
    tlora_power: float = F(
        1.0,
        gt=0,
        le=8,
        help="可用的秩随噪声变化的曲线，默认 1 为线性：大于 1 时高噪声段更久只用较少的秩，小于 1 时更早放开。",
        ui_=ui("adapter", order=74, advanced=True, show_when="adapter.algo == 'tlora'"),
    )
    tlora_ortho: bool = F(
        True,
        help="用正交初始化开始训练：各秩从互相独立的方向开始，训练开始时不改变底模输出。关闭则与普通 LoRA 的初始化相同。",
        ui_=ui("adapter", advanced=True, order=76, control="switch", show_when="adapter.algo == 'tlora'"),
    )
    dropout: float = F(
        0.0, ge=0, lt=1, help="对适配器输出的 dropout", ui_=ui("adapter", order=80, advanced=True)
    )
    rank_dropout: float = F(0.0, ge=0, lt=1, help="秩轴 dropout", ui_=ui("adapter", order=90, advanced=True))
    module_dropout: float = F(
        0.0, ge=0, lt=1, help="整模块跳过概率", ui_=ui("adapter", order=100, advanced=True)
    )
    preset: str = F(
        "attn-mlp",
        help="选择哪些层参与训练：选项和层数由当前模型提供。attn-mlp 通常包含注意力和 MLP；full-linear 覆盖主模块中的全部线性层。",
        ui_=ui("adapter", advanced=True, order=110, control="select"),
    )
    layer_types: Literal["linear", "linear_conv"] = F(
        "linear",
        help=(
            "训练层范围内哪些类型的层添加适配器：linear 只训练线性层；linear_conv 同时训练卷积层，"
            "目前只有 SDXL 的 UNet 含卷积层。卷积层的 Rank 和 Alpha 可以单独设置。"
        ),
        ui_=ui("adapter", advanced=True, order=112, control="select"),
    )
    conv_rank: int | None = F(
        None,
        ge=1,
        help="大于 1×1 的卷积层使用的 Rank，与 kohya、LyCORIS 的 conv_dim 相同；留空与 Rank 相同。1×1 卷积按 Rank 训练。",
        ui_=ui("adapter", advanced=True, order=114, show_when="adapter.layer_types == 'linear_conv'"),
    )
    conv_alpha: float | None = F(
        None,
        gt=0,
        help="大于 1×1 的卷积层使用的 Alpha，与 kohya、LyCORIS 的 conv_alpha 相同；留空与 Alpha 相同。",
        ui_=ui("adapter", advanced=True, order=116, show_when="adapter.layer_types == 'linear_conv'"),
    )
    rules: list[AdapterRule] = F(
        default_factory=list, help="按序匹配的覆盖规则", ui_=ui("adapter", advanced=True, order=120, control="rules")
    )
    mode: Literal["auto", "bypass", "merged"] = F(
        "auto",
        help="执行路径（auto 按算法与底模精度选择）",
        ui_=ui("adapter", order=130, control="select", advanced=True),
    )
    param_dtype: Literal["fp32", "bf16"] = F(
        "fp32",
        help="适配器可训练参数的存储精度，默认 FP32；不决定导出文件或外部工具融合权重的精度。",
        ui_=ui("adapter", order=140, control="select", advanced=True),
    )
    lr_scale: dict[str, float] = F(
        default_factory=dict,
        help="按参数类别的学习率倍率，如 {'up': 16}（LoRA+）或 {'w1': 0.5}",
        ui_=ui("adapter", order=150, advanced=True),
    )
    resume_weights: str | None = F(
        None, help="从已有适配器权重热启动", ui_=ui("adapter", order=160, control="path", advanced=True)
    )

    _factor = field_validator("factor")(_check_factor)


# --------------------------------------------------------------------------- objective
class ObjectiveConfig(_Strict):
    timestep_sampling: Literal[
        "uniform", "logit_normal", "shift", "resolution_shift", "resolution_sqrt", "mode", "cosmap", "moss_image"
    ] = F(
        "shift",
        help="训练噪声强度分布，t 越大噪声越多。shift 在 logit-normal 抽样后应用固定偏移；uniform 均匀抽样。resolution_shift 按 token 数线性计算 mu 后取 exp(mu)；resolution_sqrt 将基础 shift 乘以 token 数与参考值之比的平方根。预览图使用独立的噪声调度设置。",
        ui_=ui("objective", advanced=True, order=0, control="select"),
    )
    logit_mean: float = F(
        0.0,
        help="logit-normal 在 sigmoid 变换前的均值，默认 0；提高会偏向较高噪声，降低会偏向较低噪声。仅对应训练时间步分布，通常先保持默认。",
        ui_=ui(
            "objective",
            advanced=True,
            order=10,
            show_when="objective.timestep_sampling in ['logit_normal','shift','resolution_shift','resolution_sqrt']",
        ),
    )
    logit_std: float = F(
        1.0,
        gt=0,
        help="logit-normal 在 sigmoid 变换前的标准差，默认 1；提高会增加靠近低噪声和高噪声端点的样本。",
        ui_=ui(
            "objective",
            advanced=True,
            order=20,
            show_when="objective.timestep_sampling in ['logit_normal','shift','resolution_shift','resolution_sqrt']",
        ),
    )
    res_shift_tokens: tuple[int, int] = F(
        (256, 4096),
        help="按 token 数插值 shift 的两个参考位置，通用默认 256 和 4096；它们不是图像尺寸上限，区间外仍会外推。修改时须与下方 mu 成对理解；Krea 2 的族推理默认参考上端为 6400。",
        ui_=ui(
            "objective",
            order=25,
            advanced=True,
            show_when="objective.timestep_sampling == 'resolution_shift'",
        ),
    )
    res_shift_mu: tuple[float, float] = F(
        (0.5, 1.15),
        help="两个 token 参考位置对应的 mu，默认 0.5 和 1.15；线性插值后用 exp(mu) 得到 shift。通常保留模型默认值。",
        ui_=ui(
            "objective",
            order=26,
            advanced=True,
            show_when="objective.timestep_sampling == 'resolution_shift'",
        ),
    )
    shift: float = F(
        3.0,
        gt=0,
        help="训练时间步的基础偏移。固定 shift 模式直接使用此值；resolution_sqrt 再乘以 token 数与参考值之比的平方根。最终偏移 s 大于 1 时推向高噪声，公式为 t'=s·t/(1+(s-1)·t)。预览另有采样 shift。",
        ui_=ui("objective", advanced=True, order=30, show_when="objective.timestep_sampling in ['shift','resolution_sqrt']"),
    )
    resolution_reference_mode: Literal["manual", "auto"] = F(
        "manual",
        help="自动按最终训练画布的 token 数取样本加权中位数，包含数据重复次数；手动使用指定的参考 token。",
        ui_=ui(
            "objective", advanced=True, order=31, control="select",
            show_when="objective.timestep_sampling == 'resolution_sqrt'",
        ),
    )
    resolution_reference_tokens: int = F(
        4096, gt=0,
        help="基础 shift 对应的图像 token 数。Anima 的 1024×1024 图像对应 4096；训练时按实际潜空间和 patch 尺寸计算 token 数。例如 token 数为参考值的 4 倍时，基础 shift 乘以 2。",
        ui_=ui(
            "objective", advanced=True, order=32,
            show_when="objective.timestep_sampling == 'resolution_sqrt' && objective.resolution_reference_mode == 'manual'",
        ),
    )
    resolution_reference_tokens_resolved: int | None = F(
        None, gt=0,
        help="任务启动时确定的自动参考 token，恢复训练时沿用原值。",
        ui_={"x-ui": {"hidden": True}},
    )
    mode_scale: float = F(
        1.29,
        help="mode 训练时间步分布的形状系数，默认 1.29；仅在选择 mode 时生效。通常保持默认，并通过时间步诊断观察实际抽样分布。",
        ui_=ui("objective", advanced=True, order=40, show_when="objective.timestep_sampling == 'mode'"),
    )
    stratified: bool = F(
        True,
        help="默认开启，将同一次前向批次的随机分位数分散到不同区间，再打乱顺序；批内只有 1 张图时与普通抽样一致。可关闭以对照独立随机抽样。",
        ui_=ui("objective", order=50, control="switch", advanced=True),
    )
    t_min: float = F(
        0.0,
        ge=0,
        lt=1,
        help="训练时间步裁剪下限，默认 0；实际计算避开精确端点。提高会把更低噪声样本裁到此值，而不是重新抽样；应小于上限。",
        ui_=ui("objective", order=60, advanced=True),
    )
    t_max: float = F(
        1.0,
        gt=0,
        le=1,
        help="训练时间步裁剪上限，默认 1；实际计算避开精确端点。降低会把更高噪声样本裁到此值，而不是重新抽样；应大于下限。",
        ui_=ui("objective", order=70, advanced=True),
    )
    loss: Literal["mse", "huber", "pseudo_huber"] = F(
        "mse",
        help="默认 MSE 平方误差。Huber/pseudo-Huber 调整大误差的惩罚方式，更换后损失数值不能直接与 MSE 比较。",
        ui_=ui("objective", advanced=True, order=80, control="select"),
    )
    huber_c: float = F(
        0.1,
        gt=0,
        help="Huber/pseudo-Huber 从小误差过渡到大误差区域的尺度，默认 0.1；MSE 不使用此值。",
        ui_=ui("objective", advanced=True, order=90, show_when="objective.loss != 'mse'"),
    )
    weighting: Literal["none", "sigma_sqrt", "cosmap", "snr_like", "cosmos", "min_snr"] = F(
        "none",
        help="给不同噪声时间步的损失乘权重，默认 none 等权；它不改变时间步抽样概率。其他方案会改变优化重点和损失量级，建议先保留默认建立对照。",
        ui_=ui("objective", advanced=True, order=100, control="select"),
    )
    snr_gamma: float = F(
        5.0,
        gt=0,
        allow_inf_nan=False,
        help="SNR 截断值，默认 5。SDXL 的 Min-SNR 按实际噪声调度和 ε/v 预测计算损失权重；Flow 模型的 snr_like 是不同公式。仅选择对应加权方式时生效，不改变时间步抽样。",
        ui_=ui("objective", advanced=True, order=110, show_when="objective.weighting in ['snr_like', 'min_snr']"),
    )
    noise_offset: float = F(
        0.0, ge=0, allow_inf_nan=False,
        help="为每张图的各潜空间通道加入共享噪声，影响输入及训练目标。0 关闭；不与多分辨率噪声同时启用。",
        ui_=ui("objective", order=130, advanced=True, show_when="model.family in ['anima', 'krea2', 'sdxl', 'flux2', 'flux3', 'moss_image']"),
    )
    multires_noise_iterations: int = F(
        0, ge=0, le=10,
        help="叠加低分辨率噪声的层数。0 关闭；不与噪声偏移同时启用。",
        ui_=ui("objective", order=131, advanced=True, show_when="model.family in ['anima', 'krea2', 'sdxl', 'flux2', 'flux3', 'moss_image']"),
    )
    multires_noise_discount: float = F(
        0.3, ge=0, le=1,
        help="每层低分辨率噪声的衰减系数，越小则后续层影响越弱。",
        ui_=ui("objective", order=132, advanced=True, show_when="model.family in ['anima', 'krea2', 'sdxl', 'flux2', 'flux3', 'moss_image'] && objective.multires_noise_iterations > 0"),
    )
    ip_noise_gamma: float = F(
        0.0,
        ge=0,
        help="给训练输入额外叠加噪声，训练目标仍使用原始噪声；默认 0 关闭。",
        ui_=ui("objective", order=120, advanced=True),
    )

    scale_v_pred_loss_like_noise_pred: bool = F(
        False,
        help="仅适用于 SDXL v 预测。按 SNR/(SNR+1) 缩放损失，使其对应 ε 预测的损失尺度；默认关闭。这是可选加权，不是启用 v 预测的必要条件，可与 Min-SNR 叠加。",
        ui_=ui("objective", order=130, advanced=True, show_when="model.prediction_type == 'v_prediction'"),
    )
    v_pred_like_loss: float = F(
        0.0,
        ge=0,
        allow_inf_nan=False,
        help="仅适用于 SDXL ε 预测，默认 0 关闭。额外加入按 v 预测尺度换算的损失；不能与 v 预测同时启用。系数越大，这部分损失的占比越高。",
        ui_=ui("objective", order=140, advanced=True, show_when="model.prediction_type == 'epsilon'"),
    )
    debiased_estimation_loss: bool = F(
        False,
        help="仅适用于 SDXL，默认关闭。ε 预测使用 1/√SNR，v 预测使用 1/(SNR+1) 对损失加权。可与 Min-SNR 叠加，会改变损失尺度，建议分别建立对照。",
        ui_=ui("objective", order=150, advanced=True),
    )
    infonoise_enabled: bool = F(
        False,
        help="根据主训练数据在不同噪声强度下的原始 MSE 调整时间步抽样，正则数据不更新统计。热身使用基础分布与均匀探索；自适应部分直接抽取实际时间步，不再次应用 shift。仅用于 Anima 的 MSE、无额外损失加权和噪声修饰的训练。",
        ui_=ui(
            "objective", advanced=True, order=160, control="switch",
            show_when="model.family == 'anima'",
        ),
    )
    infonoise_bins: int = F(
        16, ge=8, le=128,
        help="将有效时间步范围划分为多少个统计区间。区间更多能区分更细的噪声变化，也需要更多样本形成可靠统计。",
        ui_=ui("objective", advanced=True, order=161, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_warmup_steps: int = F(
        8, ge=0,
        help="自适应抽样前完成的优化器更新数，梯度累积中的前向批次不单独计步。填 0 跳过步数等待，仍需满足样本数和覆盖率。",
        ui_=ui("objective", advanced=True, order=162, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_refresh_every: int = F(
        4, ge=1,
        help="每完成多少次优化器更新重新计算抽样分布。间隔内继续使用当前分布；失败并跳过的更新不计入。",
        ui_=ui("objective", advanced=True, order=163, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_ema_decay: float = F(
        0.9, ge=0, lt=1, allow_inf_nan=False,
        help="区间误差统计保留旧值的比例。较大时变化更平缓，较小时更快跟随近期误差；填 0 只使用本次收到的区间统计。",
        ui_=ui("objective", advanced=True, order=164, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_exploration: float = F(
        0.1, gt=0, lt=1, allow_inf_nan=False,
        help="最终抽样中用于均匀探索有效时间步范围的比例。例如 0.1 表示始终留出 10% 的抽样覆盖低概率区间，其余分配给基础和自适应分布。",
        ui_=ui("objective", advanced=True, order=165, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_adaptive_mix: float = F(
        0.8, gt=0, le=1, allow_inf_nan=False,
        help="非探索部分中分配给自适应分布的最大比例，其余沿用基础分布。例如探索 0.1、此值 0.8 时，最终最多 72% 自适应、18% 基础、10% 均匀探索。填 1 仍保留均匀探索。",
        ui_=ui("objective", advanced=True, order=166, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_min_samples: int = F(
        32, ge=1,
        help="启用自适应抽样所需的有效主集样本数。正则图片、无有效遮罩区域、非有限误差和已丢弃更新中的样本不计入。",
        ui_=ui("objective", advanced=True, order=167, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_min_coverage: float = F(
        0.25, gt=0, le=1, allow_inf_nan=False,
        help="已有有效样本的统计区间占比达到此值后，才启用自适应抽样。例如 16 个区间、0.25 覆盖率需要至少 4 个区间收到样本。",
        ui_=ui("objective", advanced=True, order=168, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )
    infonoise_gate_sigma: float = F(
        0.15, gt=0, allow_inf_nan=False,
        help="抑制接近无噪声端的自适应密度。使用固定三次门函数；较大时抑制范围更宽，不改变基础分布和均匀探索。",
        ui_=ui("objective", advanced=True, order=169, show_when="model.family == 'anima' && objective.infonoise_enabled == true"),
    )

    @model_validator(mode="after")
    def _range(self) -> ObjectiveConfig:
        if self.t_min >= self.t_max:
            raise ValueError("objective.t_min must be < objective.t_max")
        return self


# --------------------------------------------------------------------------- optimizer / scheduler
class OptimizerConfig(_Strict):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)

    def __setattr__(self, name: str, value: Any) -> None:
        # Validate the complete candidate atomically. Assignment validation alone
        # overwrites values migrated by before validators and leaves failed after
        # validations on the object (e.g. conflicting PPSF toggles).
        if name in type(self).model_fields:
            candidate = type(self).model_validate({**self.model_dump(), name: value})
            object.__setattr__(self, "__dict__", candidate.__dict__.copy())
            object.__setattr__(self, "__pydantic_fields_set__", self.__pydantic_fields_set__ | {name})
        else:
            super().__setattr__(name, value)

    type: str = F(
        "adamw",
        help="优化器决定每一步怎样用梯度更新参数，默认 AdamW；不同优化器对学习率的要求和显存占用不同。",
        ui_={
            "x-ui": {
                **ui("optimizer", order=0, control="select")["x-ui"],
                "options": [
                    "adamw",
                    "adam",
                    "sgd",
                    "adamw8bit",
                    "lion",
                    "lion8bit",
                    "prodigy",
                    "prodigy_plus_sf",
                    "adafactor",
                    "came",
                    "adamw_sf",
                    "automagic",
                    "automagic3",
                    "muon",
                    "emosens",
                ],
            }
        },
    )
    lr: float = F(
        1e-4,
        gt=0,
        help="每次更新的基础学习率，默认 0.0001。全量微调需要单独设置，不能直接沿用适配器学习率。训练振荡或参数变化过快时可降低；换优化器时应按该优化器要求设置，不同算法的数值不能直接比较。目标层规则和分组倍率可覆盖它。",
        ui_=ui("optimizer", order=10),
    )
    weight_decay: float = F(
        0.01,
        ge=0,
        help="对适用参数的权重衰减强度，默认 0.01，0 表示关闭。LoKr 的 W1 与 DoRA 幅度参数在分组时不应用衰减。",
        ui_=ui("optimizer", order=20),
    )
    betas: tuple[float, float] = F(
        (0.9, 0.99),
        help="平滑更新所用的历史统计。普通 Adam/Prodigy 的 β1 平滑方向；Schedule-Free 的 β1 控制权重平均；β2 平滑梯度大小估计。通常保持当前优化器默认值，较大值反应更平缓。",
        ui_=ui(
            "optimizer",
            advanced=True,
            order=30,
            show_when="optimizer.type in ['adamw','adam','adamw8bit','lion','lion8bit','prodigy','prodigy_plus_sf','adamw_sf','came','muon','emosens']",
        ),
    )
    eps: float | None = F(
        1e-8,
        gt=0,
        help="防止梯度大小估计过小时除法不稳定，通常保留优化器默认值。PPSF 选择“Adam-atan2”会切换更新方式，此时不能同时启用 StableAdamW 或 FOCUS。",
        ui_=ui(
            "optimizer",
            advanced=True,
            order=40,
            show_when="optimizer.type in ['adamw','adam','adamw8bit','adamw_sf','prodigy','prodigy_plus_sf','automagic','automagic3','muon','emosens']",
        ),
    )
    args: dict[str, Any] = F(
        default_factory=dict,
        help="填写当前优化器尚无独立控件的参数；避免与已有控件或自动管理的参数重复。",
        ui_=ui("optimizer", order=50, advanced=True),
    )
    grad_clip_norm: float = F(
        1.0,
        ge=0,
        help="更新前将整体梯度范数限制到此值，默认 1，0 关闭；不是逐个参数的数值上限。频繁触发时可结合梯度曲线、学习率和数据检查原因。",
        ui_=ui("optimizer", advanced=True, order=60),
    )
    kahan: bool = F(
        False,
        help="为低精度训练参数保留 fp32 副本并补偿舍入误差，默认关闭；会增加内存。仅在确实用低精度适配器参数时考虑，不支持与 Schedule-Free 优化器组合。",
        ui_=ui("optimizer", advanced=True, order=70, control="switch"),
    )
    fused_backward: bool = F(
        False,
        help="反向即时更新尚不支持，请保持关闭。",
        ui_={"x-ui": {**ui("optimizer", order=80, control="switch", advanced=True)["x-ui"], "hidden": True}},
    )
    cpu_offload: bool = F(
        False,
        help="全量微调时在 CPU 保存 AdamW 状态并更新参数，降低显存占用，增加内存占用与每步传输时间。支持单卡及 DDP，不支持显存分片。",
        ui_=ui("optimizer", order=85, control="switch", advanced=True, show_when="training.mode == 'full' && optimizer.type == 'adamw'"),
    )
    exclude_bias_norm_from_weight_decay: bool = F(
        False,
        help="全量微调时不对偏置及归一化层参数施加权重衰减，其他参数使用上方的权重衰减。",
        ui_=ui("optimizer", order=86, control="switch", advanced=True, show_when="training.mode == 'full'"),
    )
    group_lr: dict[str, float] = F(
        default_factory=dict,
        help="按模块分组的学习率，如 {'llm_adapter': 5e-5, 'te': 2e-5}",
        ui_=ui("optimizer", advanced=True, order=90),
    )

    momentum: float = F(
        0.95, ge=0, lt=1,
        help="Muon 矩阵梯度的动量系数，默认 0.95；辅助 AdamW 使用 β1、β2。",
        ui_=ui("optimizer", advanced=True, order=92, show_when="optimizer.type == 'muon'"),
    )
    nesterov: bool = F(
        True,
        help="Muon 使用当前梯度与动量组合计算更新方向；关闭时只使用动量。",
        ui_=ui("optimizer", advanced=True, order=93, control="switch", show_when="optimizer.type == 'muon'"),
    )
    ns_steps: int = F(
        5, ge=1, le=10,
        help="Muon 的 Newton–Schulz 迭代次数，默认 5；范围 1 至 10。迭代用于近似正交化矩阵更新方向，会增加每步计算量。",
        ui_=ui("optimizer", advanced=True, order=94, show_when="optimizer.type == 'muon'"),
    )
    aux_lr_ratio: float = F(
        0.005, gt=0,
        help="辅助 AdamW 学习率相对各参数组学习率的倍率。自动配套倍率为 0.05，基础学习率为 0.002 时得到 0.0001；用于偏置、归一化、标量、嵌入、模型输入输出及非二维参数，并随同一调度器变化。",
        ui_=ui("optimizer", order=95, show_when="optimizer.type == 'muon'"),
    )

    d_coef: float = F(
        1.0,
        gt=0,
        help="自适应步长倍率。默认 1；放大或缩小优化器估计的步长，调大通常更新更强。基础学习率由优化器管理时，用它调整训练强度。",
        ui_=ui("optimizer", order=100, show_when="optimizer.type in ['prodigy','prodigy_plus_sf']"),
    )

    d0: float = F(
        1e-6,
        gt=0,
        help="自动估计步长的起始值，默认 0.000001。仅影响估计起点；通常保留默认，与训练中实时估计的 D 值不同。",
        ui_=ui("optimizer", advanced=True, order=110, show_when="optimizer.type in ['prodigy','prodigy_plus_sf']"),
    )

    beta3: float | None = F(
        None,
        ge=0,
        lt=1,
        help="步长估计所用的历史平滑系数。留空时取 β2 的平方根；通常保留自动值。",
        ui_=ui("optimizer", advanced=True, order=120, show_when="optimizer.type in ['prodigy','prodigy_plus_sf']"),
    )

    use_bias_correction: bool = F(
        False,
        help="Prodigy 修正训练初期的统计偏差；PPSF 使用 RAdam 式修正与自动预热。默认关闭，开启会改变早期更新曲线。",
        ui_=ui(
            "optimizer",
            advanced=True,
            order=130,
            control="switch",
            show_when="optimizer.type in ['prodigy','prodigy_plus_sf']",
        ),
    )

    safeguard_warmup: bool = F(
        False,
        help="估计步长时排除学习率预热的影响，默认关闭；使用外部预热时可启用。",
        ui_=ui("optimizer", advanced=True, order=140, control="switch", show_when="optimizer.type == 'prodigy'"),
    )

    growth_rate: float | None = F(
        None,
        ge=1,
        help="限制 D 估计每一步最多增长的倍率；留空时不设上限。1.02 表示相对上一步最多增加约 2%，通常保留不限。",
        ui_=ui("optimizer", advanced=True, order=150, show_when="optimizer.type == 'prodigy'"),
    )

    slice_p: int = F(
        1,
        ge=1,
        help="步长估计每隔几个元素取样。默认 1 使用全部元素；更大值减少估计状态占用，也会降低估计精细度。",
        ui_=ui("optimizer", advanced=True, order=160, show_when="optimizer.type == 'prodigy'"),
    )

    decouple: bool = F(
        True,
        help="将权重衰减与梯度更新分开，默认开启；关闭时衰减项会加入梯度。",
        ui_=ui("optimizer", advanced=True, order=170, control="switch", show_when="optimizer.type == 'prodigy' && optimizer.weight_decay > 0"),
    )

    prodigy_steps: int = F(
        0,
        ge=0,
        help="持续自动估计步长的优化器更新次数。0 表示全程估计；正数表示到达该步数后冻结估计，继续训练。",
        ui_=ui("optimizer", advanced=True, order=180, show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    d_limiter: bool = F(
        True,
        help="限制步长估计突然增大，默认开启。启用 SPEED 时由 SPEED 自己的估计方式接管。",
        ui_=ui("optimizer", advanced=True, order=190, control="switch", show_when="optimizer.type == 'prodigy_plus_sf' && optimizer.use_speed == false"),
    )

    schedulefree_c: float = F(
        0.0,
        ge=0,
        help="控制 Schedule-Free 权重平均的速度。0 使用默认平均方式；通常保留 0，仅在需要改变平均轨迹时调整。",
        ui_=ui("optimizer", advanced=True, order=200, show_when="optimizer.type == 'prodigy_plus_sf' && optimizer.use_schedulefree == true"),
    )

    split_groups: bool = F(
        True,
        help="开启：每个参数组分别估计自适应步长。\n关闭：所有参数组共享一个自适应步长估计。\n不同训练组件、学习率或权重衰减设置会形成不同参数组。",
        ui_=ui("optimizer", advanced=True, order=210, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    split_groups_mean: bool = F(
        False,
        help="开启：取各组步长估计的调和平均值作为共同基础步长，再应用各组的学习率。\n关闭：各组使用各自的步长估计。",
        ui_=ui("optimizer", advanced=True, order=220, control="switch", show_when="optimizer.type == 'prodigy_plus_sf' && optimizer.split_groups == true"),
    )

    factored: bool = F(
        True,
        help="将适合的梯度统计矩阵分解存储，默认开启以减少优化器状态占用；关闭会保存完整统计。",
        ui_=ui("optimizer", advanced=True, order=230, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    factored_fp32: bool = F(
        True,
        help="使用 FP32 保存分解统计，默认开启以减少舍入误差；仅在分解统计开启时生效。",
        ui_=ui("optimizer", advanced=True, order=240, control="switch", show_when="optimizer.type == 'prodigy_plus_sf' && optimizer.factored == true"),
    )

    use_stableadamw: bool = F(
        True,
        help="使用 StableAdamW 的更新归一化，默认开启以约束异常更新；不能与 Adam-atan2（在 EPS 输入处选择）组合。",
        ui_=ui("optimizer", advanced=True, order=250, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    stochastic_rounding: bool = F(
        True,
        help="对低精度参数写回使用随机舍入，默认开启，降低小更新被截断的偏差；不影响 FP32 参数。",
        ui_=ui("optimizer", advanced=True, order=260, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    weight_decay_by_lr: bool = F(
        True,
        help="将权重衰减随当前有效学习率一起缩放，默认开启；关闭会使用另一种衰减尺度。",
        ui_=ui("optimizer", advanced=True, order=270, control="switch", show_when="optimizer.type == 'prodigy_plus_sf' && optimizer.weight_decay > 0"),
    )

    use_schedulefree: bool = F(
        True,
        help="启用免调度权重平均，默认开启，无需外部学习率曲线。关闭后按普通训练方式使用学习率调度。",
        ui_=ui("optimizer", advanced=True, order=280, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    use_speed: bool = F(
        False,
        help="切换为 SPEED 步长估计，默认关闭；启用后忽略 D 增长限制，估计轨迹会改变。",
        ui_=ui("optimizer", advanced=True, order=290, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    use_cautious: bool = F(
        False,
        help="只保留与当前梯度方向一致的更新，默认关闭；不能与 Grams 同时启用。",
        ui_=ui("optimizer", advanced=True, order=300, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    use_grams: bool = F(
        False,
        help="按当前梯度重新确定更新方向，默认关闭；不能与 Cautious 同时启用。",
        ui_=ui("optimizer", advanced=True, order=310, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    use_adopt: bool = F(
        False,
        help="切换梯度归一化顺序并加入 ADOPT 的限制，默认关闭；会改变早期更新方式。",
        ui_=ui("optimizer", advanced=True, order=320, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    use_orthograd: bool = F(
        False,
        help="移除梯度中与权重方向平行的分量，默认关闭；用于对比不同更新方向。",
        ui_=ui("optimizer", advanced=True, order=330, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    use_focus: bool = F(
        False,
        help="改用 FOCUS 更新方式，默认关闭；不能与分解统计或 Adam-atan2 同时使用。",
        ui_=ui("optimizer", advanced=True, order=340, control="switch", show_when="optimizer.type == 'prodigy_plus_sf'"),
    )

    beta2: float = F(
        0.999,
        ge=0,
        lt=1,
        help="平滑梯度大小估计，默认 0.999。数值越大，越看重较长的历史，对变化反应更慢。",
        ui_=ui("optimizer", advanced=True, order=350, show_when="optimizer.type in ['automagic','automagic3']"),
    )

    min_lr: float = F(
        1e-7,
        gt=0,
        help="自适应学习率能降到的最小值。",
        ui_=ui("optimizer", advanced=True, order=360, show_when="optimizer.type in ['automagic','automagic3']"),
    )

    max_lr: float = F(
        1e-3,
        gt=0,
        help="自适应学习率能升到的最大值。",
        ui_=ui("optimizer", advanced=True, order=370, show_when="optimizer.type in ['automagic','automagic3']"),
    )

    lr_bump: float = F(
        1e-6,
        gt=0,
        help="逐元素学习率每次调整的增量，默认 0.000001。较大值会更快调整，也可能使步长变化更明显。",
        ui_=ui("optimizer", advanced=True, order=380, show_when="optimizer.type == 'automagic'"),
    )

    clip_threshold: float = F(
        1.0,
        gt=0,
        help="Automagic 内部更新归一化阈值，默认 1；与训练器的全局梯度裁剪不同。",
        ui_=ui("optimizer", advanced=True, order=390, show_when="optimizer.type in ['automagic','automagic3']"),
    )

    polarity_history: int = F(
        8, ge=2, le=64,
        help="每个参数记录最近多少次更新方向。窗口填满后参与本组投票，调整下一步学习率。较长的窗口反应更慢，占用更多显存。",
        ui_=ui("optimizer", advanced=True, order=395, show_when="optimizer.type == 'automagic3'"),
    )

    stopcoef: float = F(
        0.04, ge=0, allow_inf_nan=False,
        help="EmoSens 稳定状态提示的损失阈值，默认 0.04；同时满足内部状态条件时提示，不会自动结束训练。",
        ui_=ui("optimizer", advanced=True, order=400, show_when="optimizer.type == 'emosens'"),
    )
    use_shadow: bool = F(
        False, help="启用 EmoSens 影子权重混合，默认关闭；额外保存一份 FP32 权重，并在损失变化满足条件时参与更新。",
        ui_=ui("optimizer", advanced=True, order=410, control="switch", show_when="optimizer.type == 'emosens'"),
    )
    notify: bool = F(
        True, help="EmoSens 达到稳定状态提示条件时写入日志，默认开启；关闭不改变参数更新。",
        ui_=ui("optimizer", advanced=True, order=420, control="switch", show_when="optimizer.type == 'emosens'"),
    )

    @field_validator("fused_backward")
    @classmethod
    def _fused_backward_supported(cls, value: bool) -> bool:
        if value:
            raise ValueError("fused_backward is not implemented; use false for normal optimizer steps")
        return value

    @field_validator("lr")
    @classmethod
    def _managed_lr(cls, value: float, info: ValidationInfo) -> float:
        return optimizer_policy(info.data.get("type", "adamw")).get("fixed", {}).get("optimizer.lr", value)

    @model_validator(mode="before")
    @classmethod
    def _canonical_optimizer(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        key = optimizer_key(str(data.get("type", "adamw")))
        known = {
            "adamw",
            "adam",
            "sgd",
            "adamw8bit",
            "lion",
            "lion8bit",
            "prodigy",
            "prodigy_plus_sf",
            "adafactor",
            "came",
            "adamw_sf",
            "automagic",
            "automagic3",
            "muon",
            "emosens",
        }
        if key in known:
            data["type"] = key
        raw_args = data.get("args", {})
        if not isinstance(raw_args, dict):
            raise ValueError("optimizer.args must be an object of named optimizer parameters")
        args = dict(raw_args)
        policy = optimizer_policy(key, use_schedulefree=data.get("use_schedulefree", True))
        fixed_lr = policy.get("fixed", {}).get("optimizer.lr")
        if fixed_lr is not None and "lr" in args and args["lr"] != fixed_lr:
            raise ValueError(
                "optimizer.args.lr cannot override the automatically managed learning rate; use D Coef or Automagic bounds"
            )
        if args.get("fused_back_pass"):
            raise ValueError("optimizer.args.fused_back_pass is not implemented; use normal optimizer steps")
        args.pop("fused_back_pass", None)
        if key == "automagic3" and args.get("fused") is False:
            args.pop("fused")
        migrated = ({"lr", "weight_decay"} if key in known else set()) | set(optimizer_specific_fields(key))
        if key in {
            "adamw",
            "adam",
            "adamw8bit",
            "lion",
            "lion8bit",
            "prodigy",
            "prodigy_plus_sf",
            "adamw_sf",
            "came",
            "muon",
            "emosens",
        }:
            migrated.add("betas")
        if key in {"adamw", "adam", "adamw8bit", "adamw_sf", "prodigy", "prodigy_plus_sf", "automagic", "automagic3", "muon", "emosens"}:
            migrated.add("eps")
        for name in migrated & args.keys():
            legacy = args.pop(name)
            current = data.get(name)
            default = cls.model_fields[name].default
            if name == "betas":
                if not isinstance(legacy, (tuple, list)):
                    raise ValueError("optimizer.args.betas must contain two numeric values")
                legacy = tuple(legacy)
                current = tuple(current) if isinstance(current, (tuple, list)) else current
            if name == "growth_rate" and legacy == math.inf:
                legacy = None
            if name in data and current != default and current != legacy:
                raise ValueError(
                    f"optimizer.{name} conflicts with optimizer.args.{name}; keep one value in the dedicated field"
                )
            data[name] = legacy
        data["args"] = args
        policy = optimizer_policy(key, use_schedulefree=data.get("use_schedulefree", True))
        # Saved Muon configs with an explicit LR used 0.005 when the ratio was omitted.
        # Check after migrating args so legacy LR fields keep the same behavior.
        muon_explicit_lr = key == "muon" and "lr" in data
        for path, default in policy.get("defaults", {}).items():
            if muon_explicit_lr and path == "optimizer.aux_lr_ratio":
                continue
            if path.startswith("optimizer."):
                data.setdefault(path.split(".")[1], default)
        for path, fixed in policy.get("fixed", {}).items():
            if path == "optimizer.lr":
                original_lr = data.get("lr", fixed)
                try:
                    valid_lr = math.isfinite(float(original_lr)) and float(original_lr) > 0
                except (ValueError, TypeError):
                    valid_lr = False
                if not valid_lr:
                    raise ValueError("optimizer.lr must be finite and positive")
                data["lr"] = fixed
        return data

    @model_validator(mode="after")
    def _optimizer_combinations(self) -> OptimizerConfig:
        key = optimizer_key(self.type)
        if key == "automagic3":
            if self.kahan or self.cpu_offload:
                raise ValueError("Automagic v3 requires Kahan and CPU optimizer offload to be disabled")
            if self.args:
                raise ValueError("Automagic v3 uses a normal optimizer step and its dedicated configuration fields")
            if self.min_lr > self.max_lr:
                raise ValueError("Automagic v3 requires min_lr <= max_lr")
        if key == "emosens":
            if self.kahan or self.cpu_offload:
                raise ValueError("EmoSens uses FP32 optimizer state; disable Kahan and optimizer CPU offload")
            if self.args:
                raise ValueError("EmoSens does not support extra optimizer.args: " + ", ".join(sorted(self.args)))
        if key == "muon":
            if self.kahan:
                raise ValueError("Muon preserves low-precision updates with FP32 master weights; disable Kahan")
            if self.cpu_offload:
                raise ValueError("Muon does not support optimizer CPU offload")
            if self.args:
                raise ValueError("Muon does not support extra optimizer.args: " + ", ".join(sorted(self.args)))
        if any(not 0 <= beta < 1 for beta in self.betas):
            raise ValueError("optimizer.betas must be within [0, 1)")
        if key in {"prodigy_plus_sf", "adamw_sf"} and self.use_schedulefree and self.betas[0] == 0:
            raise ValueError("Schedule-Free weight averaging requires beta1 > 0")
        if self.kahan and (key in {"prodigy_plus_sf", "adamw_sf", "automagic"} or "schedulefree" in key):
            raise ValueError("kahan cannot be combined with a schedule-free or Automagic optimizer")
        if key in {"prodigy", "prodigy_plus_sf", "automagic", "emosens"} and self.group_lr:
            raise ValueError("optimizer.group_lr is managed automatically; clear manual group learning rates")
        if key != "prodigy_plus_sf" and self.eps is None:
            raise ValueError("optimizer.eps may be null only for PPSF Adam-atan2")
        if key == "prodigy_plus_sf":
            if self.use_cautious and self.use_grams:
                raise ValueError("PPSF Cautious and Grams cannot both be enabled")
            if self.use_focus and (self.factored or self.eps is None):
                raise ValueError("PPSF FOCUS requires factored=false and a non-null eps")
            if self.eps is None and self.use_stableadamw:
                raise ValueError("PPSF Adam-atan2 (eps=null) requires use_stableadamw=false")
        if key == "automagic" and not self.min_lr <= self.lr <= self.max_lr:
            raise ValueError(
                "Automagic bounds must contain its initial learning rate (min_lr <= 0.000001 <= max_lr)"
            )
        return self


class SchedulerConfig(_Strict):
    type: Literal[
        "constant", "linear", "cosine", "cosine_restarts", "polynomial", "warmup_stable_decay", "rex"
    ] = F(
        "cosine",
        help="学习率随训练步数变化的曲线，默认 cosine 逐渐衰减；constant 保持不变。请按优化器要求选择。",
        ui_=ui("scheduler", order=0, control="select"),
    )
    warmup_steps: float = F(
        0,
        ge=0,
        help="开头逐步提高学习率的时长，默认 0 不预热；0 到 1 之间表示总优化步数比例，例如 0.05 为 5%，≥1 表示步数。可用于观察和缓和起始更新。",
        ui_=ui("scheduler", order=10),
    )
    min_lr_ratio: float = F(
        0.0,
        ge=0,
        le=1,
        help="衰减下限相对基础学习率的倍率，默认 0；0.1 表示最低为基础值的 10%。constant 不使用此下限，周期重启会重新提高学习率。",
        ui_=ui("scheduler", advanced=True, order=20, show_when="scheduler.type != 'constant'"),
    )
    num_cycles: int = F(
        1,
        ge=1,
        help="cosine_restarts 的周期数，默认 1；每个周期会先降低再恢复学习率。",
        ui_=ui("scheduler", advanced=True, order=30, show_when="scheduler.type == 'cosine_restarts'"),
    )
    power: float = F(
        1.0,
        gt=0,
        help="多项式衰减的幂，默认 1 为线性衰减；更大值会更早降低学习率。仅 polynomial 使用，通常先保留默认。",
        ui_=ui("scheduler", advanced=True, order=40, show_when="scheduler.type == 'polynomial'"),
    )
    decay_steps: float | None = F(
        None,
        help="预热—稳定—衰减调度最后的衰减时长，留空为总步数的约 10%；0 到 1 之间表示比例，≥1 表示步数。仅 warmup_stable_decay 使用。",
        ui_=ui("scheduler", advanced=True, order=50, show_when="scheduler.type == 'warmup_stable_decay'"),
    )


# --------------------------------------------------------------------------- memory
class MemoryConfig(_Strict):
    base_precision: Literal["auto", "bf16", "fp16", "fp32", "fp8_e4m3", "fp8_e5m2"] = F(
        "auto",
        help="实验选项，仅转换适配器覆盖的、尚未量化的冻结线性层。auto 保留加载精度；降低精度可能减少显存，也可能影响训练质量。适配器参数精度单独设置。FP8 在启动时按逐张量缩放量化，已有 FP8 文件需模型加载器支持。全量微调仅接受 auto 或 fp32。",
        ui_=ui("memory", order=0, control="select", advanced=True),
    )
    blocks_to_swap: int = F(
        0,
        ge=0,
        help="把多少个模型块的冻结权重暂放 CPU、在执行前移回设备，默认 0 不换出。提高可减少设备驻留权重，但增加内存占用和传输等待；不能超过模型实际块数，不能与 compile 同用。",
        ui_=ui("memory", order=10),
    )
    activation_checkpointing: Literal["none", "block", "unsloth"] = F(
        "none",
        help="减少反向前保存的中间激活，默认关闭，全程保留；开启后在反向时逐块重算，开启并卸载到内存还把块输入暂存到内存。会增加重算或传输工作，显存不足时再按模型支持情况选择。DDP 和 FSDP 可选关闭或开启，不支持开启并卸载到内存。",
        ui_=ui("memory", order=20, control="select"),
    )
    vae_attention_chunking: bool = F(
        False,
        help="默认关闭。Anima / Krea 2 的图片 VAE 在 HIP 环境无可用融合注意力后端时，开启后将数学注意力按最多 2048 个查询分块，保留完整键和值，减少临时显存；实际速度取决于设备和图片尺寸。可用的融合后端仍优先使用，不改变主模型注意力。",
        ui_=ui(
            "memory", order=25, control="switch", advanced=True,
            show_when='model.family == "anima" || model.family == "krea2"',
        ),
    )
    no_half_vae: bool = F(
        False,
        help="强制 VAE 使用 FP32 编码和解码图像，能减少低精度计算引起的数值异常，但会增加显存占用，并可能降低速度。默认关闭。",
        ui_=ui("memory", order=26, control="switch", advanced=True, show_when="model.family in ['anima', 'krea2']"),
    )
    vae_tiling: bool = F(
        False,
        help="将图像按 512 像素分块进行 VAE 编码和解码，相邻块重叠 128 像素，可减少显存占用，但可能增加耗时。默认关闭。",
        ui_=ui("memory", order=27, control="switch", advanced=True, show_when="model.family in ['anima', 'krea2', 'flux3', 'moss_image']"),
    )
    cache_encode_tiled: bool = F(
        False,
        help="仅在创建图像缓存时，对面积超过 2048×2048 像素的图片按 1024 像素分块编码，相邻块重叠 128 像素。小图沿用 VAE 分块设置，不影响预览解码。默认关闭。",
        ui_=ui("memory", order=28, control="switch", advanced=True, show_when="model.family in ['anima', 'krea2', 'flux3', 'moss_image'] && dataset.cache_latents == true"),
    )
    vae_encode_batch_size: int = F(
        1,
        ge=1,
        le=64,
        help="每次 VAE 编码的图片数，默认 1，即每次编码一张完整图片；与训练批量分开。训练前缓存图像和关闭缓存时的每批编码都按它分次进行。调大可能略快，但编码时的显存占用随之增加。",
        ui_=ui("memory", order=24),
    )
    offload_text_encoder: bool = F(
        False,
        help="在线编码标签时，在每次编码后把文本编码器移到 CPU，默认关闭；可减少驻留显存但增加传输。cached 文本模式已预编码并卸载编码器，无需依靠此开关。",
        ui_=ui("memory", order=30, control="switch", advanced=True),
    )
    compile: bool = F(
        False,
        help="使用 torch.compile 编译模型块，默认关闭；首次启动需编译。仅支持 CUDA，不能与块换出同时使用。",
        ui_=ui("memory", order=40, control="switch", advanced=True),
    )
    allow_tf32: bool = F(
        True,
        help="允许支持 TF32 的 NVIDIA GPU 使用 TF32 矩阵乘法；需要更严格的数值精度时可关闭。CPU/MPS 不适用。",
        ui_=ui("memory", order=50, control="switch", advanced=True),
    )


# --------------------------------------------------------------------------- loop
class LoopConfig(_Strict):
    gpu_count: int = F(
        1,
        ge=1,
        le=64,
        help="本次任务同时使用的 GPU 数量，默认 1。多卡时可选择数据并行或显存分片；数据并行每卡保留完整模型，显存分片将模型和训练状态分配到不同卡。批量大小按每卡计算，全局有效批量为每卡批量 × 卡数 × 梯度累积。",
        ui_=ui("loop", order=15),
    )
    distributed_strategy: Literal["ddp", "fsdp"] = F(
        "ddp",
        help="数据并行（DDP）：每张卡保留完整模型，并行处理不同数据，通常比单卡每秒处理更多图片；每卡仍需容纳完整模型，加速幅度取决于卡间通信和负载。显存分片（FSDP）：同样并行处理数据，将参数、梯度和优化器状态分摊到多卡以节省显存。相比 DDP 增加参数通信，同等卡数和批量下通常更慢，具体取决于模型和卡间带宽；显存够用时优先选 DDP。需要至少两张 Linux CUDA/DTK 显卡，并冻结文本编码器。",
        ui_=ui(
            "loop",
            order=16,
            control="select",
            show_when='loop.gpu_count > 1 || loop.distributed_strategy == "fsdp"',
        ),
    )
    max_steps: int | None = F(
        None,
        ge=1,
        help="最多执行多少次优化器更新，默认留空；它不是图片数或采样步数。与轮数至少设置一个，同时设置时先到者结束。需要固定更新预算时填写。",
        ui_=ui("loop", order=0),
    )
    epochs: int | None = F(
        10,
        ge=1,
        help="遍历展开后训练项的次数，默认 10；repeats 和多分辨率都已计入每轮训练项。留空时必须设置最大步数，先通过数据计划确认实际更新总数。",
        ui_=ui("loop", order=10),
    )
    grad_accum: int = F(
        1,
        ge=1,
        help="累计多少个批次再更新一次参数，默认 1；可增加一次更新覆盖的图片数，而不同时放入更大的批次。尾批会按实际累积量处理，不能简单把每步都视为固定图片数。",
        ui_=ui("loop", order=20),
    )
    mixed_precision: Literal["bf16", "fp16", "no"] = F(
        "bf16",
        help="CUDA/DTK 训练的自动混合精度，默认 BF16；FP16 需设备和模型支持。关闭只停用自动混合精度，不改变权重本身精度。CPU/MPS 不使用自动混合精度；可复现训练以参数检查显示的有效设置为准。",
        ui_=ui("loop", order=30, control="select"),
    )
    seed: int = F(
        -1,
        ge=-1,
        help="控制训练中的数据顺序和噪声。-1 表示随机。",
        ui_=ui("loop", advanced=True, order=40),
    )
    deterministic: bool = F(
        False,
        help="默认关闭。开启后在相同设备、软件版本、数据和设置下更稳定地复现训练，可能增加显存和耗时。实际精度与注意力后端会在参数检查中显示；严格续训需保持原设置与环境，不支持的算子会停止并提示。",
        ui_=ui("loop", order=45, control="switch", advanced=True),
    )
    ema: bool = F(
        False,
        help="在 CPU 维护适配器权重的指数移动平均，默认关闭；开启后额外保存 EMA 权重用于对比，会增加内存和文件占用。当前训练预览仍使用当时的普通权重。",
        ui_=ui("loop", order=50, control="switch", advanced=True),
    )
    ema_decay: float = F(
        0.999,
        gt=0,
        lt=1,
        help="EMA 对历史权重的保留比例，默认 0.999；越接近 1，平均权重变化越慢。",
        ui_=ui("loop", order=60, advanced=True, show_when="loop.ema == true"),
    )
    nan_skip_limit: int = F(
        50,
        ge=1,
        help="连续出现 NaN/Inf 损失或梯度时，最多跳过的步数，默认 50；达到后停止。请检查数据、精度和学习率。",
        ui_=ui("loop", order=70, advanced=True),
    )
    log_every: int = F(
        1,
        ge=1,
        help="每多少次优化更新记录一条训练指标，默认 1 每步记录。增大会减少曲线点数和日志量，不改变实际更新次数；细查训练过程时保持 1。",
        ui_=ui("loop", order=80, advanced=True),
    )

    @model_validator(mode="after")
    def _stop(self) -> LoopConfig:
        if self.max_steps is None and self.epochs is None:
            raise ValueError("loop.max_steps or loop.epochs must be set")
        return self


# --------------------------------------------------------------------------- checkpoint
class CheckpointConfig(_IntervalConfig):
    _interval_section = "checkpoint"

    output_dir: str = F("outputs/run", help="输出目录", ui_={"x-ui": {"hidden": True}})
    name: str = F(
        "lora",
        min_length=1,
        max_length=150,
        pattern=r'^[^/\\:*?"<>|\x00-\x1f\x7f]+$',
        help="产物文件名前缀，不含目录或路径分隔符。默认 lora 在项目任务入队时自动按项目显示名和版本生成；非默认自定义名称保留。独立 CLI 仍按此名称保存。",
        ui_=ui("checkpoint", order=10, advanced=True),
    )
    save_every_steps_enabled: bool = F(False, ui_={"x-ui": {"hidden": True}})
    save_every_steps: int = F(
        100,
        ge=1,
        help="每多少次优化更新导出权重，默认关闭按步保存。适合较长任务保留中间结果；权重文件不含优化器与随机状态。",
        ui_=ui("checkpoint", order=20),
    )
    save_every_epochs_enabled: bool = F(True, ui_={"x-ui": {"hidden": True}})
    save_every_epochs: int = F(
        1,
        ge=1,
        help="每多少轮导出权重，默认每轮保存；清空输入后不按轮保存。与按步保存分别生效，可能在同一步产生不同标签的文件。",
        ui_=ui("checkpoint", order=30),
    )
    state_dir: str | None = F(
        None,
        help="完整恢复点的保存目录，留空使用训练器默认位置；独立 CLI 留空时随训练产物保存。",
        ui_={"x-ui": {"hidden": True}},
    )
    save_state_every_steps_enabled: bool = F(True, ui_={"x-ui": {"hidden": True}})
    save_state_every_steps: int = F(
        100,
        ge=1,
        help="每 N 个参数更新步保存完整恢复点，默认 100。界面可切换为按 Epoch（轮）保存，或关闭定期保存开关。暂停时仍会另存恢复点。异常退出后只能恢复到最近一次成功保存的位置。",
        ui_=ui("checkpoint", order=40),
    )
    save_state_every_epochs_enabled: bool = F(False, ui_={"x-ui": {"hidden": True}})
    save_state_every_epochs: int = F(
        1,
        ge=1,
        help="每完成 N 轮保存完整恢复点，默认关闭。按步和按轮的触发器独立；轮中达到最大步数时，不算完成一轮。暂停时仍会另存恢复点。",
        ui_=ui("checkpoint", order=45),
    )
    keep_last_n: int | None = F(
        None,
        ge=1,
        help="仅保留最近 N 组按步保存的权重（普通/EMA 成组；轮次与最终产物保留）",
        ui_=ui("checkpoint", order=50, advanced=True),
    )
    save_dtype: DType = F(
        "bf16",
        help="导出权重文件的精度，包含 DoRA 幅度，默认 bf16；缩放用的 alpha 标量保留 fp32。不会改变训练参数、完整恢复状态或外部工具的融合精度。选择 fp32 会增大文件，减少导出舍入。",
        ui_=ui("checkpoint", order=60, control="select", advanced=True),
    )
    save_training_metadata: bool = F(
        False,
        help=(
            "在导出权重中保存训练参数及下方填写的模型信息。关闭时仅保留模型识别和恢复所需信息。"
        ),
        ui_=ui("checkpoint", advanced=True, order=65, control="switch"),
    )
    metadata_title: str = F(
        "", help="模型显示标题，留空使用产物文件名前缀。",
        ui_=ui("checkpoint", advanced=True, order=66, show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_author: str = F(
        "", help="模型作者或组织名称，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=67, show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_description: str = F(
        "", help="模型用途或说明，支持多行，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=68, control="textarea", show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_license: str = F(
        "", help="模型许可证名称或链接，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=69, show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_merged_from: str = F(
        "", help="模型合并来源，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=70, show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_tags: str = F(
        "", help="模型标签，多个标签用英文逗号分隔，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=71, show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_usage_hint: str = F(
        "", help="模型使用建议，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=72, control="textarea", show_when="checkpoint.save_training_metadata == true"),
    )
    metadata_trigger_phrase: str = F(
        "", help="使用模型时的触发词或短语，留空不写入。",
        ui_=ui("checkpoint", advanced=True, order=73, show_when="checkpoint.save_training_metadata == true"),
    )
    save_on_finish: bool = F(
        True, help="结束时保存最终权重", ui_=ui("checkpoint", advanced=True, order=75, control="switch")
    )
    resume: str | None = F(
        None,
        help="从完整 state 目录恢复训练，默认留空从头开始；会校验数据和模型身份。只有 .safetensors 权重时应使用适配器热启动，无法据此恢复优化器和数据进度。",
        ui_=ui("checkpoint", order=80, control="path", advanced=True),
    )

    @field_validator("name")
    @classmethod
    def _filename_prefix(cls, value: str) -> str:
        if not value.strip() or value.endswith((".", " ")) or PureWindowsPath(value).is_reserved():
            raise ValueError(
                "checkpoint.name must be a filename prefix; trailing dots/spaces and Windows device names are not allowed"
            )
        return value


# --------------------------------------------------------------------------- sampling / validation / logging
MAX_SIDE = 8192  # pixels; also the ceiling for dataset resolutions


class SamplePrompt(_Strict):
    prompt: str
    reference_images: list[str] = F(default_factory=list, max_length=1, help="原生编辑预览使用的参考图片。")
    negative: str = ""
    seed: int | None = F(-1, ge=-1, help="单条提示词的预览种子。-1 表示随机。")
    width: int | None = F(None, ge=32, le=MAX_SIDE)
    height: int | None = F(None, ge=32, le=MAX_SIDE)
    steps: int | None = F(None, ge=1, le=1000)
    cfg: float | None = F(None, ge=0, allow_inf_nan=False)


class SamplingConfig(_IntervalConfig):
    _interval_section = "sampling"

    guidance: float | None = F(
        None,
        ge=0,
        le=30,
        help="FLUX 模型内部的预览引导强度；留空使用对应模型默认值。这项不参与训练步的加噪或损失。",
        ui_=ui("sampling", order=95, show_when="sampling.enabled == true && model.family == 'flux'"),
    )
    output_dir: str | None = F(
        None,
        help="训练预览图的保存目录，留空使用训练器默认位置。",
        ui_={"x-ui": {"hidden": True}},
    )
    enabled: bool = F(
        False,
        help="按下面的时机生成训练预览图，默认关闭；开启后至少填写一条提示词或提示词文件。预览会占用生成时间，不参与梯度更新。",
        ui_=ui("sampling", order=0, control="switch"),
    )
    every_steps_enabled: bool = F(False, ui_={"x-ui": {"hidden": True}})
    every_steps: int = F(
        100,
        ge=1,
        help="每多少次优化更新生成预览，默认关闭按步触发。设置较大间隔可减少频繁生成；不影响训练最大步数。",
        ui_=ui("sampling", order=10, show_when="sampling.enabled == true"),
    )
    every_epochs_enabled: bool = F(True, ui_={"x-ui": {"hidden": True}})
    every_epochs: int = F(
        1,
        ge=1,
        help="每多少轮生成预览，默认每轮一次；清空输入后不按轮触发。它与按步触发独立，同时到期会各生成一组。",
        ui_=ui("sampling", order=20, show_when="sampling.enabled == true"),
    )
    at_start: bool = F(
        False,
        help="默认关闭；开启后在首次训练更新前生成基线图，便于与后续结果对比。从已完成该阶段的完整状态恢复时不会重复生成。",
        ui_=ui("sampling", advanced=True, order=30, control="switch", show_when="sampling.enabled == true"),
    )
    prompts: list[SamplePrompt] = F(
        default_factory=list,
        help="每条提示词可单独设置种子、尺寸、步数和 CFG，留空时沿用下方设置。",
        ui_=ui("sampling", order=40, control="prompts", show_when="sampling.enabled == true"),
    )
    prompts_file: str | None = F(
        None,
        help="额外提示词文件：TXT 每行一条，TOML 可携带逐条参数。MOSS-Image 也可读取单份 MOSS Layout 或 GBC JSON，沿用所选结构标签用法。文件内容追加到上方列表，留空只使用列表。",
        ui_=ui("sampling", advanced=True, order=50, control="path", show_when="sampling.enabled == true"),
    )
    steps: int | None = F(
        None,
        ge=1,
        le=1000,
        help="生成预览图的步数，留空使用模型默认（Anima 25、Krea 2 为 28）。步数越多通常耗时越长；单条提示词设置优先。",
        ui_=ui("sampling", order=60, show_when="sampling.enabled == true"),
    )
    cfg: float | None = F(
        None,
        ge=0,
        allow_inf_nan=False,
        help="提示词引导强度，留空使用模型默认（Anima 4、Krea 2 为 5.5）。1 只用正向条件，0 使用负向/空条件；提高会放大正负条件的差异。单条提示词设置优先。",
        ui_=ui("sampling", order=70, show_when="sampling.enabled == true"),
    )
    shift: float | None = F(
        None,
        gt=0,
        allow_inf_nan=False,
        help="调整预览积分时间步的噪声分布，留空使用模型族默认（Anima 为 3，Krea 2 按图像 token 数计算）。1 不偏移，更大值偏向高噪声时间段；不同于训练分布里的 shift。",
        ui_=ui("sampling", advanced=True, order=80, show_when="sampling.enabled == true"),
    )
    width: int = F(
        1024,
        ge=32,
        le=MAX_SIDE,
        help="默认预览宽度，1024 像素；实际会向下对齐到模型要求的倍数。与训练图分辨率独立，增大会增加生成内存和计算需求，单条提示词可覆盖。",
        ui_=ui("sampling", order=90, show_when="sampling.enabled == true"),
    )
    height: int = F(
        1024,
        ge=32,
        le=MAX_SIDE,
        help="默认预览高度，1024 像素；实际会向下对齐到模型要求的倍数。可配合宽度比较横图或竖图，单条提示词可覆盖。",
        ui_=ui("sampling", order=100, show_when="sampling.enabled == true"),
    )
    seed: int = F(
        -1,
        ge=-1,
        help="控制预览图的初始噪声。-1 表示随机。",
        ui_=ui("sampling", advanced=True, order=110, show_when="sampling.enabled == true"),
    )
    noise: Literal["comfyui", "a1111"] = F(
        "comfyui",
        help=(
            "ComfyUI 使用对应的导出适配器融合规则，并在 CPU 上生成初始噪声；"
            "A1111 使用逐张噪声规则并保留训练器原有融合方式。仅影响采样，不改变训练计算。"
        ),
        ui_=ui("sampling", advanced=True, order=115, control="select", show_when="sampling.enabled == true"),
    )
    adapter_merge_dtype: Literal["auto", "bf16", "fp16", "fp32"] = F(
        "auto",
        help=(
            "ComfyUI 模式下融合导出适配器的计算精度。自动跟随底模实际浮点精度；"
            "可按外部加载方式指定 BF16、FP16 或 FP32。只控制适配器融合，不改变推理精度或训练计算。"
        ),
        ui_=ui(
            "sampling", advanced=True, order=116, control="select",
            show_when="sampling.enabled == true && sampling.noise == 'comfyui' && training.mode != 'full'",
        ),
    )
    sampler: Literal["euler", "euler_ancestral", "heun", "er_sde"] = F(
        "euler",
        help="预览图的采样算法，默认 Euler 每步评估一次；Euler a（euler_ancestral）每步去噪后再加入新的随机噪声；Heun 先预测再校正，除末步外通常多评估一次；ER-SDE 使用历史结果与随机噪声。开启 CFG 引导时还需分别计算正向和负向条件。",
        ui_=ui("sampling", advanced=True, order=120, control="select", show_when="sampling.enabled == true"),
    )
    scheduler: Literal["uniform", "simple", "sgm_uniform", "normal", "moss"] = F(
        "uniform",
        help="预览采样使用的噪声时间点。uniform 使用均匀网格并应用 shift；MOSS-Image 的 uniform 保留原离散日程，与 moss 相同。simple、sgm_uniform、normal 使用不同网格或端点。与采样算法、学习率调度分别设置。",
        ui_=ui("sampling", advanced=True, order=130, control="select", show_when="sampling.enabled == true"),
    )
    er_sde_order: Literal[1, 2, 3] = F(
        3,
        help="ER-SDE 的最高阶数，默认 3；开始时从低阶逐步升阶，也可选择 1 或 2。",
        ui_=ui(
            "sampling",
            order=140,
            control="select",
            advanced=True,
            show_when="sampling.enabled == true && sampling.sampler == 'er_sde'",
        ),
    )
    er_sde_s_noise: float = F(
        1.0,
        ge=0,
        le=1,
        allow_inf_nan=False,
        help="ER-SDE 沿途追加噪声的倍率，默认 1，范围 0～1；0 关闭沿途随机项，但初始噪声仍由种子生成。只影响 ER-SDE，调整时保持其他预览参数一致。",
        ui_=ui(
            "sampling",
            order=150,
            advanced=True,
            show_when="sampling.enabled == true && sampling.sampler == 'er_sde'",
        ),
    )


class ValidationConfig(_IntervalConfig):
    _interval_section = "validation"

    enabled: bool = F(
        False,
        help="在固定验证图片和噪声上计算损失，默认关闭；开启需设置验证划分比例或单独来源。用于比较训练变化，不会对验证图片反向更新。",
        ui_=ui("validation", order=0, control="switch"),
    )
    split_ratio: float = F(
        0.0,
        ge=0,
        lt=1,
        help="按图片内容哈希从普通训练图固定划出验证集的比例，默认 0 不自动划分；正则图不参与该划分。少量数据可能分不到足够图片，应查看实际数据计划。",
        ui_=ui("validation", order=10, show_when="validation.enabled == true"),
    )
    sources: list[DatasetSourceConfig] = F(
        default_factory=list,
        help="显式验证数据源",
        ui_=ui("validation", order=20, show_when="validation.enabled == true"),
    )
    every_steps_enabled: bool = F(False, ui_={"x-ui": {"hidden": True}})
    every_steps: int = F(
        100, ge=1, help="每 N 步验证", ui_=ui("validation", order=30, show_when="validation.enabled == true")
    )
    every_epochs_enabled: bool = F(True, ui_={"x-ui": {"hidden": True}})
    every_epochs: int = F(
        1, ge=1, help="每 N 轮验证", ui_=ui("validation", order=40, show_when="validation.enabled == true")
    )
    timesteps: list[float] = F(
        [0.1, 0.3, 0.5, 0.7, 0.9],
        help="训练时间步分布的固定分位数，默认 0.1/0.3/0.5/0.7/0.9；会经过当前训练分布和 shift 转换，不一定等于同名实际 t。更改后验证损失不可直接与旧设置比较。",
        ui_=ui("validation", order=50, control="tags", show_when="validation.enabled == true"),
    )
    max_images: int | None = F(
        64,
        ge=1,
        help="每次验证最多使用的图数，默认 64；留空使用全部验证图。增加可覆盖更多样本，也会延长验证时间；实际图数不会超过验证集大小。",
        ui_=ui("validation", order=60, show_when="validation.enabled == true"),
    )
    seed: int = F(
        -1,
        ge=-1,
        help="控制验证时使用的噪声。-1 表示随机。",
        ui_=ui("validation", order=70, advanced=True, show_when="validation.enabled == true"),
    )

    @field_validator("timesteps")
    @classmethod
    def _ts(cls, v: list[float]) -> list[float]:
        if not v or any(t <= 0 or t >= 1 for t in v):
            raise ValueError("validation.timesteps must be within (0, 1)")
        return sorted(v)


class WandbConfig(_Strict):
    project: str = "ypuddin"
    run_name: str | None = None
    entity: str | None = None


class LoggingConfig(_Strict):
    output_dir: str | None = F(
        None,
        help="日志与 TensorBoard 保存目录，留空使用训练器默认位置。",
        ui_={"x-ui": {"hidden": True}},
    )
    tensorboard: bool = F(
        False,
        help="额外写入本地 TensorBoard 格式的训练指标与样图，默认关闭；前端任务日志和曲线不依赖此开关。需要用 TensorBoard 查看时启用。",
        ui_=ui("logging", advanced=True, order=0, control="switch"),
    )
    wandb: WandbConfig | None = F(None, help="Weights & Biases", ui_=ui("logging", order=10, advanced=True))
    events_path: str | None = F(
        None,
        help="训练事件 JSONL 文件，留空使用日志目录中的 events.jsonl。",
        ui_={"x-ui": {"hidden": True}},
    )
    level: Literal["debug", "info", "warning"] = F(
        "debug",
        help="新任务始终记录训练器的全部日志，调试信息在任务日志中打开“调试日志”后显示。此项只说明旧任务当时的记录级别：信息级别未记录调试信息，警告级别只记录了警告和错误。",
        ui_={"x-ui": {"hidden": True}},
    )


# --------------------------------------------------------------------------- root
class TrainingConfig(_Strict):
    task: Literal["standard", "slider", "edit"] = F(
        "standard", help="普通训练、双向滑块 LoRA，或带参考图片的原生编辑 LoRA。",
        ui_=ui("training", order=1, control="select"),
    )
    mode: Literal["adapter", "full"] = F(
        "adapter",
        help="适配器训练生成 LoRA/LoKr 等附加权重；全量微调直接更新所选组件的原始参数，保存模型组件。",
        ui_=ui("training", order=0, control="select"),
    )
    train_backbone: bool = F(
        True,
        help="训练生成图像的主模型：SDXL 为 UNet，Anima、Krea 2、Klein、MOSS-Image 为 DiT。全量微调时包括卷积、归一化、嵌入与偏置，不局限于线性层。",
        ui_=ui("training", order=10, control="switch"),
    )
    train_text_encoder: bool = F(
        False,
        help="训练文本编码器：适配器模式只更新其线性层的附加权重，全量微调更新其原始参数。SDXL 包含 CLIP-L 与 CLIP-G，其他模型使用各自的文本编码器。每步重新编码标签，不使用文本缓存，显存需求增加。",
        ui_=ui("training", order=20, control="switch"),
    )
    backbone_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="主模型学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=30, advanced=True, show_when="training.mode == 'full' && training.train_backbone == true"),
    )
    text_encoder_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="文本编码器（SDXL 为 CLIP-L）学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=31, advanced=True, show_when="training.mode == 'full' && training.train_text_encoder == true"),
    )
    text_encoder_2_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="CLIP-G学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=32, advanced=True, show_when="training.mode == 'full' && training.train_text_encoder == true && model.family == 'sdxl'"),
    )
    llm_adapter_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="Anima LLM Adapter学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=33, advanced=True, show_when="training.mode == 'full' && training.train_backbone == true && model.family == 'anima'"),
    )
    self_attn_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="Anima 自注意力学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=34, advanced=True, show_when="training.mode == 'full' && training.train_backbone == true && model.family == 'anima'"),
    )
    cross_attn_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="Anima 交叉注意力学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=35, advanced=True, show_when="training.mode == 'full' && training.train_backbone == true && model.family == 'anima'"),
    )
    mlp_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="Anima MLP学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=36, advanced=True, show_when="training.mode == 'full' && training.train_backbone == true && model.family == 'anima'"),
    )
    modulation_lr: float | None = F(
        None, ge=0, allow_inf_nan=False,
        help="Anima 调制层学习率。留空沿用参数组或基础学习率，0 冻结对应参数。专用模块设置优先于参数组和组件设置。",
        ui_=ui("optimizer", order=37, advanced=True, show_when="training.mode == 'full' && training.train_backbone == true && model.family == 'anima'"),
    )
    resume_weights: str | None = F(
        None,
        help="从本程序导出的全量模型目录继续微调权重，并重新初始化优化器；恢复原进度请使用完整训练状态。",
        ui_=ui("checkpoint", order=170, control="path", show_when="training.mode == 'full'"),
    )


class SliderConfig(_Strict):
    mode: Literal["text", "image"] = F("text", help="文字模式使用概念两端提示词；图片模式使用严格配对的两端图片。", ui_=ui("slider", order=0, control="select", show_when="training.task == 'slider'"))
    neutral_prompt: str = F("", help="不包含变化属性的基础提示词。", ui_=ui("slider", order=10, control="textarea", show_when="training.task == 'slider' && slider.mode == 'text'"))
    positive_prompt: str = F("", help="正向滑块对应的提示词。", ui_=ui("slider", order=20, control="textarea", show_when="training.task == 'slider' && slider.mode == 'text'"))
    negative_prompt: str = F("", help="负向滑块对应的提示词。", ui_=ui("slider", order=30, control="textarea", show_when="training.task == 'slider' && slider.mode == 'text'"))
    guidance: float = F(3.0, ge=0, allow_inf_nan=False, help="文字两端预测差的训练倍率。", ui_=ui("slider", order=40, show_when="training.task == 'slider' && slider.mode == 'text'"))
    anchor_prompts: list[str] = F(default_factory=list, help="需要保持底模表现的提示词。", ui_=ui("slider", order=50, control="tags", advanced=True, show_when="training.task == 'slider' && slider.mode == 'text'"))
    anchor_weight: float = F(1.0, ge=0, allow_inf_nan=False, help="保持提示词损失的权重。", ui_=ui("slider", order=60, advanced=True, show_when="training.task == 'slider' && slider.mode == 'text'"))
    samples_per_epoch: int = F(16, ge=1, help="每轮使用的基础模型概念样本数。", ui_=ui("slider", order=70, show_when="training.task == 'slider' && slider.mode == 'text'"))
    resolution: int = F(512, ge=32, le=MAX_SIDE, help="基础概念样本的正方形边长。", ui_=ui("slider", order=80, show_when="training.task == 'slider' && slider.mode == 'text'"))
    sampling_steps: int = F(20, ge=1, le=1000, help="任务开始时生成基础概念样本的采样步数。", ui_=ui("slider", order=90, advanced=True, show_when="training.task == 'slider' && slider.mode == 'text'"))


class TrainConfig(_Strict):
    training: TrainingConfig = F(default_factory=TrainingConfig)
    slider: SliderConfig = F(default_factory=SliderConfig)
    model: ModelConfig = F(default_factory=ModelConfig)
    dataset: DatasetConfig = F(default_factory=DatasetConfig)
    adapter: AdapterConfig = F(default_factory=AdapterConfig)
    objective: ObjectiveConfig = F(default_factory=ObjectiveConfig)
    optimizer: OptimizerConfig = F(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = F(default_factory=SchedulerConfig)
    memory: MemoryConfig = F(default_factory=MemoryConfig)
    loop: LoopConfig = F(default_factory=LoopConfig)
    checkpoint: CheckpointConfig = F(default_factory=CheckpointConfig)
    sampling: SamplingConfig = F(default_factory=SamplingConfig)
    validation: ValidationConfig = F(default_factory=ValidationConfig)
    logging: LoggingConfig = F(default_factory=LoggingConfig)

    @model_validator(mode="before")
    @classmethod
    def _emosens_scale_default(cls, value: Any) -> Any:
        if not isinstance(value, dict) or not isinstance(value.get("optimizer"), dict):
            return value
        optimizer = value["optimizer"]
        if optimizer_key(str(optimizer.get("type", "adamw"))) != "emosens":
            return value
        if "lr" in optimizer or (isinstance(optimizer.get("args"), dict) and "lr" in optimizer["args"]):
            return value
        from .optimizer_rules import emosens_initial_scale

        model, training = value.get("model", {}), value.get("training", {})
        family = model.get("family", "anima") if isinstance(model, dict) else getattr(model, "family", "anima")
        mode = training.get("mode", "adapter") if isinstance(training, dict) else getattr(training, "mode", "adapter")
        return {**value, "optimizer": {**optimizer, "lr": emosens_initial_scale(family, mode)}}

    @model_validator(mode="after")
    def _cross(self, info: ValidationInfo) -> TrainConfig:
        from ypuddin.config.timestep_reference import supports_resolution_reference
        from ypuddin.config.training_rules import training_errors

        objective = self.objective
        adaptive_resolution = objective.timestep_sampling == "resolution_sqrt"
        if adaptive_resolution and not supports_resolution_reference(self.model.family):
            raise ValueError("当前模型不支持按分辨率平方根修正 Shift")
        if objective.infonoise_enabled and self.model.family != "anima":
            raise ValueError("InfoNoise 仅适用于 Anima")
        if adaptive_resolution or objective.infonoise_enabled:
            finite_fields = []
            if objective.timestep_sampling in {"logit_normal", "shift", "resolution_sqrt"}:
                finite_fields.extend(("logit_mean", "logit_std"))
            if objective.timestep_sampling in {"shift", "resolution_sqrt"}:
                finite_fields.append("shift")
            if any(not math.isfinite(getattr(objective, name)) for name in finite_fields):
                raise ValueError("自适应时间步使用的基础分布参数必须是有限数值")
        if objective.infonoise_enabled:
            if objective.timestep_sampling not in {"uniform", "logit_normal", "shift", "resolution_sqrt"}:
                raise ValueError("InfoNoise 的基础分布请选择 uniform、logit_normal、shift 或 resolution_sqrt")
            if objective.loss != "mse" or objective.weighting != "none":
                raise ValueError("InfoNoise 需要 MSE 损失且关闭时间步损失加权")
            if (
                objective.noise_offset != 0
                or objective.multires_noise_iterations != 0
                or objective.ip_noise_gamma != 0
                or objective.scale_v_pred_loss_like_noise_pred
                or objective.v_pred_like_loss != 0
                or objective.debiased_estimation_loss
            ):
                raise ValueError("InfoNoise 需要关闭额外噪声和 SNR 损失修饰")
            if max(objective.t_min, 0.001) >= min(objective.t_max, 0.999):
                raise ValueError("InfoNoise 的时间步范围须与 0.001–0.999 之间的区间相交")
        for source in [*self.dataset.sources, *self.validation.sources]:
            if source.caption is not None:
                object.__setattr__(source.caption, "weighted", self.dataset.caption.weighted)
        mode_errors = training_errors(self, preset=bool(info.context and info.context.get("preset") is True))
        if mode_errors:
            raise ValueError("; ".join(f"{e['loc']}: {e['msg']}" for e in mode_errors))
        policy = optimizer_policy(self.optimizer.type, use_schedulefree=self.optimizer.use_schedulefree)
        if self.training.mode == "adapter" and "adapter.lr_scale" in policy.get("fixed", {}):
            if self.adapter.lr_scale:
                raise ValueError(
                    "adapter.lr_scale is managed automatically for this optimizer; clear manual multipliers"
                )
            if any(rule.lr is not None for rule in self.adapter.rules):
                raise ValueError(
                    "adapter.rules[].lr is managed automatically for this optimizer; clear rule learning rates"
                )
        scheduler_fixed = {
            path.split(".")[1]: val
            for path, val in policy.get("fixed", {}).items()
            if path.startswith("scheduler.")
        }
        if scheduler_fixed:
            object.__setattr__(self, "scheduler", self.scheduler.model_copy(update=scheduler_fixed))
        if self.optimizer.fused_backward and self.loop.grad_accum != 1:
            raise ValueError("optimizer.fused_backward requires loop.grad_accum == 1")
        if self.sampling.enabled and not self.sampling.prompts and not self.sampling.prompts_file:
            raise ValueError("sampling.enabled requires sampling.prompts or sampling.prompts_file")
        if self.validation.enabled and self.validation.split_ratio == 0 and not self.validation.sources:
            raise ValueError("validation.enabled requires split_ratio > 0 or explicit sources")
        if self.training.mode == "adapter" and self.adapter.algo != "lokr" and self.adapter.rank == "full":
            raise ValueError("adapter.rank='full' is only meaningful for lokr")
        return self

    @property
    def uses_resize_algorithm(self) -> bool:
        return resize_algorithm_applies(
            self.training.task, self.slider.mode, self.dataset.resolution_mode, self.dataset.native_overflow,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        schema = cls.model_json_schema()
        schema["x-optimizer-capabilities"] = optimizer_capabilities()
        schema["x-ui-groups"] = list(__import__("ypuddin.config.ui", fromlist=["GROUPS"]).GROUPS)
        return schema
