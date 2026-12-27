<div align="center">

<img src="frontend/public/icon-192.png" width="160" alt="YPuddin Train Studio">

# YPuddin Train Studio

本地运行的图像和语音模型训练器。

[![License](https://img.shields.io/badge/License-GPLv3-blue)](LICENSE) [![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#支持的模型与平台) [![Version](https://img.shields.io/badge/Version-v0.9.0-orange)](CHANGELOG.md) [![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB)](#快速开始) [![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C)](docs/RUNTIME.md) [![React](https://img.shields.io/badge/React-18-61DAFB)](frontend/package.json)

[快速开始](#快速开始) · [功能介绍](#功能介绍) · [图像训练](#图像训练) · [语音训练](#语音训练) · [文档](#文档)

</div>

## 功能介绍

### 图像训练

支持训练角色或画风 LoRA、LoKr。图片可按宽高比分桶，也可按原生分辨率训练。需要缩小图片时，默认使用标准 Lanczos，也可[选择高保真 Lanczos 或 DPID](docs/TRAINING.md#缩放算法)。部分底模支持主模型全量微调。

滑块 LoRA 用来调节一种效果的强弱。FLUX.2 Klein Base 4B / 9B 和 FLUX.3 Image Klein Base 支持编辑 LoRA，训练数据由参考图、目标图和编辑指令组成。配对规则和训练参数见[滑块与编辑 LoRA](docs/TRAINING_TASKS.md)。

### 语音训练

用录音和转写做语音微调。VoxCPM 1.5 用 LoRA 微调 LM、DiT 和投影层。GPT-SoVITS v5 支持 GPT 全量微调和 SoVITS LoRA，可以单独训练其中一部分，也可以先训练 SoVITS，再训练 GPT。录音、模型和运行环境的准备要求见[语音训练指南](docs/TTS.md)。

## 支持的模型与平台

### 图像模型

| 模型 | 训练权重 | 文本编码器 |
| --- | --- | --- |
| Anima | Anima 原始 BF16 / FP16 / FP32 权重 | Qwen3-0.6B |
| SDXL | 完整 checkpoint 或独立组件 | CLIP-L、CLIP-G |
| Krea 2 | Raw 的 BF16 或 Comfy-Org FP8 scaled 权重 | Qwen3-VL-4B |
| FLUX.2 Klein | Base 4B / 9B | 对应 Qwen3-4B / Qwen3-8B |
| FLUX.3 Klein | Image Klein Base，原始 BF16 / FP32 权重 | Qwen3-VL-4B-Instruct |
| MOSS-Image | Base，原始 BF16 / FP32 权重或 Comfy-Org Base BF16 单文件 | 配套 Qwen3.5-9B |

Krea 2 Turbo 用于采样。FLUX.3 使用单卡。MOSS-Image 的标准适配器训练与主模型全量微调可使用单卡、DDP 或 FSDP。全量微调只更新 DiT，文本编码器和 VAE 保持冻结。完整权重可保存为 BF16 或 FP32。各模型的配套文件和权重格式见[模型配置](docs/MODELS.md)。

### 语音模型

| 模型 | 训练精度 | 训练录音 | 转写清单 |
| --- | --- | --- | --- |
| VoxCPM 1.5 | BF16 | 单声道 44.1 kHz PCM WAV | JSONL |
| GPT-SoVITS v5dev / v5turbo | GPT 用 FP16 混合精度或 FP32，SoVITS 用 FP16 或 FP32 | 单声道 32 / 44.1 / 48 kHz PCM WAV | JSONL 或官方 `.list` |

两个引擎分别使用各自的完整预训练模型包。GPT-SoVITS 支持普通话、英语、日语、韩语和粤语录音。

### 平台

| 图像训练平台 | 计算后端 | 单任务多卡 |
| --- | --- | --- |
| Windows + NVIDIA，x86_64 | CUDA | DDP |
| Linux + NVIDIA，x86_64 | CUDA | DDP、FSDP |
| Linux + 海光，x86_64 | DTK / HIP | DDP、FSDP |
| macOS Apple Silicon | MPS | 不支持 |
| Windows / Linux / macOS，无 GPU | CPU | 不支持 |

DDP 和 FSDP 的适用范围、精度和优化器限制见[多卡训练](docs/MULTI_GPU.md)。

语音训练和试听需要一张 NVIDIA CUDA 显卡，VoxCPM 训练还要求显卡支持 BF16。语音任务可以取消和重试，重试从初始权重开始，无法暂停续训。

## 快速开始

- Python 3.10–3.12。
- 构建前端需要 Node.js 20.19+（20.x）、22.12+（22.x）或更新主版本。
- 用 GPU 训练需要安装对应驱动。海光还需要匹配的 DTK 运行库和 PyTorch，见[海光 DTK 部署](docs/RUNTIME_DTK.md)。

```bash
git clone https://github.com/YPuddin-Neko/YPuddinTrainStudio.git
cd YPuddinTrainStudio
```

按平台运行下表中的脚本。

| 平台 | 启动入口 |
| --- | --- |
| Windows CUDA | `studio-windows-cuda.bat` |
| Linux CUDA | `./studio-linux-cuda.sh` |
| Linux DTK | `./studio-linux-dtk.sh` |
| macOS Apple Silicon | `./studio-macos.command` |
| Windows CPU | `studio-cpu.bat` |
| Linux / macOS CPU | `./studio-cpu.sh` |

第一次启动会创建 Python 环境、安装依赖并构建前端。启动后可访问 <http://127.0.0.1:8123/>。自动打开浏览器可在设置里关闭。

启动参数、远程访问和常驻服务见[安装与部署](docs/INSTALLATION.md)。

## 更新与备份

默认数据目录是 `studio_data/`。更新前先保存训练进度，停止服务，再备份数据目录和自定义输出目录。备份后运行 `git pull`，然后用原来的脚本启动。

需要搬迁数据或更换存放位置时，见[存储与备份](docs/STORAGE.md)。

## 文档

- [安装与部署](docs/INSTALLATION.md) · [运行环境](docs/RUNTIME.md) · [海光 DTK](docs/RUNTIME_DTK.md)
- [模型配置](docs/MODELS.md) · [数据集管理](docs/DATASETS.md) · [JSON 标签](docs/JSON_CAPTIONS.md)
- [训练配置](docs/TRAINING.md) · [精度与显存](docs/TRAINING.md#精度与显存) · [原生分辨率](docs/NATIVE_RESOLUTION.md) · [多卡训练](docs/MULTI_GPU.md)
- [内置适配器](docs/ADAPTERS.md) · [滑块与编辑 LoRA](docs/TRAINING_TASKS.md) · [模型测试](docs/MODEL_TESTING.md)
- [语音训练](docs/TTS.md)
- [注意力后端](docs/ATTENTION.md) · [存储与备份](docs/STORAGE.md) · [归档与永久删除](docs/STORAGE.md#归档与永久删除)
- [开发指南](docs/DEVELOPMENT.md) · [架构](docs/ARCHITECTURE.md) · [更新记录](CHANGELOG.md)

## 许可证

本项目采用 [GNU General Public License v3.0](LICENSE)。第三方组件的许可和来源见各组件目录。模型权重按各发布方的许可使用。
