import type { FamilyInfo, FamilyPreset } from '../api/types';
import { configFieldHelp, configFieldLabel, configOptionLabel, samplingSchedulerOptions, schedulerTypeHelp } from './configPresentation';
import { defaultTimestepSampling, familyParameterOptions, familyTaskCapabilities, supportsResolutionCorrectedShift } from './trainingFamilies';

export { defaultTimestepSampling } from './trainingFamilies';

/**
 * Settings that depend on the selected model and on the machine the service runs on. A setting neither uses is
 * hidden, options they cannot run are left out, and help describes only what applies here.
 */
export interface FieldContext {
  family?: FamilyInfo;
  config: Record<string, any>;
  english: boolean;
  /** Confirmed native execution policy; null or omitted means it is not known. */
  nativeBatchingVersion?: 1 | 2 | 3 | null;
}

export function captionOptionReason(path: string, option: string, { family, config, english }: FieldContext): string | undefined {
  if (!['dataset.caption.content_type', 'dataset.caption.structured_mode'].includes(path)) return undefined;
  const type = path === 'dataset.caption.content_type' ? option : config.dataset?.caption?.content_type ?? 'auto';
  if (path === 'dataset.caption.structured_mode' && option === 'natural_language') {
    return english ? 'This use is retired. Choose a caption use again.' : '此用法已停用，请重新选择。';
  }
  if (path === 'dataset.caption.structured_mode' && option === 'gbc_to_moss') {
    if (family?.name !== 'moss_image' || !family.caption_content_types?.includes('moss_layout') || !family.native_caption_types?.includes('moss_layout')) {
      return english ? 'GBC to MOSS Layout is available only for MOSS.' : 'GBC 转 MOSS Layout 仅适用于 MOSS。';
    }
    if (!['auto', 'moss_layout', 'gbc'].includes(type)) return english ? 'Choose MOSS Layout JSON or Auto-detect for this conversion.' : '此转换用于 MOSS Layout JSON 或自动识别。';
  }
  if (!['auto', 'gbc'].includes(type) && Array.isArray(family?.caption_content_types) && !family.caption_content_types.includes(type)) {
    return english ? 'This model does not accept this caption content type.' : '当前模型不支持此标签内容类型。';
  }
  if (path === 'dataset.caption.structured_mode' && option === 'native' && ['gbc', 'moss_layout'].includes(type)
    && Array.isArray(family?.native_caption_types) && !family.native_caption_types.includes(type)) {
    return type === 'gbc'
      ? english ? 'Native GBC graph training is not available.' : 'GBC 原生图训练尚未接入。'
      : english ? 'This model does not support MOSS Layout JSON.' : '当前模型不支持 MOSS Layout JSON。';
  }
  return undefined;
}

type Runtime = 'cuda' | 'hip' | 'mps' | 'cpu';
const runtimeOf = (family?: FamilyInfo) => (family?.runtime_backend ?? undefined) as Runtime | undefined;
const onGpu = (runtime?: Runtime) => runtime === 'cuda' || runtime === 'hip';
const has = (family: FamilyInfo | undefined, capability: string) => !!family?.capabilities?.includes(capability);
const modelName = (family?: FamilyInfo) => family?.name === 'sdxl' ? 'SDXL' : family?.name === 'flux2' ? 'Klein' : family?.name === 'krea2' ? 'Krea 2' : family?.name === 'anima' ? 'Anima' : family?.label || '';

/** The text encoding training really uses; the service resolves `auto` the same way. */
export function effectiveTextEncoding(family: FamilyInfo | undefined, config: Record<string, any>): 'online' | 'cached' {
  const mode = config.dataset?.text_encoding ?? 'auto';
  return config.training?.train_text_encoder || mode === 'online' || (mode === 'auto' && has(family, 'online_text')) ? 'online' : 'cached';
}

/** The selected training scope, as the model describes it. */
export function selectedPreset(family: FamilyInfo | undefined, config: Record<string, any>) {
  return family?.presets?.find(preset => preset.name === (config.adapter?.preset || family.default_preset));
}

/** Whether a training scope includes convolution layers when they are trained. */
export function presetHasConvolutions(preset: FamilyPreset | undefined): preset is FamilyPreset {
  return (preset?.conv_layers ?? 0) > 0;
}

/** Whether the model has convolution layers adapters can train (SDXL's UNet). */
export function familyHasConvolutions(family: FamilyInfo | undefined): boolean {
  return !!family?.presets?.some(presetHasConvolutions);
}

/**
 * Why the selected model or this machine does not use a setting, for the note shown while it is still set;
 * undefined when the setting applies.
 */
/** The status under a switch whose package this environment lacks: it cannot be turned on, and a saved "on" must be turned off. */
export function missingSwitchPackage(path: string, on: boolean, english = false): string | undefined {
  const name = path === 'memory.compile' ? 'Triton' : undefined;
  if (!name) return undefined;
  if (on) return english ? `${name} is not installed. Turn this off.` : `未安装 ${name}，请关闭。`;
  return english ? `Needs ${name} installed.` : `需要先安装 ${name}。`;
}

export function unusedSettingReason(path: string, { family, config, english }: FieldContext): string | undefined {
  if (!family) return undefined;
  const runtime = runtimeOf(family);
  const text = (zh: string, en: string) => english ? en : zh;
  const name = modelName(family);
  const adapterOnlyModel = family.name === 'flux3' ? 'FLUX.3' : family.name === 'moss_image' ? 'MOSS-Image' : null;
  const gpuCounts = familyParameterOptions(family, 'loop.gpu_count');
  const singleGpuModel = adapterOnlyModel && (family.name === 'flux3' || (gpuCounts?.length === 1 && gpuCounts[0] === '1'));
  const modes = family.training_capabilities?.modes;
  const fullSaveDtypes = family.training_capabilities?.full_save_dtypes;
  switch (path) {
    case 'training.task':
      return config.training?.task && !(familyTaskCapabilities(family)?.tasks || ['standard']).includes(config.training.task)
        ? text('当前模型不支持所选训练任务。', 'This model does not support the selected training task.') : undefined;
    case 'adapter.dora':
      return config.training?.task === 'slider' ? text('滑块训练需要关闭 DoRA。', 'Turn off DoRA for slider training.') : undefined;
    case 'training.mode':
      if (config.training?.task && config.training.task !== 'standard' && config.training.mode === 'full') return text('滑块和编辑训练使用适配器训练。', 'Slider and editing tasks use adapter training.');
      return adapterOnlyModel && config.training?.mode === 'full' && !(Array.isArray(modes) && modes.includes('full')) ? text(`${adapterOnlyModel} 仅支持适配器训练，请切换训练方式。`, `${adapterOnlyModel} supports adapter training only. Change the training mode.`) : undefined;
    case 'loop.gpu_count':
      if (config.training?.task && config.training.task !== 'standard' && Number(config.loop?.gpu_count ?? 1) !== 1) return text('滑块和编辑训练目前使用单卡。', 'Slider and editing tasks currently use one GPU.');
      return singleGpuModel && Number(config.loop?.gpu_count ?? 1) !== 1 ? text(`${adapterOnlyModel} 使用单卡训练，请将显卡数设为 1。`, `${adapterOnlyModel} trains on one GPU. Set the GPU count to 1.`) : undefined;
    case 'loop.distributed_strategy':
      return singleGpuModel && config.loop?.distributed_strategy === 'fsdp' ? text(`${adapterOnlyModel} 不支持显存分片，请切换为数据并行并将显卡数设为 1。`, `${adapterOnlyModel} does not support memory sharding. Select data parallelism and set the GPU count to 1.`) : undefined;
    case 'training.train_text_encoder':
      if (config.training?.task && config.training.task !== 'standard') return text('滑块和编辑训练使用冻结的文本编码器。', 'Slider and editing tasks use frozen text encoders.');
      return adapterOnlyModel ? text(`${adapterOnlyModel} 使用冻结的文本编码器，请关闭文本编码器训练。`, `${adapterOnlyModel} uses a frozen text encoder. Turn off text encoder training.`) : undefined;
    case 'checkpoint.save_dtype':
      return config.training?.mode === 'full' && Array.isArray(fullSaveDtypes) && !fullSaveDtypes.includes(config.checkpoint?.save_dtype ?? 'bf16')
        ? text(`全量模型的权重保存精度请选择 ${fullSaveDtypes.join(' / ').toUpperCase()}。`, `For full-model exports, select ${fullSaveDtypes.join(' / ').toUpperCase()}.`) : undefined;
    case 'optimizer.cpu_offload':
      if (runtime === 'mps' || runtime === 'cpu') return text('当前设备没有独立显存，CPU 卸载会增加内存占用。', 'This device has no dedicated VRAM; CPU offload increases memory use.');
      if (config.loop?.distributed_strategy === 'fsdp' || config.optimizer?.kahan) return text('CPU 卸载需使用数据并行并关闭低精度更新补偿。', 'CPU offload requires data parallelism with Kahan updates disabled.');
      return undefined;
    case 'optimizer.exclude_bias_norm_from_weight_decay':
      return !config.optimizer?.weight_decay ? text('权重衰减已为 0，此项不改变训练。', 'Weight decay is already 0, so this has no effect.') : undefined;
    case 'memory.vae_attention_chunking':
      if (family.name !== 'anima' && family.name !== 'krea2') return text('此项仅用于 Anima / Krea 2 的图片 VAE。', 'This setting applies only to the Anima / Krea 2 image VAE.');
      return runtime && runtime !== 'hip' ? text('此项仅在 HIP 环境生效，当前设备不使用 VAE 注意力分块。', 'This setting applies only on HIP; this device does not use VAE attention chunking.') : undefined;
    case 'memory.allow_tf32':
      return runtime === 'mps' || runtime === 'cpu' ? text('当前设备不使用 TF32。', 'This device does not use TF32.') : undefined;
    case 'memory.base_precision':
      if (config.training?.mode === 'full' && !['auto', 'fp32'].includes(config.memory?.base_precision ?? 'auto')) return text('全量微调的可训练权重使用 FP32，请选择沿用加载精度或 FP32。', 'Full fine-tuning uses FP32 trainable weights. Select the loaded precision or FP32.');
      return String(config.memory?.base_precision).startsWith('fp8') && !onGpu(runtime) ? text('当前设备不支持 FP8 底模存储，请选择沿用加载精度、BF16 或 FP32。', 'This device does not support FP8 base-weight storage. Select the loaded precision, BF16 or FP32.') : undefined;
    case 'memory.compile':
      if (!has(family, 'compile')) return text(`${name} 不支持编译模型，请关闭。`, `${name} does not support compiling the model. Turn it off.`);
      if (config.training?.mode !== 'full' && config.adapter?.dora && config.adapter?.dora_compute_mode === 'standard_fused') return text('DoRA 标准融合模式不能与编译模型同时使用。', 'Standard fused DoRA cannot be combined with compiling the model.');
      if (['flux3', 'moss_image'].includes(family.name) && (config.memory?.activation_checkpointing ?? 'none') !== 'none') return text('编译模型前，请先关闭梯度检查点。', 'Turn off activation checkpointing before compiling the model.');
      return runtime === 'mps' || runtime === 'cpu' ? text('当前设备不支持模型编译', 'This device does not support model compilation.') : undefined;
    case 'memory.blocks_to_swap':
      return has(family, 'block_swap') ? undefined : text(`${name} 不支持块换出，请设为 0。`, `${name} does not support block swapping. Set it to 0.`);
    case 'memory.offload_text_encoder':
      if (config.training?.train_text_encoder) return text('训练文本编码器时不能卸载它，请关闭。', 'The text encoder cannot be offloaded while it is trained. Turn this off.');
      if (runtime === 'cpu') return text('CPU 训练时文本编码器本来就在内存里。', 'On a CPU the text encoder is already in system memory.');
      return effectiveTextEncoding(family, config) === 'cached' ? text('标签在训练前已编码，训练时不加载文本编码器。', 'Captions are encoded before training, so the text encoder is not loaded while training.') : undefined;
    case 'loop.mixed_precision':
      if (adapterOnlyModel && config.loop?.mixed_precision === 'fp16') return text(`${adapterOnlyModel} 不支持 FP16 混合精度，请选择 BF16 或关闭混合精度。`, `${adapterOnlyModel} does not support FP16 mixed precision. Choose BF16 or turn mixed precision off.`);
      if (runtime === 'cpu') return text('当前 CPU 训练不启用自动混合精度。', 'CPU training does not use automatic mixed precision.');
      return runtime === 'mps' ? text('Apple 芯片训练统一使用 FP32，不使用混合精度。', 'Apple chips train in FP32 without mixed precision.') : undefined;
    case 'adapter.layer_types':
      return familyHasConvolutions(family) ? undefined : text(`${name} 没有卷积层，只训练线性层。`, `${name} has no convolution layers; only linear layers are trained.`);
    case 'adapter.conv_rank':
    case 'adapter.conv_alpha':
      return presetHasConvolutions(selectedPreset(family, config)) ? undefined : text('当前训练层范围不含卷积层，此项不生效。', 'The selected scope has no convolution layers, so this has no effect.');
    default:
      return undefined;
  }
}

/** Unused values stay visible for correction, except model compilation on unsupported devices. */
export function hideUnusedSetting(path: string, value: unknown, { config, family }: FieldContext): boolean {
  const runtime = runtimeOf(family);
  if (path === 'memory.compile' && (runtime === 'cpu' || runtime === 'mps')) return true;
  if (path === 'memory.compile' && has(family, 'compile') && onGpu(runtimeOf(family)) && ['flux3', 'moss_image'].includes(family?.name ?? '')) return false;
  if (path === 'memory.compile' && has(family, 'compile') && config.training?.mode !== 'full' && config.adapter?.dora && config.adapter?.dora_compute_mode === 'standard_fused') return false;
  if (path === 'memory.offload_text_encoder') return !(value && config.training?.train_text_encoder);
  if (path === 'adapter.layer_types') return value !== 'linear_conv';
  if (path === 'loop.mixed_precision' && runtimeOf(family) === 'cpu') return false;
  if (path === 'loop.mixed_precision' && ['flux3', 'moss_image'].includes(family?.name ?? '') && value === 'fp16') return false;
  if (path === 'memory.allow_tf32' || path === 'loop.mixed_precision') return true;
  return !value;
}

/** Whether the configuration trains on several GPUs; FSDP always does. */
const multiGpu = (config: Record<string, any>) => Number(config.loop?.gpu_count ?? 1) > 1 || config.loop?.distributed_strategy === 'fsdp';

/** Options this model and machine can run, keeping the current value visible; undefined keeps the list as it is. */
export function contextOptions(path: string, { family, config }: FieldContext, options: string[] | undefined, current: unknown): string[] | undefined {
  if (!options) return undefined;
  if (path === 'training.task' && config.model?.family === 'flux2' && config.model?.flux2_variant === 'dev') return options.filter(option => option !== 'edit');
  if (path === 'adapter.algo' && config.training?.task === 'slider') return options.filter(option => option === 'lora' || option === current);
  if (path === 'memory.base_precision' && config.training?.mode === 'full') return options.filter(option => option === 'auto' || option === 'fp32');
  if (path === 'checkpoint.save_dtype' && config.training?.mode === 'full') {
    const dtypes = family?.training_capabilities?.full_save_dtypes;
    if (Array.isArray(dtypes)) return options.filter(option => dtypes.includes(option));
  }
  if (path === 'sampling.scheduler') {
    return samplingSchedulerOptions(options, family?.name ?? config.model?.family, [String(current ?? '')]);
  }
  if (path === 'objective.timestep_sampling') {
    const selectedFamily = family?.name ?? config.model?.family;
    return options.filter(option => (option !== 'resolution_sqrt' || supportsResolutionCorrectedShift(family, config))
      && (option !== 'moss_image' || selectedFamily === 'moss_image'));
  }
  const runtime = runtimeOf(family);
  let usable: string[] | undefined;
  if (family && path === 'memory.base_precision' && !(has(family, 'fp8_base') && onGpu(runtime))) usable = options.filter(option => !option.startsWith('fp8'));
  // bitsandbytes 8-bit optimizers run on NVIDIA / DTK GPUs only.
  if (family && path === 'optimizer.type' && !onGpu(runtime)) usable = options.filter(option => !option.endsWith('8bit'));
  if (family && path === 'loop.distributed_strategy' && family.runtime_platform === 'windows') usable = options.filter(option => option !== 'fsdp');
  // DDP and FSDP recompute blocks or keep activations; offloading them to memory runs on one GPU only.
  if (path === 'memory.activation_checkpointing' && multiGpu(config)) usable = options.filter(option => option !== 'unsloth');
  if (!usable) return undefined;
  return typeof current === 'string' && options.includes(current) && !usable.includes(current) ? [...usable, current] : usable;
}

type Lines = Array<string | false | undefined>;
const join = (lines: Lines) => lines.filter(Boolean).join('\n');

function nativeBatchingHelp(path: string, { config, english, nativeBatchingVersion }: FieldContext): string | undefined {
  if (config.dataset?.resolution_mode !== 'native' || !['dataset.batch_size', 'loop.grad_accum', 'dataset.native_max_pixels', 'dataset.native_batch_mode'].includes(path)) return undefined;
  const text = (zh: string, en: string) => english ? en : zh;
  const areaMemoryHelp = text('按面积拆微批可节省显存。单次实际图片数受图像面积上限限制，可能少于填写的批量大小（BS）；面积受限时，增大 BS 主要增加分次计算，不一定增加同时计算的图片数或峰值显存。', 'Area microbatches can save GPU memory. The image area limit may keep the images processed together below the entered batch size (BS). Once that limit is reached, a larger BS mainly adds separate model runs; it may not increase the images processed together or peak GPU memory.');
  if (path === 'dataset.native_batch_mode') {
    if (!config.checkpoint?.resume) return undefined;
    if (nativeBatchingVersion === 1) return join([text('沿用恢复点的批次方式。\n同一逻辑批内不同尺寸的图片分开计算；相同尺寸也按图像面积上限拆分，并按实际图片数汇总梯度。', 'Continues with the batch mode saved in the recovery point.\nDifferent sizes within one logical batch run separately; same-size images are also split by the image area limit. Gradients are combined according to the actual image counts.'), areaMemoryHelp]);
    if (nativeBatchingVersion === 2) return text('沿用恢复点的真实合批方式。\n最终宽高相同的图片按批量大小一起计算；图像面积上限只限制单张画布，尾批按实际图片数训练。', 'Continues with the physical batches saved in the recovery point.\nImages with the same final width and height are processed together up to the batch size. The image area limit applies only to each canvas; a short final batch uses its actual image count.');
    if (nativeBatchingVersion === 3) return join([text('沿用恢复点的按面积拆微批方式。\n最终宽高相同的图片先组成逻辑批次，再按图像面积上限拆成微批；按实际图片数汇总梯度，尾批不复制补齐。', 'Continues with the area-based microbatches saved in the recovery point.\nImages with the same final width and height form logical batches, then split into microbatches by the image area limit. Gradients are combined according to the actual image counts, without padding short batches with repeated images.'), areaMemoryHelp]);
    return text('恢复点校验通过后确定批次方式。', 'The batch mode is determined after the recovery point is verified.');
  }
  if (nativeBatchingVersion === 3) {
    if (path === 'dataset.batch_size') return join([text('每张显卡每批参与训练的图片数。等效批次 = 批量大小 × 梯度累积 × 显卡数。\n原生分辨率模式下，最终宽高相同的图片按批量大小组成逻辑批次；每批再按图像面积上限拆成微批，分次计算。\n各微批按实际图片数汇总梯度，不足一批的尾部不复制补齐。微批拆分不改变逻辑批次数和训练步数。', 'Images used for training in each batch on each GPU. Effective batch = batch size × gradient accumulation × GPUs.\nIn Native resolution mode, images with the same final width and height form logical batches of the configured size; each batch is split into microbatches that fit the image area limit and run separately.\nMicrobatch gradients are combined according to their actual image counts. A short final batch is not padded with repeated images. Splitting into microbatches does not change logical batch counts or training steps.'), areaMemoryHelp]);
    if (path === 'loop.grad_accum') return text('累计指定数量的逻辑批次后再更新一次参数；每批内部的微批拆分不增加累积计数。一次更新最多使用批量大小 × 梯度累积 × 显卡数张图片。\n原生分辨率模式下，累积窗口可跨不同尺寸的逻辑批次；尾批或轮末不足累积数量时，按窗口内所有显卡实际参与的图片数计算平均梯度。', 'Updates parameters after the specified number of logical batches; splitting a batch into microbatches does not add accumulation steps. Each update uses at most batch size × gradient accumulation × GPUs images.\nIn Native resolution mode, an accumulation window can span logical batches of different sizes. Short batches or incomplete windows at the end of an epoch use the mean gradient over the actual images across all GPUs in the window.');
    return join([
      configFieldHelp(path, undefined, english),
      text('按面积拆微批时，同一上限还限制每张显卡一次模型计算的画布总面积；每个逻辑批次按此拆分，并按实际图片数汇总梯度。', 'With area-based microbatches, the same limit also caps the total canvas area in one model run on each GPU. Each logical batch is split accordingly, and gradients are combined according to the actual image counts.'),
    ]);
  }
  if (nativeBatchingVersion === 2) return path === 'dataset.batch_size'
    ? text('每张显卡每批参与训练的图片数。等效批次 = 批量大小 × 梯度累积 × 显卡数。\n原生分辨率模式下，不同尺寸的图片分开组批；相同尺寸的图片按批量大小一起计算。图像面积上限只限制单张图片的训练尺寸。不足一批的尾部不复制补齐。\n增大批量大小通常会增加同时计算的图片数和训练显存占用。显存不足时，可以减小批量大小，并增加梯度累积来保持等效批次。', 'Images used for training in each batch on each GPU. Effective batch = batch size × gradient accumulation × GPUs.\nIn Native resolution mode, different sizes form separate batches; images with the same final width and height are processed together up to the configured batch size. The image area limit only limits the training size of each image. A short final batch is not padded with repeated images.\nIncreasing batch size usually increases the number of images processed together and training memory use. If GPU memory is insufficient, reduce the batch size and increase gradient accumulation to keep the same effective batch.')
    : configFieldHelp(path, undefined, english);
  if (path === 'dataset.native_max_pixels') return join([
    text('自动分辨率优先：按训练图片计算，尽量保留原图尺寸。\n自动显存优先：在自动分辨率优先的上限内，按可用显存和训练参数缩小。\n自定义：填写等效边长，面积上限为其平方。\n所有模式同时受最长边上限和模型尺寸对齐限制。', 'Resolution first calculates the limit from training images to preserve their original size.\nVRAM first reduces the resolution-first limit to fit available GPU memory and training settings.\nCustom uses the square of the entered equivalent side length.\nAll modes also apply longest-side limits and model alignment.'),
    nativeBatchingVersion === 1 && text('本次恢复的面积上限还限制一次模型计算的总面积；相同尺寸的图片也可能分开计算。', 'For this resumed run, the area limit also caps the total image area in one model run; same-size images may be computed separately.'),
  ]);
  if (path === 'dataset.batch_size') return nativeBatchingVersion === 1
    ? join([text('每张显卡每批参与训练的图片数。等效批次 = 批量大小 × 梯度累积 × 显卡数。\n原生分辨率模式下，一批内不同尺寸的图片分开计算；相同尺寸的图片也会按图像面积上限拆分。整批计算后汇总梯度，不足一批的尾部不复制补齐。', 'Images contributing to the gradient in each batch on each GPU. Effective batch = batch size × gradient accumulation × GPUs.\nIn Native resolution mode, different sizes in a batch are computed separately; same-size images are also split to fit the image area limit. Gradients are combined after the whole batch. A short final batch is not padded with repeated images.'), areaMemoryHelp])
    : text('每张显卡每批参与训练的图片数。\n批量大小与梯度累积共同决定每次更新所用的图片数。', 'Images contributing to each batch on each GPU.\nBatch size and gradient accumulation together determine the images used for each update.');
  return nativeBatchingVersion === 1
    ? text('累计指定数量的逻辑批次后再更新一次参数。等效批次 = 批量大小 × 梯度累积 × 显卡数。', 'Updates parameters after the specified number of logical batches. Effective batch size = per-GPU batch size × accumulation steps × GPU count.')
    : text('累计指定数量的批次后再更新一次参数。\n增大梯度累积可以让一次更新汇总更多图片，无需同时把所有图片放入显存。', 'Updates parameters after accumulating the specified number of batches.\nMore accumulation combines more images in an update without keeping all of them in GPU memory at once.');
}

/** Help written for the selected model and this machine; undefined leaves the general text. */
export function contextHelp(path: string, context: FieldContext, options?: string[]): string | undefined {
  if (path === 'scheduler.type') return schedulerTypeHelp(context.english, options);
  const nativeHelp = nativeBatchingHelp(path, context);
  if (nativeHelp) return nativeHelp;
  const { family, config, english } = context;
  const text = (zh: string, en: string) => english ? en : zh;
  if (path === 'objective.shift') {
    const objective = config.objective;
    const modeHelp = objective?.timestep_sampling === 'resolution_sqrt'
      ? text(
        '实际偏移 = 基础 Shift × √(实际 token 数 / 参考 token 数)。实际 token 数按训练画布编码后的图像 patch 计算，原生分辨率和分桶都适用。实际偏移大于 1 偏向高噪声，小于 1 偏向低噪声，等于 1 不偏移。',
        'Effective shift = base shift × √(actual tokens / reference tokens). Actual tokens are image patches after encoding the training canvas. This applies to both native resolution and buckets. An effective shift above 1 favors higher noise, below 1 favors lower noise, and 1 leaves the sampled timestep unchanged.',
      )
      : configFieldHelp(path, undefined, english);
    return join([
      modeHelp,
      (family?.name ?? config.model?.family) === 'anima' && objective?.infonoise_enabled === true
        && text('开启 InfoNoise 时，偏移只用于基础分布。', 'With InfoNoise enabled, the shift applies only to the baseline distribution.'),
    ]);
  }
  if (!family) return undefined;
  const runtime = runtimeOf(family);
  const label = (option: string) => configOptionLabel(path, option, english, family.name);
  const listed = (option: string) => !options || options.includes(option);
  // One line per option the dropdown offers, named as the dropdown names it.
  const optionLines = (describe: Record<string, [string, string]>) => Object.entries(describe)
    .filter(([option]) => listed(option)).map(([option, [zh, en]]) => `${label(option)}${english ? `: ${en}` : `：${zh}`}`);
  const name = modelName(family);
  const ddpm = family.objective === 'ddpm';
  switch (path) {
    case 'training.task':
      return context.config.training?.task === 'slider'
        ? text('滑块训练使用普通 LoRA，关闭 DoRA，冻结文本编码器，并使用单个设备。', 'Slider training uses standard LoRA with DoRA off, a frozen text encoder and one device.')
        : context.config.training?.task === 'edit'
          ? text('用目标图片、对应参考图和编辑指令训练模型的原生图像编辑能力。每条样本使用一张参考图，指令取自目标图片的同名标签。', 'Train native image editing with target images, matching references and editing instructions. Each sample uses one reference; instructions come from the target image captions.') : undefined;
    case 'checkpoint.save_dtype':
      return context.config.training?.mode === 'full'
        ? text('导出完整模型权重的精度，不改变训练参数或完整恢复状态。BF16 文件更小，FP32 保留更多精度。', 'Precision of exported full-model weights; it does not change training parameters or full recovery states. BF16 files are smaller; FP32 preserves more precision.') : undefined;
    case 'loop.ema':
      return context.config.training?.mode === 'full'
        ? text('在 CPU 维护模型权重的指数移动平均，额外保存 EMA 模型用于对比，会增加内存和文件占用。训练预览仍使用普通权重。', 'Maintains an exponential moving average of model weights on the CPU and exports an additional EMA model for comparison. Uses extra memory and storage. Training previews still use the regular weights.') : undefined;
    case 'model.attention': {
      const sdpa: [string, string] = runtime === 'cuda'
        ? ['PyTorch 内置的注意力；在 NVIDIA 显卡上会自动选用内置的 FlashAttention 或省显存内核，一般直接用它。', "PyTorch's built-in attention; on NVIDIA GPUs it picks PyTorch's own FlashAttention or memory-efficient kernel, usually the right choice."]
        : runtime === 'cpu' ? ['PyTorch 内置的注意力；CPU 训练只能用它。', "PyTorch's built-in attention; the only option for CPU training."]
          : ['PyTorch 内置的注意力，一般直接用它。', "PyTorch's built-in attention, usually the right choice."];
      return join([
        text('主模型计算注意力的方式，影响训练速度和显存占用。', 'How the main model computes attention; it affects training speed and memory use.'),
        ...optionLines({
          sdpa,
          xformers: ['Meta 的注意力加速库，省显存，速度与 SDPA 接近。', "Meta's attention library; saves memory at about the speed of SDPA."],
          flash_attn: runtime === 'hip'
            ? ['海光 DTK 版 FlashAttention，速度快、省显存。', 'The DTK build of FlashAttention; fast and memory-saving.']
            : family.name === 'flux3' || family.name === 'moss_image'
              ? ['独立的 FlashAttention 2，需要 RTX 30 系列（Ampere）及更新的显卡。仅支持 BF16 计算，FP32 请选择 SDPA。已固定的计算设置不会自动回退。', 'The standalone FlashAttention 2 requires an RTX 30-series (Ampere) or newer GPU. Supports BF16 computation only. Select SDPA for FP32. Pinned compute settings do not fall back automatically.']
              : ['独立的 FlashAttention 2，速度快、省显存，需要 RTX 30 系列（Ampere）及更新的显卡。', 'The standalone FlashAttention 2; fast and memory-saving, needs an RTX 30-series (Ampere) or newer GPU.'],
          sage: ['把注意力量化后计算，速度更快，精度略低。', 'Computes attention in quantized form; faster, slightly less precise.'],
          metal_flash: ['Apple 芯片上的 FlashAttention，只加速 FP32 主模型的注意力，其余调用自动改用 SDPA。', "FlashAttention for Apple chips; it speeds up the main model's FP32 attention and uses SDPA for anything else."],
        }),
        text('只影响主模型，文本编码器和 VAE 不受影响。', 'Affects the main model only; the text encoder and VAE are unchanged.'),
      ]);
    }
    case 'memory.vae_tiling':
    case 'memory.cache_encode_tiled':
      return family.name === 'flux3' || family.name === 'moss_image' ? join([
        configFieldHelp(path, undefined, english),
        text('空间分块会改变计算上下文，结果可能与整图处理不同。缓存按分块设置区分，恢复训练须保持恢复点的分块设置。', 'Spatial tiling changes the computation context, so results may differ from whole-image processing. Caches distinguish the tiling settings. Resume with the same tiling settings as the recovery point.'),
      ]) : undefined;
    case 'memory.vae_attention_chunking':
      return unusedSettingReason(path, context) || configFieldHelp(path, undefined, english);
    case 'memory.allow_tf32':
      return runtime === 'hip'
        ? text('允许显卡用 TF32 计算 FP32 矩阵乘法（需显卡支持）：更快，精度略低。可复现训练会自动关闭。', 'Lets the GPU run FP32 matrix multiplications in TF32 where supported: faster, slightly less precise. Reproducible training turns it off.')
        : text('允许 NVIDIA RTX 30 系列（Ampere）及更新的显卡用 TF32 计算 FP32 矩阵乘法：更快，精度略低，对训练效果基本没有影响，建议保持开启。需要与 FP32 完全一致的结果时再关闭；更早的显卡不受影响。', 'Lets NVIDIA RTX 30-series (Ampere) and newer GPUs run FP32 matrix multiplications in TF32: faster and slightly less precise, with practically no effect on training results. Keep it on unless results must match FP32 exactly; older GPUs are unaffected.');
    case 'memory.offload_text_encoder':
      return text('当前设置会在训练时实时编码标签，文本编码器一直留在显存里。开启后每次编码完就把它移到内存：省下文本编码器占用的显存，但每步都要来回搬运，训练会变慢。显存够用时保持关闭。', 'These settings encode captions during training, so the text encoder stays in GPU memory. Turning this on moves it to system memory after each encoding: it frees that memory, but every step moves it back and forth, so training is slower. Leave it off when memory is sufficient.');
    case 'memory.compile':
      return join([
        family.name === 'flux3' || family.name === 'moss_image'
          ? text('用 torch.compile 编译模型块。首次运行和新尺寸可能增加编译耗时，实际速度取决于模型和输入。需要关闭梯度检查点；达到 PyTorch 缓存限制后，后续调用可能直接计算。', 'Compiles model blocks with torch.compile. The first run and new shapes may take extra compilation time. Speed depends on the model and input. Requires activation checkpointing to be off. After PyTorch reaches its cache limit, later calls may run eagerly.')
          : text('用 torch.compile 编译模型：第一次启动要多等几分钟编译，之后每步更快。', 'Compiles the model with torch.compile: the first start takes a few extra minutes, later steps are faster.'),
        onGpu(runtime) && (runtime === 'hip'
          ? text('需要安装 Triton，海光环境随厂商 PyTorch 一起提供。', 'Needs Triton, which the DTK vendor PyTorch provides.')
          : family.runtime_platform === 'windows'
            ? text('需要先安装 Triton，可在“设置 → 运行环境”中安装。', 'Needs Triton installed first; install it under Settings → Runtime.')
            : text('需要安装 Triton，Linux 上随 PyTorch 一起安装。', 'Needs Triton, which installs with PyTorch on Linux.')),
        has(family, 'block_swap') && text(`不能与「${configFieldLabel('memory.blocks_to_swap', '')}」同时使用。`, 'Cannot be combined with block swapping.'),
      ]);
    case 'memory.blocks_to_swap':
      return join([
        text('把多少个模型块的冻结权重先放在内存里，用到时再搬回显存，默认 0 不换出。数值越大越省显存，但搬运越多、训练越慢。数量不能超过当前模型的实际块数。', 'How many model blocks keep their frozen weights in system memory and move to the GPU only when used. 0 (default) swaps none. Larger values save more GPU memory but move more data and train slower. The count must not exceed the actual number of blocks in the current model.'),
        (family.name === 'flux3' || family.name === 'moss_image') && text('用于 CUDA 单卡适配器训练。', 'For single-GPU CUDA adapter training.'),
        has(family, 'compile') && onGpu(runtime) && text(`不能与「${configFieldLabel('memory.compile', '')}」同时使用。`, 'Cannot be combined with compiling the model.'),
      ]);
    case 'memory.base_precision':
      if (context.config.training?.mode === 'full') return text('全量微调保留 FP32 可训练权重；前向计算精度由混合精度控制。', 'Full fine-tuning retains FP32 trainable weights. Mixed precision controls forward computation.');
      return join([
        text('降低冻结底模的存储精度来省显存：只转换加了 LoRA 的线性层，原模型文件和 LoRA 本身的精度不变。精度越低越省显存，但可能影响效果。', 'Stores the frozen base model at a lower precision to save memory. Only the linear layers that carry LoRA are converted; the model file and the LoRA weights keep their precision. Lower precision saves more memory but can affect results.'),
        listed('fp8_e4m3') && text('FP8 在启动时量化冻结权重，计算时还原为原有运算精度。', 'FP8 quantizes frozen weights at start-up. Computation uses the configured input precision.'),
        text('全量微调只能选沿用加载精度或 FP32。', 'Full fine-tuning accepts only the loaded precision or FP32.'),
      ]);
    case 'memory.activation_checkpointing':
      return join([
        text('开启后每个模块只保留输入，反向传播时逐块重新计算：显存大幅减少，训练会慢一些（多一次前向计算）。可与梯度累积同时使用。', 'On keeps only each block\'s input and recomputes blocks during backward: much less memory, somewhat slower (one extra forward pass). Works with gradient accumulation.'),
        listed('unsloth') && text('开启并卸载到内存：再把这些输入暂存到内存，显存再少一些，但占用内存并增加传输；开启后显存仍不够时再用。', 'On + offload also parks those inputs in system memory for a little more saving, at the cost of RAM and transfers; use it when On is not enough.'),
      ]);
    case 'loop.mixed_precision':
      return runtime === 'cpu'
        ? text('CPU 训练不启用自动混合精度。此选项用于支持混合精度的显卡训练。\n底模存储精度和导出精度分别设置。', 'CPU training does not use automatic mixed precision. This setting applies to GPU training on supported devices.\nBase-weight storage and export precision are configured separately.')
        : text('训练运算的自动混合精度，默认 BF16。\nFP16 需要显卡和模型支持。\n关闭只停用自动混合精度，不改变权重本身的精度；底模和导出文件的精度分别设置。\n可复现训练以参数检查显示的设置为准。', 'Automatic mixed precision for training, BF16 by default.\nFP16 needs GPU and model support.\nTurning it off disables only mixed precision, not weight precision; base-model and export precision are set separately.\nReproducible training uses the values the parameter check shows.');
    case 'loop.distributed_strategy':
      return join([
        text('数据并行（DDP）：每张卡保留完整模型，并行处理不同数据，通常比单卡每秒处理更多图片；每卡仍需容纳完整模型，加速幅度取决于卡间通信和负载。', 'Data parallel (DDP): each GPU holds the whole model and processes different data in parallel, usually handling more images per second than one GPU. Each GPU must still fit the whole model; speedup depends on communication and workload.'),
        listed('fsdp') && text('显存分片（FSDP）：同样并行处理数据，将参数、梯度和优化器状态分摊到多卡以节省显存。相比 DDP 增加参数通信，同等卡数和批量下通常更慢，具体取决于模型和卡间带宽；显存够用时优先选 DDP。需要至少两张 Linux CUDA/DTK 显卡，并冻结文本编码器。', 'Sharded (FSDP): also processes data in parallel, while distributing parameters, gradients and optimizer states across GPUs to save memory. Extra parameter communication usually makes it slower than DDP with the same GPU count and batch size, depending on the model and interconnect bandwidth. Prefer DDP when memory is sufficient. Requires at least two Linux CUDA/DTK GPUs and frozen text encoders.'),
        family.runtime_platform === 'windows' && text('Windows 只支持数据并行。', 'Windows supports data parallel only.'),
      ]);
    case 'adapter.algo':
      return join([
        text('附加权重的结构，决定参数量和表达能力：', 'The structure of the added weights; it sets their parameter count and capacity:'),
        ...optionLines({
          lora: ['两个低秩矩阵相乘，最常用，兼容性最好。', 'two low-rank matrices multiplied; the most common and most widely supported.'],
          lokr: ['用 Kronecker 积组合两个小矩阵，参数通常最少，文件最小。', 'two small matrices combined by a Kronecker product; usually the fewest parameters and the smallest file.'],
          loha: ['两组低秩矩阵逐元素相乘，同样的秩下表达能力更强，参数约为 LoRA 的两倍。', 'two low-rank pairs multiplied element by element; more capacity at the same rank, with about twice the parameters of LoRA.'],
          ortho: ['在底模权重最主要的几个方向上做正交旋转和缩放，可训练参数很少，训练稳定；导出为普通 LoRA。', "rotates and rescales the base weight's main directions; very few trained parameters and steady training, exported as a plain LoRA."],
          tlora: ['LoRA 的变体：噪声越大可用的秩越少，减轻小数据集的过拟合；导出为普通 LoRA。', 'a LoRA whose usable rank shrinks as the noise grows, which curbs overfitting on small datasets; exported as a plain LoRA.'],
          full: ['LyCORIS 的原生微调：直接训练所选层的完整权重，不做低秩拆分，没有 Rank 和 Alpha。还原训练图最细，但文件最大（与这些层的权重同样大）、显存占用最高，生成结果也最容易贴近训练图；学习率不能沿用 LoRA 的数值，要像全量微调一样单独调低。导出为 LyCORIS 差值文件，可以像 LoRA 一样加载。', "LyCORIS native fine-tuning: trains the whole weights of the chosen layers with no low-rank split, so it has no Rank or Alpha. It reproduces the training images most closely, but gives the largest file (as large as those layers' weights), uses the most memory and most easily sticks to the training images; do not reuse a LoRA learning rate, set a much lower one as for full fine-tuning. Exported as a LyCORIS difference file that loads like a LoRA."],
        }),
        text('LoKr 参数形式里的 Full（完整因子矩阵）只对 LoKr 生效：保留完整的 Kronecker 因子，仍然是 LoKr，与 LyCORIS Full 不同。', 'Full in the LoKr parameter mode applies to LoKr only: it keeps the whole Kronecker factors and is still a LoKr adapter, unlike LyCORIS Full.'),
      ]);
    case 'adapter.dora':
      return join([
        configFieldHelp(path, undefined, english),
        family.name === 'krea2' && text('Krea 2 的 txtfusion.projector 只有一个输出通道，不使用 DoRA。', 'Krea 2’s txtfusion.projector has a single output channel and trains without DoRA.'),
      ]);
    case 'adapter.dora_axis': {
      return join([
        text('幅度归一化使用的通道：', 'Channels used for magnitude normalization:'),
        ...optionLines({
          input: ['每个输入通道一个幅度。ComfyUI、Forge 和 A1111 都能加载；LyCORIS 自带的工具不支持。（默认）', 'one magnitude per input channel. ComfyUI, Forge and A1111 load it; LyCORIS’s own tools do not support it. (Default)'],
          output: ['每个输出通道一个幅度，LyCORIS 的默认方向。ComfyUI 和 Forge 能加载，A1111 不支持；Forge 与 ComfyUI 的出图不一致，Anima 上可能严重失真。', 'one magnitude per output channel; the LyCORIS default. ComfyUI and Forge load it; A1111 does not support it. Forge and ComfyUI render it differently, and on Anima the result can be badly distorted.'],
        }),
        text('继续训练时须与原权重方向一致。', 'Keep the original axis when resuming.'),
        text('通常保持默认。', 'Usually keep the default.'),
      ]);
    }
    case 'sampling.scheduler':
      if (family.name === 'moss_image') return join([
        text('采样时各步噪声强度的取法，按采样时间步偏移调整：', 'How noise levels are chosen at each sampling step, with the sampling shift applied:'),
        (!options || options.includes('uniform') || options.includes('moss')) && `${label('moss')}${text(
          '：偏移后取最近的 0.001 级离散时间步，并合并重复点。',
          ': applies shift, then rounds to the nearest 0.001 timestep and merges duplicate points.')}`,
        ...optionLines({
          simple: ['从 1000 级离散噪声表中等间隔取点。', 'evenly spaced picks from the 1000-level discrete noise table.'],
          normal: ['从最高噪声到最低一级噪声均匀取点，包含最低一级。', 'evenly spaced from the highest noise to the lowest discrete level, including that level.'],
          sgm_uniform: ['与 Normal 相同，但不包含最低一级。', 'as Normal, but leaving out the lowest discrete level.'],
        }),
      ]);
      return join([
        text(`预览时各步噪声强度的取法，只影响预览图；都会按「${configFieldLabel('sampling.shift', '')}」调整：`, 'How the noise levels of the preview steps are chosen; previews only, and every choice applies the sampling shift:'),
        ...optionLines({
          uniform: ['在整个噪声范围内均匀取点；默认。', 'evenly spaced over the whole noise range; the default.'],
          simple: ['从 1000 级离散噪声表中等间隔取点。', 'evenly spaced picks from the 1000-level discrete noise table.'],
          sgm_uniform: ['从最高噪声到最低一级噪声均匀取点，不含最低一级。', 'evenly spaced from the highest noise towards the lowest discrete level, leaving that level out.'],
          normal: ['与 SGM 相同，但包含最低一级。', 'as SGM Uniform, but including the lowest discrete level.'],
        }),
      ]);
    case 'optimizer.type':
      return join([
        text('优化器决定每一步怎样用梯度更新参数，不同优化器对学习率的要求和显存占用不同。', 'The optimizer decides how each step turns gradients into weight updates; optimizers differ in the learning rate they need and the memory they use.'),
        ...optionLines({
          adamw: ['默认选择，稳定通用。', 'The default; stable and general-purpose.'],
          muon: ['二维隐藏权重及 LoRA／LoKr 的二维因子使用 Muon；偏置、归一化、标量、嵌入、模型输入输出权重及卷积等非二维参数使用辅助 AdamW。两者跟随同一个学习率调度器。', 'Uses Muon for two-dimensional hidden weights and two-dimensional LoRA / LoKr factors. Biases, normalization, scalars, embeddings, model input/output weights, and non-matrix parameters such as convolution kernels use auxiliary AdamW. Both follow the same learning-rate scheduler.'],
          adam: ['经典 Adam，权重衰减的算法与 AdamW 不同，一般选 AdamW。', 'Classic Adam; it applies weight decay differently from AdamW, which is usually preferred.'],
          sgd: ['最省显存，但对学习率很敏感，训练 LoRA 很少用。', 'Uses the least memory but is very sensitive to the learning rate; rarely used for LoRA.'],
          adamw8bit: ['AdamW 的 8 位版本，优化器状态的显存约为原来的四分之一，效果接近。', 'AdamW with 8-bit state: about a quarter of the optimizer-state memory, with similar results.'],
          lion: ['只按梯度方向更新，状态比 AdamW 少一半；学习率通常设为 AdamW 的 1/10 到 1/3。', 'Updates by the sign of the gradient and keeps half the state of AdamW; use about 1/10 to 1/3 of the AdamW learning rate.'],
          lion8bit: ['Lion 的 8 位版本，更省显存。', 'Lion with 8-bit state; uses less memory.'],
          prodigy: ['自动估计学习率，学习率保持 1 即可。', 'Estimates the learning rate itself; keep the learning rate at 1.'],
          prodigy_plus_sf: ['Prodigy 的改进版，自动估计学习率，也不需要学习率调度器。', 'An improved Prodigy that estimates the learning rate and needs no learning-rate schedule.'],
          adafactor: ['只保存分解后的二阶统计量，显存占用低。', 'Keeps factored second-moment statistics only; low memory use.'],
          came: ['在 Adafactor 的基础上加入置信度修正，省显存且更稳定。', 'Adafactor with a confidence correction; low memory and more stable.'],
          adamw_sf: ['不需要学习率调度器的 AdamW。', 'AdamW that needs no learning-rate schedule.'],
          automagic: ['为每个参数自动调节学习率，显存占用低。', 'Adjusts the learning rate of every parameter automatically; low memory use.'],
          automagic3: ['根据梯度符号历史调整各参数组的学习率，无需外部调度或预热。', 'Adjusts each parameter group’s learning rate using gradient sign history, with no external schedule or warmup.'],
          emosens: ['根据训练损失调整所有参数组共用的学习率，无需单独设置调度或预热。', 'Uses training loss to adjust the learning rate shared by all parameter groups, with no external schedule or warmup.'],
        }),
      ]);
    case 'dataset.num_workers':
      return family.runtime_platform === 'windows'
        ? text('读取图片的后台进程数。Windows 上建议保持 0，多进程容易卡住或占用大量内存。', 'Background processes that load images. Keep 0 on Windows, where extra processes tend to hang or use a lot of memory.')
        : text('读取图片的后台进程数，0 表示在训练进程里读取。数据读取跟不上训练时再调高。', 'Background processes that load images; 0 loads them in the training process. Raise it when loading cannot keep up with training.');
    case 'dataset.text_encoding':
      if (!has(family, 'online_text')) return text(`${name} 在训练前把所有标签编码并缓存，训练时不加载文本编码器。修改标签后会重新编码。`, `${name} encodes and caches every caption before training, so the text encoder is not loaded while training. Changed captions are encoded again.`);
      return join([
        text(`自动：${name} 默认在训练时编码，打乱标签顺序、随机丢弃标签等每步都会变化的标签需要这样。`, `Auto: ${name} encodes during training by default, which captions that change every step (shuffled order, dropped tags) need.`),
        text('训练前缓存：训练前一次性编码并保存，训练时不占文本编码器的显存；标签的随机变化只能使用预先生成的几个版本。', 'Cached: encodes once before training and saves the result, so training needs no text-encoder memory; caption randomness is limited to a few pre-generated variants.'),
        text('每步编码：每一步都重新编码，文本编码器一直占用显存（可开启「卸载文本编码器」）。', 'Online: encodes at every step; the text encoder stays in GPU memory (see Offload text encoder).'),
      ]);
    case 'dataset.caption.cache_variants':
      return text('标签在训练前缓存时，每张图预先生成几个随机版本（打乱顺序、丢弃标签、通配符），训练时轮流使用。只有开启这些随机变化时才有意义。', 'When captions are cached before training, each image gets this many pre-generated random versions (shuffled order, dropped tags, wildcards) that training rotates through. Useful only when those variations are on.');
    case 'objective.t_min':
    case 'objective.t_max':
      if (family.name === 'moss_image' && context.config.objective?.timestep_sampling === 'moss_image') return text('只在时间步上下限之间的离散点抽样，按原分布重新归一化，不把越界样本裁到边界。默认范围包含 0.001–1 的 1000 个离散点；下限须小于上限，范围内至少保留一个点。', 'Samples only discrete timesteps within the lower and upper limits, renormalizing the original distribution instead of clipping samples to the boundaries. The default range includes 1000 points from 0.001 to 1. The lower limit must be below the upper limit, with at least one point remaining.');
      return undefined;
    case 'objective.timestep_sampling': {
      const describe: Record<string, [string, string]> = ddpm ? {
        uniform: ['0–999 的每个时间步出现机会相同。', 'every timestep from 0 to 999 is equally likely.'],
        logit_normal: ['多抽中间的时间步，两端较少。', 'favours the middle timesteps, fewer at both ends.'],
      } : {
        uniform: ['各种噪声强度出现的机会相同。', 'every noise level is equally likely.'],
        logit_normal: ['多抽中等噪声，很低和很高的噪声较少。', 'favours medium noise, fewer very low or very high levels.'],
        shift: ['在逻辑正态抽样后应用固定偏移，各训练尺寸使用同一偏移值。', 'applies the same fixed shift after logit-normal sampling at every training size.'],
        resolution_shift: ['偏移量随图像大小自动调整，图越大越偏向高噪声。', 'the shift follows the image size: larger images lean towards higher noise.'],
        resolution_sqrt: ['按训练画布编码后的图像 patch token 数修正基础 Shift，原生分辨率和分桶都适用。', 'adjusts the base shift using the encoded training canvas’s image patch count, in both native resolution and buckets.'],
        mode: ['同样偏向中等噪声，但两端比逻辑正态保留更多，形状由下方系数控制。', 'also favours medium noise but keeps more at both ends than logit-normal; the coefficient below sets the shape.'],
        cosmap: ['中间多、两端少，比逻辑正态平缓。', 'more in the middle, fewer at the ends, flatter than logit-normal.'],
      };
      if (!supportsResolutionCorrectedShift(family, config)) delete describe.resolution_sqrt;
      if (family.name === 'moss_image') describe.moss_image = ['按 MOSS-Image 的 1000 个离散时间步抽样，混合截断逻辑正态分布和 1% 均匀采样。', 'draws from MOSS-Image’s 1000 discrete timesteps, mixing a truncated logit-normal distribution with 1% uniform sampling.'];
      return join([
        text('训练时每一步随机抽一个噪声强度（t 越大噪声越多），这里决定怎么抽：', 'Each training step draws a noise level (higher t means more noise). This sets how it is drawn:'),
        ...optionLines(describe),
        family.name === 'moss_image'
          ? text(`${name} 默认使用 ${label(defaultTimestepSampling(family))}。预览图使用下方单独的采样设置。`, `${name} defaults to ${label(defaultTimestepSampling(family))}. Previews use their own sampling settings below.`)
          : text(`${name} 默认使用 ${label(defaultTimestepSampling(family))}，一般不用修改。预览图使用下方单独的采样设置。`, `${name} defaults to ${label(defaultTimestepSampling(family))}; there is usually no need to change it. Previews use their own sampling settings below.`),
      ]);
    }
    case 'objective.weighting': {
      const describe: Record<string, [string, string]> = {
        none: ['所有噪声强度一样重要。', 'every noise level counts the same.'],
        sigma_sqrt: ['低噪声（细节）的步权重更大。', 'low-noise (detail) steps weigh more.'],
        cosmap: ['中等噪声的步权重更大。', 'medium-noise steps weigh more.'],
        snr_like: ['降低高噪声步的权重，程度由下方 Gamma 控制。', 'lowers the weight of high-noise steps; Gamma below sets how much.'],
        cosmos: ['很低和很高噪声的步权重略大。', 'very low and very high noise weigh slightly more.'],
        min_snr: ['限制低噪声步的权重，让各时间步更均衡，常用来加快收敛；强度由下方 Gamma 控制。', 'caps the weight of low-noise steps so timesteps are more balanced, often for faster convergence; Gamma below sets the strength.'],
      };
      return join([
        text('给不同噪声强度的损失乘上权重，改变训练重点，不改变抽样：', 'Multiplies the loss by a weight per noise level. It changes what training emphasises, not which levels are drawn:'),
        ...optionLines(describe),
        text('不确定时保持不加权。', 'When unsure, keep None.'),
      ]);
    }
    case 'objective.snr_gamma':
      return ddpm
        ? text('Min-SNR 的截断值，默认 5：越小越压低低噪声步的权重。按实际噪声调度和预测方式计算，只在选择最小信噪比加权时生效。', 'The Min-SNR cap, 5 by default: smaller values lower low-noise steps further. Computed from the real noise schedule and prediction type; used only with Min-SNR weighting.')
        : text('类信噪比加权的截断值，默认 5：越小，高噪声步的权重降得越多。只在选择类信噪比加权时生效，不改变时间步抽样。', 'The SNR-like cap, 5 by default: smaller values lower high-noise steps further. Used only with SNR-like weighting; sampling is unchanged.');
    case 'objective.res_shift_tokens':
      return text(`按图像 token 数插值偏移量的两个参考点，${name} 默认 256 和 ${family.name === 'krea2' ? 6400 : 4096}。它们不是图像尺寸上限，范围外会外推；与下方 mu 成对使用。`, `The two image token counts the shift is interpolated between; ${name} uses 256 and ${family.name === 'krea2' ? 6400 : 4096}. They are not size limits (values outside extrapolate) and pair with the mu values below.`);
    case 'sampling.noise':
      if (context.config.training?.mode === 'full') return join([
        text('选择采样噪声的生成规则。采样由训练器执行。', 'Selects how sampling noise is generated. Sampling runs in the trainer.'),
        ...optionLines({
          comfyui: ['初始噪声在 CPU 上按种子生成。', 'draws seeded initial noise on the CPU.'],
          a1111: onGpu(runtime)
            ? ['在显卡上逐张按种子生成噪声。', 'draws per-image seeded noise on the GPU.']
            : ['这台机器使用 CPU 逐张按种子生成噪声。', 'draws per-image seeded noise on the CPU on this machine.'],
        }),
        ddpm && text(`${name} 的初始噪声缩放也随选项切换。`, `${name}'s initial-noise scaling also follows this selection.`),
        text('Euler a、ER-SDE 在采样过程中追加的噪声也使用所选规则。仅影响采样，不影响训练。', 'Euler a and ER-SDE use the selected rules for noise added during sampling. Affects sampling, not training.'),
      ]);
      return join([
        text('选择适配器融合与噪声规则。采样由训练器执行。', 'Selects adapter merging and noise rules. Sampling runs in the trainer.'),
        ...optionLines({
          comfyui: ['使用对应的导出适配器融合规则，初始噪声在 CPU 上按种子生成。', 'uses the corresponding exported-adapter merging rules and draws initial noise on the CPU.'],
          a1111: onGpu(runtime)
            ? ['保留训练器原有融合方式，在显卡上逐张按种子生成噪声。', 'keeps the trainer’s original merging and draws per-image seeded noise on the GPU.']
            : ['保留训练器原有融合方式，这台机器使用 CPU 逐张按种子生成噪声。', 'keeps the trainer’s original merging and draws per-image seeded noise on the CPU on this machine.'],
        }),
        ddpm && text(`${name} 的初始噪声缩放也随选项切换。`, `${name}'s initial-noise scaling also follows this selection.`),
        text('Euler a、ER-SDE 在采样过程中追加的噪声也使用所选规则。仅影响采样，不影响训练。', 'Euler a and ER-SDE use the selected rules for noise added during sampling. Affects sampling, not training.'),
      ]);
    case 'sampling.sampler': {
      const describe: Record<string, [string, string]> = {
        euler: ['每步计算一次，最快，适合日常预览。', 'one evaluation per step, the fastest; good for routine previews.'],
        euler_ancestral: ['每步去噪后再加入新的随机噪声，画面变化更多；即 A1111 的 Euler a、ComfyUI 的 euler_ancestral。', 'adds fresh random noise after every step for more varied images; A1111 calls it Euler a, ComfyUI euler_ancestral.'],
        heun: ['先预测再校正，每步多算一次，更精细但更慢。', 'predicts then corrects, one extra evaluation per step: finer but slower.'],
        er_sde: ['结合前几步结果和随机噪声，阶数和噪声强度见下方。', 'combines earlier steps with random noise; order and noise strength are below.'],
      };
      return join([
        text('只影响预览图，不影响训练：', 'Affects previews only, not training:'),
        ...optionLines(describe),
      ]);
    }
    case 'sampling.steps':
    case 'sampling.cfg':
    case 'sampling.shift': {
      const sampling = family.sampling || {};
      const key = path.split('.')[1] as 'steps' | 'cfg' | 'shift';
      const fallback = sampling[key] == null
        ? key === 'shift' && family.objective !== 'ddpm' ? text('按图像大小计算', 'computed from the image size') : text('读取所选模型的配置', 'read from the selected model')
        : String(sampling[key]);
      const general = key === 'steps' ? text('生成预览图的步数，越多越慢；单条提示词里的设置优先。', 'Steps per preview; more is slower. A prompt\'s own value takes priority.')
        : key === 'cfg' ? text('提示词引导强度：1 只用正向提示词，提高会放大正负提示词的差异；单条提示词里的设置优先。', 'Prompt guidance: 1 uses the positive prompt only, higher values widen the gap between positive and negative prompts. A prompt\'s own value takes priority.')
          : text('预览时噪声的偏移：1 不偏移，越大越偏向高噪声，与训练里的偏移分开设置。', 'Noise shift for previews: 1 applies none, larger values lean towards high noise. Separate from the training shift.');
      return join([general, text(`留空使用 ${name} 的默认值：${fallback}。`, `Leave blank for the ${name} default: ${fallback}.`)]);
    }
    case 'training.train_backbone':
      if ((family.name === 'flux3' || family.name === 'moss_image') && context.config.training?.mode === 'full') return text('训练 DiT 主模型的全部参数，包括归一化、嵌入和偏置。文本编码器与 VAE 保持冻结。', 'Trains all DiT model parameters, including norms, embeddings and biases. The text encoder and VAE stay frozen.');
      if (family.name === 'flux3') return text('训练 FLUX.3 图像主模型的适配器。底模权重保持冻结，只更新所选线性层的适配器参数。', 'Trains adapters for the FLUX.3 image model. Base weights stay frozen; only adapter parameters in the selected linear layers are updated.');
      if (family.name === 'moss_image') return text('训练 MOSS-Image 主模型所选线性层的适配器，底模和文本编码器保持冻结。', 'Trains adapters in the selected MOSS-Image linear layers while keeping the base model and text encoder frozen.');
      return family.name === 'sdxl'
        ? text('训练生成图像的主模型，SDXL 为 UNet。全量微调时包括卷积、归一化、嵌入与偏置，不局限于线性层。', 'Trains the model that generates images, the UNet for SDXL. Full fine-tuning includes convolutions, norms, embeddings and biases, not only linear layers.')
        : text(`训练生成图像的主模型，${name} 为 DiT。全量微调时包括归一化、嵌入与偏置，不局限于线性层。`, `Trains the model that generates images, the DiT for ${name}. Full fine-tuning includes norms, embeddings and biases, not only linear layers.`);
    case 'training.train_text_encoder':
      if (family.name === 'flux3' || family.name === 'moss_image') return unusedSettingReason(path, context);
      return join([
        family.name === 'sdxl'
          ? text('同时训练 SDXL 的两个文本编码器 CLIP-L 和 CLIP-G。', 'Also trains both SDXL text encoders, CLIP-L and CLIP-G.')
          : text(`同时训练 ${name} 的文本编码器。`, `Also trains the ${name} text encoder.`),
        text('LoRA 只更新其线性层的附加权重，全量微调更新其原始参数。每步都要重新编码标签，不使用文本缓存，显存需求增加。', 'LoRA updates only the added weights of its linear layers; full fine-tuning updates its original parameters. Captions are encoded at every step without the text cache, which needs more memory.'),
      ]);
    case 'model.text_encoder_path':
      if (family.name === 'flux3') return text('选择 Qwen3-VL-4B-Instruct 完整目录，或 BF16 单文件。\n使用单文件时，需在“文本处理器”中填写配套分词器与处理器目录；从已登记模型选择时会自动填入配套路径。\n使用包含文本编码器的完整模型包时，此项可留空。', 'Select a complete Qwen3-VL-4B-Instruct folder or a BF16 single file.\nFor a single file, set Text processor to its matching tokenizer and processor folder. Selecting a registered encoder fills this path automatically.\nLeave this field blank when using a full model package that includes the text encoder.');
      return undefined;
    case 'model.tokenizer_path':
      if (family.name === 'flux3') return text('留空使用所选 Qwen3-VL 文本编码器目录中的分词器与处理器；也可指定与该编码器匹配的处理器目录。', 'Blank uses the tokenizer and processor in the selected Qwen3-VL text encoder folder. You can also select a matching processor folder.');
      return family.name === 'anima'
        ? text('可选：指定旧版 T5 spiece 分词器目录。留空使用模型目录或内置分词器。', 'Optional: a legacy T5 spiece tokenizer directory. Leave blank to use the model directory or the built-in tokenizer.')
        : family.name === 'sdxl' ? undefined
          : text('可选：自定义分词器目录。留空使用模型目录或内置分词器。', 'Optional: a custom tokenizer directory. Leave blank to use the model directory or the built-in tokenizer.');
    default:
      return undefined;
  }
}
