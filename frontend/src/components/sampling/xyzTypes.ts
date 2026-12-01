import { configOptionLabel, samplingSchedulerOptions } from '../../utils/configPresentation';
import { useWorkspaceText } from '../../utils/workspaceText';

export type AxisKey = 'steps' | 'cfg' | 'seed' | 'sampler' | 'scheduler' | 'noise' | 'shift' | 'adapter_scale' | 'checkpoint';
export type AxisValue = number | string;
export interface XyzAxis { key: AxisKey; values: AxisValue[] }
export interface SamplingValues {
  prompt: string; negative: string; width: number; height: number; steps: number; cfg: number;
  seed: number; sampler: string; scheduler: string; noise: string; shift: number | null; guidance: number | null;
  adapter_merge_dtype?: 'auto' | 'bf16' | 'fp16' | 'fp32';
  adapter_scale: number; checkpoint_id: string | null; sampling_model_id: string | null;
  reference_images?: string[];
}
export interface XyzRequest extends SamplingValues { gpu_devices?: string[]; name?: string; x: XyzAxis; y?: XyzAxis | null; z?: XyzAxis | null }
export interface XyzOptions {
  source_job_id?: string | null; family: string; training_mode?: 'adapter' | 'full'; defaults: SamplingValues;
  training_task?: 'standard' | 'slider' | 'edit';
  axes: { key: AxisKey; label: string; values?: AxisValue[] }[];
  /** Products of every training run in the version that samples on the same base model, the source's first. */
  checkpoints: { id: string; name: string; step: number; job_id?: string; job_name?: string }[];
  /** Runs of that version left out, and why. */
  excluded_jobs?: { id: string; name: string; reason: string }[];
  sampling_models: { id: string; name: string; variant?: string }[];
  limits: { max_cells: number };
}
export interface XyzCell {
  index: number; x: number; y: number; z: number; x_value: AxisValue; y_value: AxisValue | null; z_value: AxisValue | null;
  seed: number; steps: number; cfg: number; sampler: string; scheduler: string; noise?: string; shift: number | null;
  adapter_merge_dtype?: 'auto' | 'bf16' | 'fp16' | 'fp32';
  adapter_scale: number; checkpoint_id: string | null; file: string; url: string;
}
export interface XyzTask {
  id: string; job_id: string; source_job_id: string; status: string; phase: string; done: number; total: number;
  cell_index?: number | null; sample_step?: number | null; sample_steps?: number | null; wait_reason?: string | null;
  sample_steps_per_second?: number | null; eta_seconds?: number | null;
  error: string | null; created_at: number; finished_at: number | null; request: XyzRequest; can_cancel: boolean; output_dir?: string;
  manifest: { cells: XyzCell[]; grids: { z: number; z_value: AxisValue | null; file: string; url: string }[]; complete: boolean };
}
/** A base model a model-test worker keeps loaded for the next comparison. */
export interface KeptModel { devices: string[]; label: string; busy: boolean; job_id?: string | null }

const ACTIVE = new Set(['queued', 'scheduled', 'running', 'preparing', 'caching', 'cancelling']);
export const isActive = (task: Pick<XyzTask, 'status'>) => ACTIVE.has(task.status);
export const isWaiting = (task: Pick<XyzTask, 'status'>) => task.status === 'queued' || task.status === 'scheduled';

export type XyzProgressUpdate = Partial<Pick<XyzTask, 'phase' | 'done' | 'total' | 'cell_index' | 'sample_step' | 'sample_steps' | 'sample_steps_per_second' | 'eta_seconds'>>;

export function applyXyzUpdate(task: XyzTask, fields: XyzProgressUpdate & Partial<Pick<XyzTask, 'status' | 'wait_reason'>>) {
  if (!isActive(task) || (fields.done != null && fields.done < task.done)) return task;
  const next = { ...task };
  const newCell = (fields.done != null && fields.done > task.done)
    || (fields.cell_index !== undefined && fields.cell_index !== task.cell_index);
  if (!newCell && fields.sample_step != null && task.sample_step != null && fields.sample_step < task.sample_step) return task;
  if (newCell) {
    next.cell_index = next.sample_step = next.sample_steps = next.sample_steps_per_second = null;
  }
  const defined = Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined));
  return { ...next, ...defined };
}

export function mergeXyzSnapshot(task: XyzTask, snapshot: XyzTask, hasNewerEvents: boolean): XyzTask {
  if (!isActive(snapshot)) return snapshot;
  if (!isActive(task)) return task;
  const earlierStep = snapshot.done === task.done && snapshot.cell_index === task.cell_index
    && snapshot.sample_step != null && task.sample_step != null && snapshot.sample_step < task.sample_step;
  if (snapshot.done >= task.done && !earlierStep && (!hasNewerEvents || snapshot.done > task.done)) return snapshot;
  // The manifest may have received a completed image while the latest steps were arriving via SSE.
  return snapshot.manifest.cells.length >= task.manifest.cells.length ? { ...task, manifest: snapshot.manifest } : task;
}

export function useStatusLabel() {
  const text = useWorkspaceText();
  return (status: string) => ({
    completed: text('已完成', 'Complete'), running: text('生成中', 'Generating'), preparing: text('生成中', 'Generating'),
    caching: text('生成中', 'Generating'), queued: text('排队中', 'Queued'), scheduled: text('排队中', 'Queued'),
    cancelled: text('已取消', 'Cancelled'), cancelling: text('正在取消', 'Cancelling'), failed: text('失败', 'Failed'),
  }[status] || status);
}

/**
 * How much of a comparison is drawn, 0–1, counting the steps of the image in progress. Null while the model loads or
 * the prompts encode before the first image, when no share of the work is known yet.
 */
export function taskProgress(task: XyzTask): number | null {
  if (!task.total) return null;
  if (!isActive(task)) return task.status === 'completed' ? 1 : task.done / task.total;
  if (task.phase !== 'sampling' && task.phase !== 'decoding') return task.done ? task.done / task.total : null;
  // Decoding takes the last few percent of an image.
  const current = task.phase === 'decoding' ? 0.96 : task.sample_steps ? 0.92 * Math.min(1, (task.sample_step || 0) / task.sample_steps) : 0;
  return Math.min(1, (task.done + current) / task.total);
}

export const axisNames: Record<AxisKey, [string, string]> = {
  steps: ['采样步数', 'Steps'], cfg: ['CFG 引导强度', 'CFG'], seed: ['随机种子', 'Seed'],
  sampler: ['采样器', 'Sampler'], scheduler: ['调度器', 'Scheduler'], noise: ['采样兼容模式', 'Sampling compatibility'], shift: ['时间步偏移', 'Shift'],
  adapter_scale: ['LoRA 强度', 'LoRA strength'], checkpoint: ['训练权重', 'Checkpoint'],
};
export function parseAxis(key: AxisKey, raw: string): XyzAxis {
  const tokens = raw.split(/[,，\n]+/).map(value => value.trim()).filter(Boolean);
  const numeric = !['sampler', 'scheduler', 'noise', 'checkpoint'].includes(key);
  return { key, values: tokens.map(value => numeric ? Number(value) : value) };
}
/** How the page names a sampler, scheduler or noise source value. */
export function choiceLabel(key: AxisKey, value: string | number, english = false, family?: string) {
  return configOptionLabel(`sampling.${key}`, String(value), english, family);
}
export function axisChoiceValues(key: AxisKey, values: AxisValue[], family: string, current: readonly string[] = []): AxisValue[] {
  return key === 'scheduler' ? samplingSchedulerOptions(values.map(String), family, current) : values;
}
export function axisCount(axes: (XyzAxis | null | undefined)[]) {
  return axes.reduce((total, axis) => total * (axis ? axis.values.length : 1), 1);
}

/** Runs of one version name their products alike, so a choice spanning several runs names the run too. */
export function checkpointLabel(options: Pick<XyzOptions, 'checkpoints'>, checkpoint: XyzOptions['checkpoints'][number]) {
  const runs = new Set(options.checkpoints.map(cp => cp.job_id));
  return runs.size > 1 && checkpoint.job_name ? `${checkpoint.job_name} · ${checkpoint.name}` : checkpoint.name;
}
