import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { ArrowDown, ArrowRight, ChevronDown, Copy, Download, Grid2X2, Layers, Loader2, LocateFixed, Play, Undo2, X } from 'lucide-react';
import { apiClient, apiUrl } from '../../api/client';
import type { FamilyInfo } from '../../api/types';
import { EVENT_TYPES } from '../../events/eventTypes';
import { useEventStream } from '../../events/useEventStream';
import { formatApiError } from '../../utils/errors';
import { formatTime } from '../../utils/format';
import { configOptionLabel } from '../../utils/configPresentation';
import { FIELD_HELP } from '../../utils/fieldCopy';
import { contextHelp } from '../../utils/fieldContext';
import ConfigHelp from '../ConfigHelp';
import { useWorkspaceText } from '../../utils/workspaceText';
import StudioSelect from '../StudioSelect';
import CheckboxSelect from '../CheckboxSelect';
import Switch from '../Switch';
import GpuDevicePicker from '../GpuDevicePicker';
import { gpuDeviceLabel } from '../../utils/gpuDevices';
import Dialog from '../Dialog';
import { LazyImage } from '../Loading';
import { applyXyzUpdate, axisChoiceValues, axisCount, axisNames, checkpointLabel, choiceLabel, isActive, isWaiting, mergeXyzSnapshot, parseAxis, useStatusLabel, type AxisKey, type XyzAxis, type XyzOptions, type XyzProgressUpdate, type XyzRequest, type XyzTask, type SamplingValues } from './xyzTypes';
import XyzHistory from './XyzHistory';
import XyzProgress, { XyzPendingCell } from './XyzProgress';
import SampleLightbox from './SampleLightbox';
import { useGridImageFit } from './useGridImageFit';
import { useXyzResultNavigation } from './useXyzResultNavigation';
import './xyz-sampling.css';
import { SlidingIndicator } from '../motion';
import OverflowStrip from '../OverflowStrip';
import ReferenceImageInput from '../ReferenceImageInput';

const imageUrl = (url: string) => url.startsWith('/api/') ? apiUrl(url.slice(4)) : url;
type AxisDraft = { key: AxisKey; raw: string };
const INITIAL_WEIGHTS = 12;
const sourceRun = (options: XyzOptions) => options.source_job_id ?? options.checkpoints[0]?.job_id;
/** The source run's own products; the other runs of its version are one level down in the picker. */
const ownCheckpoints = (options: XyzOptions) => options.checkpoints.filter(cp => !cp.job_id || cp.job_id === sourceRun(options));
const initialAxis = (options: XyzOptions): AxisDraft => options.training_task === 'slider' && options.axes.some(axis => axis.key === 'adapter_scale')
  ? { key: 'adapter_scale', raw: '-1, 0, 1' }
  : ownCheckpoints(options).length > 1
  // The first dozen are ticked to start with; any number can be compared.
  ? { key: 'checkpoint', raw: ownCheckpoints(options).slice(0, INITIAL_WEIGHTS).map(cp => cp.id).join(', ') }
  : { key: 'steps', raw: [Math.max(1, options.defaults.steps - 5), options.defaults.steps, options.defaults.steps + 5].join(', ') };

function compatibleValues(values: SamplingValues, options: XyzOptions): SamplingValues {
  values = { ...values, adapter_merge_dtype: values.adapter_merge_dtype || 'auto' };
  if (options.training_mode !== 'full') return values;
  return { ...values, sampling_model_id: null, adapter_scale: 1,
    checkpoint_id: options.checkpoints.some(cp => cp.id === values.checkpoint_id)
      ? values.checkpoint_id : ownCheckpoints(options)[0]?.id || null };
}
function compatibleDrafts(drafts: (AxisDraft | null)[], options: XyzOptions) {
  const result = drafts.map(draft => {
    if (!draft || !options.axes.some(axis => axis.key === draft.key)) return null;
    if (draft.key !== 'checkpoint') return draft;
    const ids = parseAxis(draft.key, draft.raw).values.filter(id => options.checkpoints.some(cp => cp.id === id));
    return ids.length ? { ...draft, raw: ids.join(', ') } : null;
  });
  if (!result[0]) {
    result[0] = initialAxis(options);
    for (let index = 1; index < result.length; index++) if (result[index]?.key === result[0].key) result[index] = null;
  }
  return result;
}

function AxisEditor({ position, draft, onChange, options, used, disabled, weights }: { position: 'X' | 'Y' | 'Z'; draft: AxisDraft | null; onChange: (draft: AxisDraft | null) => void; options: XyzOptions; used: AxisKey[]; disabled: boolean; weights: string[] }) {
  const text = useWorkspaceText();
  const name = (key: AxisKey) => key === 'checkpoint' && options.training_mode === 'full' ? text('模型检查点', 'Model checkpoint') : text(...axisNames[key]);
  const title = position === 'X' ? text('X · 横向比较', 'X · Columns') : position === 'Y' ? text('Y · 纵向比较', 'Y · Rows') : text('Z · 分页比较', 'Z · Pages');
  const icon = position === 'X' ? <ArrowRight size={14}/> : position === 'Y' ? <ArrowDown size={14}/> : <Layers size={14}/>;
  const english = text('zh', 'en') === 'en';
  const current = options.axes.find(axis => axis.key === draft?.key);
  const selectedValues = draft ? parseAxis(draft.key, draft.raw).values.map(String) : [];
  const choices = draft?.key === 'checkpoint' ? options.checkpoints.map(cp => ({ value: cp.id, label: checkpointLabel(options, cp) })) : current?.values && axisChoiceValues(current.key, current.values, options.family, selectedValues).map(value => ({ value: String(value), label: choiceLabel(current.key, value, english, options.family) }));
  const values = selectedValues;
  return <fieldset className="xyz-axis" disabled={disabled}>
    <legend>{icon}{title}</legend>
    <StudioSelect aria-label={title} disabled={disabled} value={draft?.key || ''} onValueChange={value => {
      if (!value) { onChange(null); return; }
      const key = value as AxisKey;
      const axis = options.axes.find(item => item.key === key);
      const defaults = key === 'seed' ? [-1] : key === 'checkpoint' ? (weights.length > 1 ? weights : ownCheckpoints(options).slice(0, 3).map(cp => cp.id)) : (axis?.values && axisChoiceValues(key, axis.values, options.family).slice(0, 3)) || (key === 'steps' ? [8, 16, 24] : key === 'adapter_scale' ? options.training_task === 'slider' ? [-1, 0, 1] : [0.6, 0.8, 1] : key === 'cfg' ? [1, 3, 5] : [1, 3]);
      onChange({ key, raw: defaults.join(', ') });
    }} options={[...(position !== 'X' ? [{ value: '', label: text('不使用', 'Off') }] : []), ...options.axes.map(axis => ({ value: axis.key, label: name(axis.key),
      // Weights move to this axis from another one; they are chosen once, in the setup above.
      disabled: axis.key === 'checkpoint' ? !options.checkpoints.length : used.includes(axis.key) }))]}/>
    {draft && (draft.key === 'checkpoint' ? <p className="xyz-axis-note">{text(`逐个对比上方“${name('checkpoint')}”中勾选的 ${values.length} 个权重。`, `Compares the ${values.length} weights ticked in “${name('checkpoint')}” above.`)}</p>
      : choices ? <div className="xyz-axis-values"><span>{text('勾选要对比的取值', 'Tick the values to compare')}</span><CheckboxSelect aria-label={`${title} · ${text('取值', 'Values')}`} disabled={disabled}
        values={values} options={choices} onValuesChange={next => onChange({ ...draft, raw: next.join(', ') })}/></div>
      : <label className="xyz-axis-values"><span>{text('按顺序填写，用逗号分隔', 'Enter values in order, separated by commas')}</span><input aria-label={`${title} · ${text('取值', 'Values')}`} value={draft.raw} onChange={event => onChange({ ...draft, raw: event.target.value })}/></label>)}
  </fieldset>;
}

export default function XyzSampling({ sourceJobId, readOnly = false, initialTaskId }: { sourceJobId: string; readOnly?: boolean; initialTaskId?: string }) {
  return <SamplingWorkspace key={sourceJobId} sourceJobId={sourceJobId} readOnly={readOnly} initialTaskId={initialTaskId}/>;
}

function SamplingWorkspace({ sourceJobId, readOnly, initialTaskId }: { sourceJobId: string; readOnly: boolean; initialTaskId?: string }) {
  const text = useWorkspaceText();
  const english = text('zh', 'en') === 'en';
  const location = useLocation();
  const [options, setOptions] = React.useState<XyzOptions | null>(null);
  const [values, setValues] = React.useState<SamplingValues | null>(null);
  const [seedDraft, setSeedDraft] = React.useState<string | null>(null);
  const [drafts, setDrafts] = React.useState<(AxisDraft | null)[]>([null, null, null]);
  const [history, setHistory] = React.useState<XyzTask[]>([]);
  const [selected, setSelected] = React.useState(initialTaskId || '');
  const [error, setError] = React.useState('');
  const [loading, setLoading] = React.useState(true);
  const [submitting, setSubmitting] = React.useState(false);
  const [gpuDevices, setGpuDevices] = React.useState<string[]>([]);
  const [gpuValid, setGpuValid] = React.useState(true);
  const [page, setPage] = React.useState(0);
  const [previewSelection, setPreview] = React.useState<{ taskId: string; cellIndex: number } | null>(null);
  const [revision, setRevision] = React.useState(0);
  const [collapsed, setCollapsed] = React.useState(false);
  const task = history.find(item => item.id === selected);
  // The comparison the button stands for while one is drawn or waits: the one being drawn first.
  const active = history.find(item => isActive(item) && !isWaiting(item)) || history.find(isActive);
  const locked = readOnly || submitting;
  const fullModel = options?.training_mode === 'full';
  const editing = options?.training_task === 'edit';
  const referenceMissing = editing && !(values?.reference_images?.length === 1 && values.reference_images[0].trim());
  const name = (key: AxisKey) => key === 'checkpoint' && fullModel ? text('模型检查点', 'Model checkpoint') : text(...axisNames[key]);
  const source = `/jobs/${encodeURIComponent(sourceJobId)}/xyz`;
  const displayValue = (axis: XyzAxis | null | undefined, value: string | number | null) => {
    const checkpoint = axis?.key === 'checkpoint' ? options?.checkpoints.find(cp => cp.id === value) : undefined;
    if (checkpoint && options) return checkpointLabel(options, checkpoint);
    return axis && value != null && ['sampler', 'scheduler', 'noise'].includes(axis.key) ? choiceLabel(axis.key, value, english, options?.family) : String(value ?? '');
  };
  // Products from every run of the version are picked run first, then product.
  const runs = options ? [...new Map(options.checkpoints.map(cp => [cp.job_id || '', cp.job_name || ''])).entries()].map(([value, label]) => ({ value, label: value === sourceRun(options) ? text(`${label}（来源任务）`, `${label} (source run)`) : label })) : [];
  const weightOptions = options ? options.checkpoints.map(cp => ({ value: cp.id, label: cp.name, displayLabel: runs.length > 1 ? checkpointLabel(options, cp) : undefined, group: cp.job_id || '' })) : [];

  React.useLayoutEffect(() => {
    if (!initialTaskId) return;
    setSelected(initialTaskId);
    setPage(0);
    setPreview(null);
  }, [initialTaskId]);

  React.useEffect(() => {
    const controller = new AbortController(); setLoading(true); setError('');
    void Promise.all([apiClient.get<XyzOptions>(`${source}/options`, { signal: controller.signal, silent: true }), apiClient.get<XyzTask[]>(source, { signal: controller.signal, silent: true })]).then(([next, rows]) => {
      if (controller.signal.aborted) return;
      if (next.training_mode === 'full') next = { ...next, axes: next.axes.filter(axis => axis.key !== 'adapter_scale'), sampling_models: [] };
      setOptions(next); setValues(previous => compatibleValues(previous || next.defaults, next));
      setDrafts(previous => compatibleDrafts(previous, next));
      setHistory(rows);
      setSelected(previous => previous === initialTaskId || rows.some(row => row.id === previous) ? previous : rows[0]?.id || '');
      if (!revision) setCollapsed(rows.length > 0);
    }).catch(err => { if (!controller.signal.aborted) setError(formatApiError(err)); }).finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [source, revision, initialTaskId]);

  // The source model and this machine decide what the compatibility help says, as on the training page.
  const [family, setFamily] = React.useState<FamilyInfo>();
  const familyName = options?.family;
  React.useEffect(() => {
    if (!familyName) return;
    const controller = new AbortController();
    void apiClient.get<FamilyInfo[]>('/families', { signal: controller.signal, silent: true })
      .then(rows => { if (!controller.signal.aborted) setFamily(rows.find(row => row.name === familyName)); })
      .catch(() => { /* The general help stays. */ });
    return () => controller.abort();
  }, [familyName]);

  const activeIds = history.filter(isActive).map(item => item.id).sort().join(',');
  const [kick, setKick] = React.useState(0);
  const observed = React.useRef(new Map<string, number>());
  const readTask = React.useCallback(async (id: string, signal?: AbortSignal) => {
    const revision = observed.current.get(id);
    const snapshot = await apiClient.get<XyzTask>(`/xyz/${encodeURIComponent(id)}`, { signal, silent: true });
    return { snapshot, revision };
  }, []);
  const mergeTask = React.useCallback((row: XyzTask, reading: Awaited<ReturnType<typeof readTask>>) =>
    mergeXyzSnapshot(row, reading.snapshot, reading.revision !== observed.current.get(row.id)), []);
  React.useEffect(() => {
    if (!activeIds) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const updates = new Map((await Promise.all(activeIds.split(',').map(id => readTask(id, controller.signal)))).map(reading => [reading.snapshot.id, reading]));
        if (!controller.signal.aborted) {
          setHistory(previous => previous.map(row => {
            const reading = updates.get(row.id);
            return reading ? mergeTask(row, reading) : row;
          }));
          setError('');
        }
      } catch (err) { if (!controller.signal.aborted) setError(formatApiError(err)); }
      if (!controller.signal.aborted) timer = setTimeout(() => void poll(), 2000);
    };
    timer = setTimeout(() => void poll(), kick ? 0 : 700);
    return () => { controller.abort(); clearTimeout(timer); };
  }, [activeIds, kick, readTask, mergeTask]);
  // Progress arrives live; a finished image or a new status also fetches the images and the outcome at once.
  const patch = (id: string | undefined, fields: Parameters<typeof applyXyzUpdate>[1]) => {
    if (!id) return;
    const row = history.find(item => item.id === id);
    if (!row || !isActive(row)) return;
    observed.current.set(id, (observed.current.get(id) ?? 0) + 1);
    if ((fields.done != null && fields.done > row.done) || (fields.status && fields.status !== row.status)) setKick(value => value + 1);
    setHistory(previous => previous.map(item => item.id === id ? applyXyzUpdate(item, fields) : item));
  };
  const refresh = (id: string) => void readTask(id)
    .then(reading => setHistory(previous => previous.map(row => row.id === id ? mergeTask(row, reading) : row))).catch(() => { /* the next poll retries */ });
  useEventStream<XyzProgressUpdate & { job_id?: string }>(EVENT_TYPES.JOB_XYZ_PROGRESS, data =>
    patch(data.job_id, { phase: data.phase, done: data.done, total: data.total, cell_index: data.cell_index, sample_step: data.sample_step,
      sample_steps: data.sample_steps, sample_steps_per_second: data.sample_steps_per_second, eta_seconds: data.eta_seconds }));
  useEventStream<{ job_id?: string; phase?: string; wait_reason?: string }>(EVENT_TYPES.JOB_PHASE, data => patch(data.job_id, { phase: data.phase, wait_reason: data.wait_reason }));
  useEventStream<{ job_id?: string; status?: string }>(EVENT_TYPES.JOB_STATE, data => {
    const id = data.job_id;
    if (!id || !data.status) return;
    if (!history.some(row => row.id === id)) {
      // A comparison started elsewhere, such as a retry from the queue, joins the history once it is queued.
      if (isActive({ status: data.status })) void apiClient.get<XyzTask>(`/xyz/${encodeURIComponent(id)}`, { silent: true }).then(added => {
        if (added.source_job_id === sourceJobId) setHistory(previous => previous.some(row => row.id === added.id) ? previous : [added, ...previous].sort((a, b) => b.created_at - a.created_at));
      }).catch(() => { /* not a model test */ });
      return;
    }
    if (!isActive({ status: data.status })) refresh(id);
    else patch(id, { status: data.status });
  });

  const axes = drafts.map(draft => draft ? parseAxis(draft.key, draft.raw) : null);
  const weightAxis = drafts.findIndex(draft => draft?.key === 'checkpoint');
  const weights = weightAxis >= 0 ? (axes[weightAxis]?.values || []).map(String) : values?.checkpoint_id ? [values.checkpoint_id] : [];
  const selectedRuns = new Set(weights.map(id => options?.checkpoints.find(cp => cp.id === id)?.job_id)).size;
  const positionName = (index: number) => [text('X · 横向', 'X · columns'), text('Y · 纵向', 'Y · rows'), text('Z · 分页', 'Z · pages')][index];
  /** None is the base model alone, one is fixed, several are compared along an axis (Y, then Z, unless one already holds them). */
  const chooseWeights = (ids: string[]) => {
    if (!options) return;
    setValues(previous => previous && { ...previous, checkpoint_id: ids[0] || null });
    setDrafts(previous => {
      const current = previous.findIndex(draft => draft?.key === 'checkpoint');
      if (ids.length < 2) {
        if (current < 0) return previous;
        const next = previous.map(draft => draft?.key === 'checkpoint' ? null : draft);
        if (!next[0]) next[0] = initialAxis({ ...options, checkpoints: [] });
        return next;
      }
      const target = current >= 0 ? current : previous[1] == null ? 1 : previous[2] == null ? 2 : 2;
      return previous.map((draft, index) => index === target ? { key: 'checkpoint', raw: ids.join(', ') } : draft);
    });
  };
  const changeAxis = (index: number, draft: AxisDraft | null) => setDrafts(previous => {
    const next = previous.map((value, other) => other === index ? draft : draft?.key === 'checkpoint' && value?.key === 'checkpoint' ? null : value);
    // The weights may leave X; X always compares something.
    if (!next[0] && options) next[0] = initialAxis({ ...options, checkpoints: [] });
    return next;
  });
  const count = axisCount(axes);
  const axisInvalid = !axes[0] || axes.some(axis => axis && (!options?.axes.some(option => option.key === axis.key) || !axis.values.length || axis.values.some(value => typeof value === 'number' && !Number.isFinite(value))));
  const checkpointMissing = fullModel && !options?.checkpoints.some(cp => cp.id === values?.checkpoint_id);
  const overLimit = count > (options?.limits.max_cells || 64);
  const update = <K extends keyof SamplingValues>(key: K, value: SamplingValues[K]) => setValues(previous => previous && { ...previous, [key]: value });
  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!values || !axes[0] || axisInvalid || checkpointMissing || overLimit || locked || !gpuValid || active || referenceMissing) return;
    setSubmitting(true); setError('');
    try {
      const request: XyzRequest = { ...values, name: text('模型测试', 'Model testing'), gpu_devices: gpuDevices, x: axes[0], y: axes[1], z: axes[2] };
      const created = await apiClient.post<XyzTask>(source, request, { silent: true });
      setHistory(previous => [created, ...previous]); setSelected(created.id); setPage(0); setCollapsed(true);
    } catch (err) { setError(formatApiError(err)); }
    finally { setSubmitting(false); }
  };
  const [cancelling, setCancelling] = React.useState('');
  const [deleting, setDeleting] = React.useState<XyzTask | null>(null);
  const [deleteBusy, setDeleteBusy] = React.useState(false);
  const [deleteError, setDeleteError] = React.useState('');
  const remove = async () => {
    if (!deleting) return;
    setDeleteBusy(true); setDeleteError('');
    try {
      await apiClient.delete(`/xyz/${encodeURIComponent(deleting.id)}`, { silent: true });
      const remaining = history.filter(row => row.id !== deleting.id);
      setHistory(previous => previous.filter(row => row.id !== deleting.id));
      if (selected === deleting.id) { setSelected(remaining[0]?.id || ''); setPage(0); setPreview(null); }
      setDeleting(null);
    } catch (failure) { setDeleteError(formatApiError(failure)); }
    finally { setDeleteBusy(false); }
  };
  const cancel = async (item: XyzTask) => {
    setCancelling(item.id); setError('');
    try { const updated = await apiClient.post<XyzTask>(`/xyz/${encodeURIComponent(item.id)}/cancel`, {}, { silent: true }); setHistory(previous => previous.map(row => row.id === item.id ? updated : row)); }
    catch (err) { setError(formatApiError(err)); } finally { setCancelling(''); }
  };
  const statusLabel = useStatusLabel();
  const request = task?.request;
  const xValues = request?.x.values || [];
  const yValues = request?.y?.values || [null];
  const zValues = request?.z?.values || [null];
  // A single value on X is already in the setup; axis names head the grid only where values differ.
  const columnHeads = xValues.length > 1;
  const rowHeads = !!request?.y;
  const cells = new Map((task?.manifest?.cells || []).filter(cell => cell.z === page).map(cell => [`${cell.x}:${cell.y}`, cell]));
  const grid = task?.manifest?.grids.find(item => item.z === page);
  const gridViewport = useGridImageFit(`${task?.id}:${columnHeads}:${rowHeads}:${page}`);
  const previewCells = history.flatMap(batch => [...batch.manifest.cells].sort((a, b) => a.index - b.index).map(cell => ({ task: batch, cell })));
  const navigation = useXyzResultNavigation(gridViewport, task, page, setPage, !!previewSelection);
  const jumpLabel = navigation.back ? text('回刚才', 'Go back') : text('跳到最新', 'Jump to latest');
  const resumeLabel = text('恢复跟随', 'Resume follow');
  const reuseLabel = text('复用参数', 'Reuse settings');
  const downloadLabel = text('下载本页网格', 'Download grid');
  const previewIndex = previewCells.findIndex(item => item.task.id === previewSelection?.taskId && item.cell.index === previewSelection.cellIndex);
  const preview = previewCells[previewIndex]?.cell;
  const previewRequest = previewCells[previewIndex]?.task.request;
  const closePreview = React.useCallback(() => {
    const target = gridViewport.current?.querySelector<HTMLButtonElement>(`button[data-cell-index="${previewSelection?.cellIndex}"]`) || gridViewport.current;
    setPreview(null);
    // Crossing batches can remove the button that originally opened the viewer.
    window.requestAnimationFrame(() => { if (target?.isConnected && document.activeElement === document.body) target.focus(); });
  }, [gridViewport, previewSelection]);
  // Keep the current image as batches arrive; close it when that image is removed.
  React.useEffect(() => {
    if (previewSelection && previewIndex < 0) closePreview();
  }, [previewSelection, previewIndex, closePreview]);
  const navigatePreview = (index: number) => {
    const item = previewCells[index];
    if (item) { setPreview({ taskId: item.task.id, cellIndex: item.cell.index }); setSelected(item.task.id); setPage(item.cell.z); }
  };
  const reuse = () => {
    if (!request || !options || locked) return;
    const { x, y, z, gpu_devices, ...fixed } = request;
    setGpuDevices(gpu_devices || []);
    delete fixed.name;
    setSeedDraft(null);
    // Comparisons from before the choice drew their noise the ComfyUI way.
    setValues(compatibleValues({ ...fixed, noise: fixed.noise || 'comfyui' }, options));
    setDrafts(compatibleDrafts([x, y, z].map(axis => axis ? { key: axis.key, raw: axis.values.join(', ') } : null), options));
    setCollapsed(false);
    setError('');
  };

  const noiseOptions = options?.axes.find(axis => axis.key === 'noise')?.values?.map(String);
  const noiseHelp = (family && contextHelp('sampling.noise', { family, config: { training: { mode: options?.training_mode } }, english }, noiseOptions)) || text(...FIELD_HELP['sampling.noise']);

  if (!options || !values) return <div className="xyz-loading">{loading ? <><Loader2 size={20} className="animate-spin"/>{text('读取采样配置…', 'Loading sampling setup…')}</> : <><p role="alert">{error}</p><button type="button" className="ui-btn ui-btn-sm" onClick={() => setRevision(value => value + 1)}>{text('重试', 'Retry')}</button></>}</div>;
  return <section className="xyz-workspace" aria-label={text('模型测试', 'Model testing')}>
    {error && <div className="results-error" role="alert">{error}<button type="button" className="ui-btn ui-btn-quiet ui-btn-sm ui-btn-icon" onClick={() => setError('')} aria-label={text('关闭错误提示', 'Dismiss error')}><X size={14}/></button></div>}
    <div className="xyz-layout" data-history={history.length > 0 || undefined}>
      <form className="xyz-form" data-collapsed={collapsed} onSubmit={event => void submit(event)}>
        <header><Grid2X2 size={17}/><h3>{text('对比设置', 'Comparison setup')}</h3><span>{options.family.toUpperCase()}</span><button className="ui-link xyz-settings-toggle" type="button" aria-expanded={!collapsed} onClick={() => setCollapsed(value => !value)}>{collapsed ? text('展开设置', 'Show settings') : text('收起设置', 'Hide settings')}<ChevronDown size={14}/></button></header>
        <div className="xyz-form-body">
          <GpuDevicePicker value={gpuDevices} onChange={setGpuDevices} disabled={locked} onValidityChange={setGpuValid}/>
          <fieldset className="xyz-section" disabled={locked}>
            {!fullModel && <><label><span>{text('采样底模', 'Sampling base model')}</span><StudioSelect aria-label={text('采样底模', 'Sampling base model')} disabled={locked} value={values.sampling_model_id || ''} options={[{ value: '', label: text('沿用本次训练底模', 'Use training base model') }, ...options.sampling_models.map(model => ({ value: model.id, label: model.name }))]} onValueChange={value => {
              const turbo = options.sampling_models.find(model => model.id === value)?.variant === 'turbo';
              setValues(previous => previous && { ...previous, sampling_model_id: value || null, steps: turbo ? 8 : options.defaults.steps, cfg: turbo ? 0 : options.defaults.cfg, shift: null });
              if (drafts[0]?.key === 'steps') setDrafts(previous => [{ key: 'steps', raw: turbo ? '4, 8, 12' : initialAxis({ ...options, checkpoints: [] }).raw }, previous[1], previous[2]]);
            }}/></label>
            <Link className="ui-link xyz-model-link" to={`/settings/environment?tab=models&family=${encodeURIComponent(options.family)}`} state={{ backgroundLocation: location }}>{text('管理与下载模型', 'Manage & download models')}<ArrowRight size={12}/></Link></>}
            <div className="xyz-weights"><span id="xyz-weights-label">{fullModel ? text('全量模型检查点', 'Full model checkpoint') : text('训练权重', 'Trained checkpoint')}</span>
              <CheckboxSelect aria-label={text('对比使用的训练权重', 'Checkpoints for comparison')} aria-describedby="xyz-weights-note" searchable rangeSelection disabled={locked || !options.checkpoints.length}
                placeholder={fullModel ? text('请选择检查点', 'Choose a checkpoint') : text('不加载训练权重（只看底模）', 'No trained weights (base model only)')}
                values={weights} options={weightOptions} groups={runs} onValuesChange={chooseWeights}/>
              <small id="xyz-weights-note">{weights.length > 1 ? (selectedRuns > 1
                ? text(`${weights.length} 个权重（来自 ${selectedRuns} 个训练任务）放在 ${positionName(weightAxis)} 逐个对比；可在下方把“${name('checkpoint')}”换到其他轴。`, `${weights.length} weights from ${selectedRuns} runs are compared along ${positionName(weightAxis)}; move “${name('checkpoint')}” to another axis below.`)
                : text(`${weights.length} 个权重放在 ${positionName(weightAxis)} 逐个对比；可在下方把“${name('checkpoint')}”换到其他轴。`, `${weights.length} weights are compared along ${positionName(weightAxis)}; move “${name('checkpoint')}” to another axis below.`))
                : weights.length === 1 ? text('勾选多个权重即可逐个对比。', 'Tick several weights to compare them.')
                  : fullModel ? text('全量训练需要选择一个检查点。', 'Full training needs a checkpoint.') : text('未勾选时只用底模生成，便于和训练前对比。', 'With none ticked, only the base model is used — useful to compare with before training.')}
                {runs.length > 1 && text(` 本版本 ${runs.length} 个训练任务的产物都可以选。`, ` Products of all ${runs.length} runs in this version can be picked.`)}
                {!!options.excluded_jobs?.length && text(` ${options.excluded_jobs.map(job => `“${job.name}”`).join('、')}的底模或训练方式不同，没有列出。`, ` ${options.excluded_jobs.map(job => `“${job.name}”`).join(', ')} use another base model or training mode and are not listed.`)}</small>
            </div>
            <label><span>{text('提示词', 'Prompt')}</span><textarea aria-label={text('模型测试提示词', 'Model testing prompt')} required rows={3} value={values.prompt} onChange={event => update('prompt', event.target.value)}/></label>
            {(editing || !!values.reference_images?.length) && <div className="xyz-weights">
              <span>{text('参考图片', 'Reference image')}<ConfigHelp label={text('参考图片说明', 'Reference image help')}>{text('选择训练服务所在电脑上的一张图片，与编辑指令一起作为本次对比的输入。所有对比格使用同一张参考图。', 'Choose one image on the training server to use with the editing instruction. All comparison cells use the same reference image.')}</ConfigHelp></span>
              <ReferenceImageInput value={values.reference_images || []} disabled={locked} onChange={images => update('reference_images', images)}/>
            </div>}
          </fieldset>
          <div className="xyz-axes">{(['X', 'Y', 'Z'] as const).map((position, index) => <AxisEditor key={position} position={position} draft={drafts[index]} options={options} disabled={locked} weights={weights} used={drafts.filter((_, other) => other !== index).flatMap(draft => draft ? [draft.key] : [])} onChange={draft => changeAxis(index, draft)}/>)}</div>
          <details className="xyz-settings"><summary>{text('固定参数', 'Fixed parameters')}<span>{values.width} × {values.height} · Seed {values.seed === -1 ? text('随机', 'Random') : values.seed}</span></summary><fieldset className="xyz-fields" disabled={locked}>
            {(['width', 'height', 'seed', 'steps', 'cfg', 'adapter_scale'] as const).filter(key => !fullModel || key !== 'adapter_scale').map(key => <label key={key}><span>{key === 'width' ? text('宽度', 'Width') : key === 'height' ? text('高度', 'Height') : name(key)}{key === 'seed' && <ConfigHelp label={text('随机种子说明', 'Seed help')}>{text('控制测试图的初始噪声。固定数值便于在相同条件下比较模型和参数；设为 -1 随机，每次新测试选择一个种子，同一测试共用。', 'Controls the initial noise in test images. A fixed value helps compare models and parameters under the same conditions; -1 chooses one random seed shared by each new test.')}</ConfigHelp>}</span><input aria-label={`${text('固定', 'Fixed')} ${key}`} type="number" min={key === 'adapter_scale' ? -4 : key === 'seed' ? -1 : key === 'cfg' ? 0 : 1} step={key === 'cfg' || key === 'adapter_scale' ? 0.1 : 1} required disabled={axes.some(axis => axis?.key === key)} value={key === 'seed' ? seedDraft ?? values.seed : values[key]} onChange={event => {
              const raw = event.target.value;
              if (key === 'seed') setSeedDraft(raw);
              if (key !== 'seed' || raw !== '') update(key, Number(raw));
            }}/></label>)}
            {(['sampler', 'scheduler', 'noise'] as const).map(key => <label key={key}><span>{name(key)}{key === 'noise' && <ConfigHelp label={text('采样兼容模式说明', 'Sampling compatibility help')}>{noiseHelp}</ConfigHelp>}</span><StudioSelect aria-label={`${text('固定', 'Fixed')} ${name(key)}`} disabled={locked || axes.some(axis => axis?.key === key)} value={values[key]} options={axisChoiceValues(key, options.axes.find(axis => axis.key === key)?.values || [values[key]], options.family, [values[key]]).map(value => ({ value: String(value), label: choiceLabel(key, value, english, options.family) }))} onValueChange={value => update(key, value)}/></label>)}
            {!fullModel && (values.noise === 'comfyui' || axes.some(axis => axis?.key === 'noise' && axis.values.includes('comfyui'))) && <label><span>{text('适配器融合精度', 'Adapter merge precision')}<ConfigHelp label={text('适配器融合精度说明', 'Adapter merge precision help')}>{text(...FIELD_HELP['sampling.adapter_merge_dtype'])}</ConfigHelp></span><StudioSelect aria-label={text('固定 适配器融合精度', 'Fixed Adapter merge precision')} disabled={locked} value={values.adapter_merge_dtype || 'auto'} options={['auto', 'bf16', 'fp16', 'fp32'].map(value => ({ value, label: text(configOptionLabel('sampling.adapter_merge_dtype', value), configOptionLabel('sampling.adapter_merge_dtype', value, true)) }))} onValueChange={value => update('adapter_merge_dtype', value as SamplingValues['adapter_merge_dtype'])}/></label>}
            <label className="xyz-span"><span>{text('负面提示词', 'Negative prompt')}</span><textarea rows={2} value={values.negative} onChange={event => update('negative', event.target.value)}/></label>
          </fieldset></details>
        </div>
        <footer><p className={axisInvalid || checkpointMissing || overLimit ? 'xyz-invalid' : ''} aria-live="polite">{checkpointMissing ? (options.checkpoints.length ? text('请选择要测试的模型检查点', 'Choose a model checkpoint to test') : text('当前训练尚未保存模型检查点，保存后才能生成对比图', 'Save a model checkpoint before generating a comparison')) : axisInvalid ? text('请填写有效的轴取值', 'Enter valid axis values') : overLimit ? text(`一次最多 ${options.limits.max_cells} 张，请减少取值`, `Maximum ${options.limits.max_cells} cells per comparison`) : text(`${axes[0]?.values.length || 0} 列 × ${axes[1]?.values.length || 1} 行 × ${axes[2]?.values.length || 1} 页，共 ${count} 张`, `${count} images · ${axes[0]?.values.length || 0} columns × ${axes[1]?.values.length || 1} rows × ${axes[2]?.values.length || 1} pages`)}</p>
          {active ? <GenerateBusyButton task={active} cancelling={cancelling === active.id} disabled={readOnly} onCancel={() => void cancel(active)}/>
            : <button className="ui-btn ui-btn-primary ui-btn-block" type="submit" disabled={locked || axisInvalid || checkpointMissing || overLimit || !gpuValid || !values.prompt.trim() || referenceMissing}>{submitting ? <><Loader2 size={15} className="animate-spin"/>{text('提交中…', 'Submitting…')}</> : <><Play size={15}/>{text('生成对比图', 'Generate comparison')}</>}</button>}
        </footer>
      </form>
      <div className="xyz-results">
        {task ? <>
          <header className="xyz-result-header">
            {isActive(task) ? <XyzProgress task={task}/> : <div className="xyz-result-title"><span className="task-status" data-status={task.status}><span className="task-status-dot" aria-hidden="true"/>{statusLabel(task.status)}</span>
              <strong>{formatTime(task.created_at)}</strong>
              <span>{[`${request?.width} × ${request?.height}`, text(`${task.total} 张`, `${task.total} images`), request && ![request.x, request.y, request.z].some(axis => axis?.key === 'seed') && `Seed ${request.seed}`, request?.gpu_devices?.length ? request.gpu_devices.map(gpuDeviceLabel).join(', ') : ''].filter(Boolean).join(' · ')}</span></div>}
            <div className="xyz-result-actions">
              <div className="xyz-result-action-group">
                <Switch className="studio-switch-small xyz-follow" checked={navigation.following} onCheckedChange={navigation.toggleFollow} disabled={!navigation.following && !isActive(task)}>{text('跟随', 'Follow')}</Switch>
                {navigation.paused && <ResultAction label={resumeLabel}>
                  <button type="button" className="ui-btn ui-btn-quiet ui-btn-sm ui-btn-icon" onClick={() => navigation.toggleFollow(true)} aria-label={resumeLabel}><Play size={14} aria-hidden="true"/></button>
                </ResultAction>}
                <ResultAction label={jumpLabel}>
                  <button type="button" className="ui-btn ui-btn-sm ui-btn-icon" disabled={!navigation.canJump} onClick={navigation.jump} aria-label={jumpLabel}>
                    {navigation.back ? <Undo2 size={14} aria-hidden="true"/> : <LocateFixed size={14} aria-hidden="true"/>}
                  </button>
                </ResultAction>
              </div>
              <div className="xyz-result-action-group xyz-result-file-actions">
                <ResultAction label={reuseLabel}>
                  <button type="button" className="ui-btn ui-btn-sm ui-btn-icon" disabled={locked} onClick={reuse} aria-label={reuseLabel}><Copy size={14} aria-hidden="true"/></button>
                </ResultAction>
                {grid && <ResultAction label={downloadLabel}>
                  <a className="ui-btn ui-btn-sm ui-btn-icon" href={imageUrl(grid.url)} download target="_blank" rel="noopener noreferrer" aria-label={downloadLabel}><Download size={14} aria-hidden="true"/></a>
                </ResultAction>}
              </div>
            </div>
          </header>
          {!!request?.reference_images?.length && <details className="xyz-result-location"><summary>{text('参考图片', 'Reference image')}</summary>{request.reference_images.map((path, index) => <code key={`${index}:${path}`}>{path}</code>)}</details>}
          {task.error && <p role="alert" className="xyz-task-error">{task.error}</p>}
          {request?.z && <OverflowStrip className="xyz-pages ui-tabs" containerClassName="xyz-pages-strip" role="navigation" label={text('Z 轴分页', 'Z axis pages')} activeKey={page}>{zValues.map((value, index) => <button key={index} type="button" aria-current={page === index ? 'page' : undefined} onClick={() => { navigation.pause(); setPage(index); }}>{name(request.z!.key)} · {displayValue(request.z, value)}</button>)}<SlidingIndicator className="ui-tabs-indicator"/></OverflowStrip>}
          <div ref={gridViewport} className="xyz-grid-scroll" {...navigation.gridEvents} style={{ '--xyz-image-ratio': (request?.width || 1) / (request?.height || 1) } as React.CSSProperties} tabIndex={0} aria-label={text('对比网格，可横向滚动查看所有列', 'Comparison grid, scroll horizontally for all columns')}>
            <table className="xyz-grid" style={{ minWidth: (rowHeads ? 88 : 0) + xValues.length * 150 }}>
              {rowHeads && <colgroup><col className="xyz-axis-gutter"/><col className="xyz-row-gutter"/></colgroup>}
              <colgroup span={xValues.length}/>
              {request && columnHeads && <thead>
                <tr>{rowHeads && <td colSpan={2}/>}<th scope="colgroup" colSpan={xValues.length} className="xyz-axis-x">{name(request.x.key)} <ArrowRight size={11} aria-hidden="true"/></th></tr>
                <tr>
                  {rowHeads && <td colSpan={2}/>}
                  {xValues.map((value, x) => <th scope="col" key={x} title={displayValue(request.x, value)}>{displayValue(request.x, value)}</th>)}
                </tr>
              </thead>}
              <tbody>{yValues.map((value, y) => <tr key={y}>
                {request?.y && y === 0 && <th scope="rowgroup" rowSpan={yValues.length} className="xyz-axis-y"><span title={name(request.y.key)}>{name(request.y.key)} <ArrowDown size={11} aria-hidden="true"/></span></th>}
                {rowHeads && <th scope="row" className="xyz-row-head" title={displayValue(request?.y, value)}>{displayValue(request?.y, value)}</th>}
                {xValues.map((_, x) => {
                  const cell = cells.get(`${x}:${y}`);
                  const index = (page * yValues.length + y) * xValues.length + x;
                  const drawing = isActive(task) && !isWaiting(task) && index === (task.cell_index ?? task.done);
                  return <td key={x}>{cell ? <button type="button" className="xyz-cell" data-cell-index={cell.index} onClick={() => { navigation.pause(); setPreview({ taskId: task.id, cellIndex: cell.index }); }} aria-label={text(`查看第 ${x + 1} 列第 ${y + 1} 行`, `View column ${x + 1}, row ${y + 1}`)}><LazyImage src={imageUrl(cell.url)} loading="lazy" alt={`${name(request!.x.key)} ${displayValue(request?.x, cell.x_value)}${request?.y ? `, ${name(request.y.key)} ${displayValue(request.y, cell.y_value)}` : ''}`} width={request?.width} height={request?.height}/></button> : <XyzPendingCell task={task} drawing={drawing}/>}</td>;
                })}
              </tr>)}</tbody>
            </table>
          </div>
        </> : <div className="xyz-empty"><Grid2X2 size={26} aria-hidden="true"/><span>{selected === initialTaskId
          ? loading ? text('正在读取模型测试任务…', 'Loading model test…') : text('找不到此模型测试任务', 'Model test not found')
          : text('还没有对比图', 'No comparisons yet')}</span></div>}
      </div>
      {history.length > 0 && <XyzHistory tasks={history} selected={selected} disabled={!!cancelling || deleteBusy} onSelect={id => { navigation.pause(); setSelected(id); setPage(0); }} onCancel={item => void cancel(item)} onDelete={item => { setDeleteError(''); setDeleting(item); }}/>}
    </div>
    {deleting && <Dialog title={text('删除模型测试', 'Delete model test')} closeDisabled={deleteBusy} onClose={() => setDeleting(null)}>
      <p>{text('删除这条记录及它生成的图片和网格？此操作无法撤销。', 'Delete this record and its generated images and grids? This cannot be undone.')}</p>
      {deleting.output_dir && <code className="xyz-delete-path">{deleting.output_dir}</code>}
      {deleteError && <p role="alert" className="xyz-task-error">{deleteError}</p>}
      <div className="task-actions"><button type="button" className="ui-btn" disabled={deleteBusy} onClick={() => setDeleting(null)}>{text('取消', 'Cancel')}</button><button type="button" className="ui-btn ui-btn-danger" disabled={deleteBusy} onClick={() => void remove()}>{deleteBusy ? text('正在删除…', 'Deleting…') : text('删除记录和图片', 'Delete record and images')}</button></div>
    </Dialog>}
    {preview && previewRequest && <SampleLightbox title={text('模型测试图片', 'Model test image')}
      sample={{ url: preview.url, prompt: previewRequest.prompt, seed: preview.seed, width: previewRequest.width, height: previewRequest.height }}
      position={previewIndex + 1} total={previewCells.length}
      details={[
        `${name(previewRequest.x.key)} · ${displayValue(previewRequest.x, preview.x_value)}`,
        ...(previewRequest.y ? [`${name(previewRequest.y.key)} · ${displayValue(previewRequest.y, preview.y_value)}`] : []),
        ...(previewRequest.z ? [`${name(previewRequest.z.key)} · ${displayValue(previewRequest.z, preview.z_value)}`] : []),
        `${preview.steps} ${text('步', 'steps')} · CFG ${preview.cfg}`,
        `${choiceLabel('sampler', preview.sampler, english, options.family)} / ${choiceLabel('scheduler', preview.scheduler, english, options.family)} · ${choiceLabel('noise', preview.noise || 'comfyui', english, options.family)}`,
        ...(!fullModel ? [`LoRA ${preview.adapter_scale}`] : []),
      ]}
      onPrevious={previewIndex > 0 ? () => navigatePreview(previewIndex - 1) : undefined}
      onNext={previewIndex + 1 < previewCells.length ? () => navigatePreview(previewIndex + 1) : undefined}
      onClose={closePreview}/>}
  </section>;
}

function ResultAction({ label, children }: { label: string; children: React.ReactNode }) {
  const [dismissedLabel, setDismissedLabel] = React.useState<string>();
  const reset = () => setDismissedLabel(undefined);
  return <span className="xyz-result-action" data-dismissed={dismissedLabel === label || undefined}
    onPointerEnter={reset} onFocus={reset} onKeyDown={event => { if (event.key === 'Escape') setDismissedLabel(label); }}>
    {children}
    <span className="xyz-result-action-tip" role="tooltip">{label}</span>
  </span>;
}

/** Shows that a comparison is drawn or waits; pointing at it turns it into the cancel button it is. */
function GenerateBusyButton({ task, cancelling, disabled, onCancel }: { task: XyzTask; cancelling: boolean; disabled: boolean; onCancel: () => void }) {
  const text = useWorkspaceText();
  const stopping = cancelling || task.status === 'cancelling';
  const status = stopping ? text('正在取消…', 'Cancelling…') : isWaiting(task) ? text('排队中', 'Queued')
    : task.total > 1 ? text(`生成中 ${task.done} / ${task.total}`, `Generating ${task.done} / ${task.total}`) : text('生成中', 'Generating');
  return <button type="button" className="ui-btn ui-btn-block xyz-generate" data-stopping={stopping || undefined} disabled={disabled || stopping}
    aria-label={stopping ? status : text('取消生成', 'Cancel generation')} title={stopping ? undefined : text('取消生成', 'Cancel generation')} onClick={onCancel}>
    <span className="xyz-generate-status"><Loader2 size={15} className="animate-spin" aria-hidden="true"/>{status}</span>
    <span className="xyz-generate-cancel" aria-hidden="true"><X size={15}/>{text('取消生成', 'Cancel generation')}</span>
  </button>;
}
