import { gpuMemoryDetails, formatGpuMemory } from '../../utils/gpuMemory';
import React from 'react';
import { Link, useLocation, useSearchParams } from 'react-router-dom';
import { Activity, Archive, ArchiveRestore, CircleAlert, Clock3, History, SlidersHorizontal, PauseCircle, Play, Search, RefreshCw, Trash2, Inbox, X } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { Job, JobListResponse, Project, QueueSettings } from '../../api/types';
import { isTtsJob } from '../../api/tts';
import { ttsAction, ttsJobError } from '../Tts/ttsJobActions';
import StudioSelect from '../../components/StudioSelect';
import PopoverDetails from '../../components/PopoverDetails';
import ConfigHelp from '../../components/ConfigHelp';
import ProgressBar from '../../components/ProgressBar';
import { useQueueDevices } from '../../api/hooks/useQueueDevices';
import { useTelemetryInterval } from '../../api/hooks/useTelemetryInterval';
import { gpuDeviceLabel } from '../../utils/gpuDevices';
import { useEventStream, useEventStreamReconnect } from '../../events/useEventStream';
import { EVENT_TYPES } from '../../events/eventTypes';
import { formatApiError } from '../../utils/errors';
import { jobModelTypeLabel, jobTypeLabel, mergeJobEvent, shortTime } from '../../utils/jobs';
import { useFamilies } from '../../api/hooks/useFamilies';
import { familyDisplayName, familySeriesName, trainingFamilyOptions } from '../../utils/trainingFamilies';
import { TTS_ENGINES, ttsEngineLabel } from '../../utils/ttsEngines';
import { useWorkspaceText } from '../../utils/workspaceText';
import { JobActions, JobContext, JobProgressSummary, JobStatus, type ContextJob } from './jobPresentation';
import JobDeleteDialog from './JobDeleteDialog';
import './queue.css';
import Switch from '../../components/Switch';
import { SlidingIndicator } from '../../components/motion';
import PageLocation from '../../components/PageLocation';
import OverflowStrip from '../../components/OverflowStrip';

const groups = ['active', 'waiting', 'history', 'failed', 'archive'] as const;
type Group = typeof groups[number];
const statuses = { active: ['running', 'pausing', 'cancelling', 'paused', 'interrupted'], waiting: ['queued', 'scheduled'], history: ['completed', 'cancelled'], failed: ['failed'], archive: ['completed', 'failed', 'cancelled'] };
const groupIcons = { active: Activity, waiting: Clock3, history: History, failed: CircleAlert, archive: Archive };

function DeviceCell({ job }: { job: Job }) {
  const text = useWorkspaceText();
  const waiting = job.status === 'queued' || job.status === 'scheduled';
  const lastUsed = (job.status === 'interrupted' || job.status === 'failed') && job.recovery?.worker_alive === false;
  const assigned = waiting ? [] : job.progress?.devices || [];
  const devices = assigned.length ? assigned : job.gpu_devices || [];
  if (!devices.length) return <span className="queue-muted">{waiting ? text('自动分配', 'Automatic') : '—'}</span>;
  return <><span className="queue-device-list">{devices.map(gpuDeviceLabel).join(', ')}</span><small>{assigned.length ? lastUsed ? text('上次使用', 'Last used') : text('已分配', 'Assigned') : text('申请', 'Requested')}</small></>;
}

function readQueueFilters(params: URLSearchParams) {
  const view = params.get('view') as Group;
  const group = view === 'history' && params.get('status') === 'failed' ? 'failed' : groups.includes(view) ? view : 'active';
  const page = Math.max(1, Math.floor(Number(params.get('page')) || 1));
  const pageSize = [20, 50, 100].includes(Number(params.get('size'))) ? Number(params.get('size')) : 20;
  const status = statuses[group].find(value => value === params.get('status')) || '', project = params.get('project_id') || '', type = params.get('type') || '', query = params.get('q') || '';
  const mode = params.get('training_mode');
  const modelType = params.get('model_type') || '';
  const trainingMode = type === 'train' && (mode === 'adapter' || mode === 'full') ? mode : '';
  return { view, group, page, pageSize, status, project, type, query, modelType, trainingMode };
}

export default function Queue() {
  const text = useWorkspaceText();
  const gpuStatus = useQueueDevices(useTelemetryInterval());
  const location = useLocation();
  const blocked = gpuStatus.snapshot?.blocked_reason;
  const [params, setParams] = useSearchParams();
  const { view, group, page, pageSize, status, project, type, query, modelType, trainingMode } =
    React.useMemo(() => readQueueFilters(params), [params]);
  const canArchive = group === 'history' || group === 'failed';
  const typeSelection = trainingMode ? `train:${trainingMode}` : type;
  const scope = JSON.stringify([group, page, pageSize, status, project, type, trainingMode, modelType, query]);
  const [loadedScope, setLoadedScope] = React.useState('');
  const [jobs, setJobs] = React.useState<ContextJob[]>([]);
  const [total, setTotal] = React.useState(0);
  const [counts, setCounts] = React.useState<Record<Group, number | null>>({ active: null, waiting: null, history: null, failed: null, archive: null });
  const [archived, setArchived] = React.useState<Job | null>(null);
  const [deleting, setDeleting] = React.useState<Job | null>(null);
  const [projects, setProjects] = React.useState<Project[]>([]);
  const [settings, setSettings] = React.useState<QueueSettings>({ held: false, max_concurrent: null, memory_admission: true });
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState('');
  const [settingBusy, setSettingBusy] = React.useState(false);
  const request = React.useRef<AbortController | null>(null);
  const countRequest = React.useRef<AbortController | null>(null);
  const refreshTimer = React.useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingActions = React.useRef(new Set<string>());
  const change = (patch: Record<string, string | null>, replace = false) => {
    const next = new URLSearchParams(params); next.delete('page');
    if (view === 'history' && group === 'failed') next.set('view', group);
    if (['history', 'failed', 'archive'].includes(patch.view || '') && next.get('type') === 'xyz') next.delete('type');
    Object.entries(patch).forEach(([key, value]) => value ? next.set(key, value) : next.delete(key)); setParams(next, { replace });
  };
  const fetchJobs = React.useCallback(async () => {
    request.current?.abort(); const controller = new AbortController(); request.current = controller; setLoading(true); setError('');
    try {
      const data = await apiClient.get<JobListResponse | ContextJob[]>('/jobs', { params: { group, page, page_size: pageSize, status: status || undefined, project_id: project || undefined, type: type || undefined, training_mode: trainingMode || undefined, model_type: modelType || undefined, q: query || undefined }, signal: controller.signal, silent: true });
      if (controller.signal.aborted) return;
      setJobs(Array.isArray(data) ? data : data.items); setLoadedScope(JSON.stringify([group, page, pageSize, status, project, type, trainingMode, modelType, query])); setTotal(Array.isArray(data) ? data.length : data.total);
    } catch (failure) { if (!controller.signal.aborted) setError(formatApiError(failure)); }
    finally { if (!controller.signal.aborted) setLoading(false); }
  }, [group, page, pageSize, status, project, type, trainingMode, modelType, query]);
  const fetchCounts = React.useCallback(async () => {
    countRequest.current?.abort(); const controller = new AbortController(); countRequest.current = controller;
    const results = await Promise.allSettled(groups.map(value => apiClient.get<JobListResponse>('/jobs', { params: { group: value, page_size: 1, project_id: project || undefined, type: type || undefined, training_mode: trainingMode || undefined, model_type: modelType || undefined, q: query || undefined }, signal: controller.signal, silent: true })));
    if (!controller.signal.aborted) setCounts(Object.fromEntries(results.map((result, index) => [groups[index], result.status === 'fulfilled' && !Array.isArray(result.value) ? result.value.total : null])) as Record<Group, number | null>);
  }, [project, type, trainingMode, modelType, query]);
  React.useEffect(() => { void fetchJobs(); return () => { request.current?.abort(); if (refreshTimer.current) clearTimeout(refreshTimer.current); }; }, [fetchJobs]);
  React.useEffect(() => { void fetchCounts(); return () => countRequest.current?.abort(); }, [fetchCounts]);
  React.useEffect(() => {
    const controller = new AbortController();
    void apiClient.get<Project[] | { items: Project[] }>('/projects', { signal: controller.signal, silent: true }).then(data => setProjects(Array.isArray(data) ? data : data.items || [])).catch(() => {});
    void apiClient.get<QueueSettings>('/queue/settings', { signal: controller.signal, silent: true }).then(setSettings).catch(failure => { if (!controller.signal.aborted) setError(formatApiError(failure)); });
    return () => { controller.abort(); if (refreshTimer.current) clearTimeout(refreshTimer.current); };
  }, []);
  const refresh = () => { void fetchJobs(); void fetchCounts(); gpuStatus.refresh(); };
  useEventStreamReconnect(refresh);
  const queueRefresh = () => { if (refreshTimer.current) clearTimeout(refreshTimer.current); refreshTimer.current = setTimeout(refresh, 180); };
  useEventStream(EVENT_TYPES.JOB_STATE, event => {
    request.current?.abort();
    setJobs(rows => rows.filter(job => !(group === 'failed' && job.id === event.job_id && event.status && event.status !== 'failed')).map(job => isTtsJob(job) && job.id === event.job_id ? { ...mergeJobEvent(job, event), allowed_actions: undefined, action_reasons: undefined } : job));
    queueRefresh();
  });
  useEventStream(EVENT_TYPES.QUEUE_CHANGED, () => {
    request.current?.abort();
    setJobs(rows => rows.map(job => isTtsJob(job) ? { ...job, allowed_actions: undefined, action_reasons: undefined } : job));
    queueRefresh();
  });
  useEventStream(EVENT_TYPES.JOB_STEP, event => setJobs(rows => rows.map(job => mergeJobEvent(job, event))));
  useEventStream(EVENT_TYPES.JOB_PHASE, event => setJobs(rows => rows.map(job => mergeJobEvent(job, event, 'phase'))));
  useEventStream(EVENT_TYPES.JOB_XYZ_PROGRESS, event => setJobs(rows => rows.map(job => mergeJobEvent(job, event))));
  const updateSettings = async (patch: Partial<QueueSettings>) => {
    setSettingBusy(true); setError('');
    try { setSettings(await apiClient.put<QueueSettings>('/queue/settings', patch, { silent: true })); }
    catch (failure) { setError(formatApiError(failure)); }
    finally { setSettingBusy(false); }
  };
  const updatePriority = async (job: Job, raw: string) => {
    if (pendingActions.current.has(job.id)) return;
    const permission = ttsAction(job, 'change_priority', text);
    if (!permission.allowed) { setError(permission.reason); return; }
    const priority = Number(raw); if (!raw.trim() || !Number.isSafeInteger(priority)) { setError(text('优先级必须是整数。', 'Priority must be an integer.')); return; }
    if (priority === job.priority) return;
    pendingActions.current.add(job.id);
    try { await apiClient.patch(`/jobs/${job.id}`, { priority }, { silent: true }); refresh(); }
    catch (failure) { setError(isTtsJob(job) ? ttsJobError(failure) : formatApiError(failure)); }
    finally { pendingActions.current.delete(job.id); }
  };
  // Archiving keeps files until the job is deleted in the archive.
  const archive = async (job: Job, value: boolean) => {
    if (pendingActions.current.has(job.id)) return;
    const permission = ttsAction(job, value ? 'archive' : 'unarchive', text);
    if (!permission.allowed) { setError(permission.reason); return; }
    pendingActions.current.add(job.id);
    setError('');
    try { const updated = await apiClient.patch<Job>(`/jobs/${encodeURIComponent(job.id)}`, { archived: value }, { silent: true }); setArchived(value ? isTtsJob(job) ? updated : job : null); refresh(); }
    catch (failure) { setError(isTtsJob(job) ? ttsJobError(failure) : formatApiError(failure)); }
    finally { pendingActions.current.delete(job.id); }
  };
  const jobUpdated = (job: Job, updated: Job) => {
    if (job.status === 'failed' && updated.id === job.id && updated.status !== 'failed') {
      setJobs(rows => rows.filter(row => row.id !== job.id));
    }
    refresh();
  };
  const visibleJobs = scope === loadedScope ? jobs : [];
  const pages = Math.max(1, Math.ceil(total / pageSize));
  const filtered = !!(query || project || type || modelType || status);
  const families = useFamilies();
  const modelLabel = (job: Job) => jobModelTypeLabel(job, families.data);
  // Named by series, as on each row.
  const familyChoices = trainingFamilyOptions(families.data || [], text('zh', 'en') === 'en', modelType).map(option => ({ ...option, label: familySeriesName(option.label) }));
  const modelTypeOptions = [{ value: '', label: text('所有模型类型', 'All model types') }, ...familyChoices,
    ...TTS_ENGINES.map(engine => ({ value: engine, label: ttsEngineLabel(engine) }))];
  // A link may name a type the lists leave out, such as retired FLUX.1; it stays readable as the selection.
  if (modelType && !modelTypeOptions.some(option => option.value === modelType)) modelTypeOptions.push({ value: modelType, label: familySeriesName(familyDisplayName(families.data, modelType)) });
  const groupLabels = { active: text('当前任务', 'Current jobs'), waiting: text('等待调度', 'Waiting'), history: text('训练历史', 'History'), failed: text('失败任务', 'Failed jobs'), archive: text('归档', 'Archive') };
  const statusLabels: Record<string, string> = { running: text('运行中', 'Running'), pausing: text('暂停中', 'Pausing'), cancelling: text('取消中', 'Cancelling'), paused: text('已暂停', 'Paused'), interrupted: text('异常中断', 'Interrupted'), queued: text('排队中', 'Queued'), scheduled: text('已排期', 'Scheduled'), completed: text('已完成', 'Completed'), failed: text('失败', 'Failed'), cancelled: text('已取消', 'Cancelled') };
  const devices = gpuStatus.snapshot?.devices || [];
  const unassignedDevices = devices.filter(device => !device.job_id && device.status !== 'unavailable').length;
  const summary = [
    counts.active != null && text(`${counts.active} 个当前任务`, `${counts.active} current jobs`),
    counts.waiting != null && text(`${counts.waiting} 个等待`, `${counts.waiting} waiting`),
    devices.length > 0 && text(`${unassignedDevices} / ${devices.length} 张显卡未分配`, `${unassignedDevices} of ${devices.length} GPUs unassigned`),
  ].filter(Boolean).join(' · ');
  const emptyTitle = loading ? text('读取任务…', 'Loading jobs…') : filtered ? text('没有符合筛选条件的任务', 'No jobs match the filters') : group === 'archive' ? text('归档是空的', 'The archive is empty') : group === 'history' ? text('还没有训练记录', 'No finished jobs yet') : group === 'failed' ? text('没有失败任务', 'No failed jobs') : group === 'waiting' ? text('没有等待中的任务', 'No jobs are waiting') : text('当前没有运行、暂停或中断的任务', 'No running, paused or interrupted jobs');

  return <section className="queue-page task-workspace">
    <header className="queue-header">
      <PageLocation trail={[{ label: text('任务队列', 'Job queue') }]}/><div className="queue-heading"><h1 data-testid="queue-title">{text('任务队列', 'Job queue')}</h1>{summary && <p>{summary}</p>}</div>
      <div className="queue-header-actions">
        <button type="button" className="ui-btn ui-btn-icon" disabled={loading} onClick={refresh} aria-label={text('刷新队列', 'Refresh queue')} title={text('刷新队列', 'Refresh queue')}><RefreshCw size={15}/></button>
        <PopoverDetails className="queue-options"><summary className="ui-btn"><SlidersHorizontal size={14}/>{text('调度设置', 'Scheduling options')}</summary><div>
          <label>{text('并行方式', 'Concurrency mode')}<StudioSelect aria-label={text('并行方式', 'Concurrency mode')} value={settings.max_concurrent == null ? 'auto' : 'limit'} disabled={settingBusy} onValueChange={value => void updateSettings({ max_concurrent: value === 'auto' ? null : 1 })} options={[{ value: 'auto', label: text('自动 · 按空闲显卡', 'Automatic · available GPUs') }, { value: 'limit', label: text('限制任务数量', 'Limit concurrent jobs') }]}/></label>
          {settings.max_concurrent != null && <label>{text('最多并行任务', 'Concurrent jobs')}<input aria-label={text('最多并行任务', 'Concurrent jobs')} type="number" min={1} max={64} key={settings.max_concurrent} defaultValue={settings.max_concurrent} disabled={settingBusy} onBlur={event => { const value = Number(event.target.value); if (event.target.value.trim() && Number.isInteger(value) && value >= 1 && value <= 64) void updateSettings({ max_concurrent: value }); else setError(text('并行数量必须为 1–64。', 'Concurrency must be 1–64.')); }}/></label>}
          <Switch aria-describedby="queue-memory-admission-scope" checked={settings.memory_admission !== false} disabled={settingBusy} onCheckedChange={checked => void updateSettings({ memory_admission: checked })}>{text('启动前检查可用显存', 'Check free memory before launch')}</Switch>
          <p id="queue-memory-admission-scope">{text('检查缓存、语音训练和模型测试所需的显存。图像训练仅在其他应用占用显存导致可用显存不足时等待，空闲显卡上的估算只作提示。强制开始会跳过检查。', 'Checks GPU memory for caching, speech training and model testing. Image training waits if other apps leave too little memory. Estimates on idle GPUs are advisory. Force start skips this check.')}</p>
          <p>{text('每张显卡同一时间只运行一个任务；并行数量是上限。', 'Each GPU runs one job at a time. Concurrency is an upper limit.')}</p>
        </div></PopoverDetails>
        <button type="button" className={`ui-btn${settings.held ? ' ui-btn-primary' : ''}`} data-testid="toggle-held" disabled={settingBusy} onClick={() => void updateSettings({ held: !settings.held })}>{settings.held ? <Play size={14}/> : <PauseCircle size={14}/>}{settings.held ? text('继续调度', 'Resume scheduling') : text('暂停调度', 'Hold scheduling')}</button>
      </div>
    </header>
    {settings.held && <p className="task-notice" role="status">{text('调度已暂停：正在运行的任务会继续；等待中的任务不会启动。', 'Scheduling is held. Running jobs continue; waiting jobs will not start.')}</p>}
    {gpuStatus.snapshot?.restart_required ? <p className="task-notice queue-restart-notice" role="status" data-testid="queue-restart-notice"><CircleAlert size={15} aria-hidden="true"/><span>{text('一些环境设置发生了变化，需要重启服务后才能生效，队列将在重启后继续。', 'Some environment settings changed and take effect after the service restarts. The queue continues after the restart.')}</span><Link className="ui-btn ui-btn-sm" to="/settings/preferences?section=interface" state={{ backgroundLocation: location }}>{text('去重启', 'Restart')}</Link></p>
      : blocked && <p className="task-notice" role="status" data-testid="queue-blocked-notice">{text(`新任务暂不启动：${blocked}`, `New jobs are not starting: ${blocked}`)}</p>}
    {gpuStatus.error && <p className="task-notice" role="status">{text('显卡占用暂时无法读取', 'GPU assignments are temporarily unavailable')}: {gpuStatus.error}</p>}
    {devices.length > 0 && <section className="queue-devices" aria-label={text('显卡状态', 'GPU status')}>{devices.map(device => {
      const used = device.mem_used_mb, totalMemory = device.mem_total_mb;
      const unavailable = device.status === 'unavailable';
      return <article key={device.device} className="queue-device" data-busy={!!device.job_id || undefined} data-unavailable={unavailable || undefined}>
        <header className="queue-device-head">
          <div className="queue-device-name"><strong>{gpuDeviceLabel(device.device)}</strong><span title={device.name}>{device.name}</span></div>
          <div className="queue-device-state">{unavailable ? <span className="queue-device-free" data-state="unavailable">{text('不可用', 'Unavailable')}</span>
            : device.job_id ? <><JobStatus status={device.status || 'running'}/><Link to={`/jobs/${encodeURIComponent(device.job_id)}`} title={device.job_name || device.job_id}>{device.job_name || device.job_id}</Link></>
              : <span className="queue-device-free"><span className="queue-dot" aria-hidden="true"/>{text('未分配', 'Unassigned')}</span>}</div>
        </header>
        <dl className="queue-device-metrics">
          <div><dt>{text('使用率', 'Load')}</dt><dd>{device.util_pct == null ? '—' : `${Math.round(device.util_pct)}%`}</dd></div>
          <div><dt>{text('功率', 'Power')}</dt><dd>{device.power_w == null ? '—' : `${device.power_w < 10 ? device.power_w.toFixed(1) : Math.round(device.power_w)} W`}{device.power_limit_w ? <small> / {Math.round(device.power_limit_w)} W</small> : null}</dd></div>
          <div><dt>{text('温度', 'Temperature')}</dt><dd>{device.temp_c == null ? '—' : `${Math.round(device.temp_c)} °C`}</dd></div>
          <div className="queue-device-memory" title={gpuMemoryDetails(device, text)}><dt>{device.memory_scope === 'unified_system' ? text('统一内存', 'Unified memory') : text('显存', 'Memory')}</dt><dd><ProgressBar label={`${gpuDeviceLabel(device.device)} ${text('显存占用', 'memory in use')}`} value={used ?? 0} max={totalMemory ?? 0}/><span>{formatGpuMemory(used)} / {formatGpuMemory(totalMemory)}</span></dd></div>
        </dl>
      </article>;
    })}</section>}
    <div className="queue-board">
      <div className="queue-board-head" data-testid="queue-controls">
        <div className="queue-navigation"><OverflowStrip className="task-tabs ui-tabs" label={text('队列分区', 'Queue views')} activeKey={group}>{groups.map((value, index) => { const Icon = groupIcons[value]; const last = groups.length - 1; return <button key={value} id={`queue-tab-${value}`} role="tab" aria-controls="queue-job-view" tabIndex={group === value ? 0 : -1} aria-selected={group === value} onKeyDown={event => { const next = event.key === 'ArrowRight' ? (index + 1) % groups.length : event.key === 'ArrowLeft' ? (index + last) % groups.length : event.key === 'Home' ? 0 : event.key === 'End' ? last : -1; if (next >= 0) { event.preventDefault(); setArchived(null); change({ view: groups[next], status: null }); document.getElementById(`queue-tab-${groups[next]}`)?.focus(); } }} onClick={() => { setArchived(null); change({ view: value, status: null }); }}><Icon size={15}/>{groupLabels[value]}<span>{counts[value] ?? '—'}</span></button>; })}<SlidingIndicator className="ui-tabs-indicator"/></OverflowStrip></div>
        <div className="queue-filters"><label className="queue-search"><Search size={15}/><input aria-label={text('搜索任务', 'Search jobs')} placeholder={text('任务、项目或版本名称', 'Job, project or version name')} value={query} onChange={event => change({ q: event.target.value || null }, true)}/></label><StudioSelect aria-label={text('项目筛选', 'Project filter')} value={project} onValueChange={value => change({ project_id: value })} options={[{ value: '', label: text('所有项目', 'All projects') }, ...projects.map(item => ({ value: item.id, label: item.name }))]}/><StudioSelect aria-label={text('任务类型', 'Job type')} value={typeSelection} onValueChange={value => change({ type: value.startsWith('train:') ? 'train' : value, training_mode: value.startsWith('train:') ? value.slice(6) : null })} options={[{ value: '', label: text('所有类型', 'All job types') }, { value: 'train', label: text('全部训练', 'All training') }, { value: 'train:adapter', label: text('LoRA 训练', 'LoRA training') }, { value: 'train:full', label: text('全量微调', 'Full fine-tuning') }, { value: 'cache', label: text('缓存准备', 'Cache preparation') }, { value: 'tts_train', label: text('语音训练', 'Speech training') }, { value: 'tts_sample', label: text('语音试听', 'Speech preview') }, ...(['active', 'waiting'].includes(group) ? [{ value: 'xyz', label: text('模型测试', 'Model testing') }] : [])]}/><StudioSelect aria-label={text('模型类型', 'Model type')} value={modelType} onValueChange={value => change({ model_type: value })} options={modelTypeOptions}/><StudioSelect aria-label={text('状态筛选', 'Status filter')} value={status} onValueChange={value => change({ status: value })} options={[{ value: '', label: text('所有状态', 'All statuses') }, ...statuses[group].map(value => ({ value, label: statusLabels[value] }))]}/>{filtered && <button type="button" className="ui-btn ui-btn-quiet queue-clear" onClick={() => change({ q: null, project_id: null, type: null, training_mode: null, model_type: null, status: null })}><X size={14}/>{text('清除筛选', 'Clear filters')}</button>}</div>
      </div>
      {error && <div className="task-error" role="alert">{error}<button type="button" className="ui-btn ui-btn-sm" onClick={refresh}>{text('重试', 'Retry')}</button></div>}
      {archived && <p className="task-notice queue-notice" role="status"><span>{text(`已将“${archived.name}”移到归档，权重和记录仍保留。`, `Moved “${archived.name}” to the archive; its weights and records are kept.`)}</span><button type="button" className="ui-btn ui-btn-sm" disabled={!ttsAction(archived, 'unarchive', text).allowed} title={ttsAction(archived, 'unarchive', text).reason || undefined} onClick={() => void archive(archived, false)}>{text('撤销', 'Undo')}</button>{!ttsAction(archived, 'unarchive', text).allowed && <span>{ttsAction(archived, 'unarchive', text).reason}</span>}<button type="button" className="ui-btn ui-btn-sm ui-btn-quiet ui-btn-icon" onClick={() => setArchived(null)} aria-label={text('关闭提示', 'Dismiss')}><X size={13}/></button></p>}
      {group === 'archive' && <p className="queue-archive-note">{visibleJobs.some(isTtsJob) || type.startsWith('tts_') ? text('归档的任务不再出现在队列和项目结果里，文件保留。恢复后回到失败任务或训练历史。语音任务删除时可选择保留文件，图像任务删除时会移除所有任务文件。', 'Archived jobs leave the queue and project results but keep their files. Restored jobs return to Failed jobs or History. Speech jobs can keep files when deleted; deleting an image job removes all its job files.') : text('归档的任务不再出现在队列和项目结果里，文件保留。恢复后回到失败任务或训练历史。在这里删除会移除任务的所有文件。', 'Archived jobs leave the queue and project results but keep their files. Restored jobs return to Failed jobs or History. Deleting here removes all of its files.')}</p>}
      <div className="queue-list" id="queue-job-view" role="tabpanel" aria-labelledby={`queue-tab-${group}`} aria-busy={loading}>
        {visibleJobs.length > 0 && <table className="queue-table" data-testid="jobs-table"><thead><tr><th>{text('任务', 'Job')}</th><th>{text('项目 / 版本', 'Project / version')}</th><th>{text('状态', 'Status')}</th><th>{text('显卡', 'GPU')}</th>{group === 'waiting' && <th><span className="queue-th-help">{text('优先级', 'Priority')}<ConfigHelp label={text('优先级 · 说明', 'Priority help')}>{text('数值高的任务先启动，同级按创建顺序；已排期的任务到点后参与调度。', 'Higher values start first, then creation order. Scheduled jobs become eligible at their start time.')}</ConfigHelp></span></th>}<th>{group === 'waiting' ? text('创建 / 排期', 'Created / scheduled') : text('创建时间', 'Created')}</th><th className="queue-action-head"><span className="sr-only">{text('操作', 'Actions')}</span></th></tr></thead>
          <tbody>{visibleJobs.map(job => <tr key={job.id} data-testid={`job-row-${job.id}`} data-status={job.status}>
            <td className="queue-job-cell"><div className="queue-job-identity"><span className="queue-kind">{modelLabel(job) && <span className="queue-model" title={modelLabel(job)}>{modelLabel(job)}</span>}<span className="queue-type">{jobTypeLabel(job, text)}</span></span><div className="queue-job-text"><Link className="queue-job-name" to={`/jobs/${job.id}?from=queue`} state={{ queueReturnTo: `/queue${params.toString() ? `?${params}` : ''}` }}>{job.name}</Link><small>{job.id}</small></div></div></td>
            <td><JobContext job={job}/></td>
            <td className="queue-status-cell"><JobStatus status={job.status}/>
              {group === 'failed' && job.recovery && <span className="queue-recovery">{job.recovery.worker_alive ? text('等待进程退出', 'Waiting for process to exit') : job.type === 'train' && job.recovery.can_resume && job.recovery.step != null && text(`恢复点 · 第 ${job.recovery.step} 步`, `Resume point · step ${job.recovery.step}`)}</span>}
              <JobProgressSummary job={job} explainFailure/></td>
            <td className="queue-device-cell"><DeviceCell job={job}/></td>
            {group === 'waiting' && <td className="queue-priority-cell" data-label={text('优先级', 'Priority')}><input aria-label={`${text('优先级', 'Priority')}: ${job.name}`} type="number" key={`${job.id}-${job.priority}`} defaultValue={job.priority} disabled={!ttsAction(job, 'change_priority', text).allowed} title={ttsAction(job, 'change_priority', text).reason || undefined} onBlur={event => void updatePriority(job, event.target.value)}/>{!ttsAction(job, 'change_priority', text).allowed && <small className="queue-status-note">{ttsAction(job, 'change_priority', text).reason}</small>}</td>}
            <td className="queue-time-cell"><time dateTime={new Date(job.created_at * 1000).toISOString()} title={new Date(job.created_at * 1000).toLocaleString()}>{shortTime(job.created_at)}</time>{job.scheduled_at != null && <small>{text('排期', 'Scheduled')} {shortTime(job.scheduled_at)}</small>}</td>
            <td className="queue-action-cell"><div>{group === 'archive' ? <>
              <button type="button" className="ui-btn ui-btn-sm" disabled={!ttsAction(job, 'unarchive', text).allowed} onClick={() => void archive(job, false)} aria-label={`${text('恢复', 'Restore')}: ${job.name}`} title={ttsAction(job, 'unarchive', text).reason || (job.status === 'failed' ? text('移回失败任务', 'Move back to Failed jobs') : text('移回训练历史', 'Move back to History'))}><ArchiveRestore size={13}/>{text('恢复', 'Restore')}</button>
              <button type="button" className="ui-btn ui-btn-sm ui-btn-danger" disabled={!ttsAction(job, 'delete', text).allowed} onClick={() => setDeleting(job)} aria-label={`${text('彻底删除', 'Delete permanently')}: ${job.name}`} title={ttsAction(job, 'delete', text).reason || (isTtsJob(job) ? text('删除任务，选择保留或删除文件', 'Delete the job and choose whether to keep files') : text('删除任务和它的所有文件', 'Delete the job and all of its files'))}><Trash2 size={13}/>{text('删除', 'Delete')}</button>{['unarchive', 'delete'].map(action => { const permission = ttsAction(job, action as 'unarchive' | 'delete', text); return !permission.allowed ? <small key={action} className="queue-status-note">{permission.reason}</small> : null; })}
            </> : <><JobActions job={job} onUpdated={updated => jobUpdated(job, updated)}/>{canArchive && <button type="button" className="ui-btn ui-btn-quiet ui-btn-sm ui-btn-icon" disabled={!ttsAction(job, 'archive', text).allowed} onClick={() => void archive(job, true)} aria-label={`${text('归档', 'Archive')}: ${job.name}`} title={ttsAction(job, 'archive', text).reason || text('移到归档，文件保留', 'Move to the archive; files are kept')}><Archive size={13}/></button>}{canArchive && !ttsAction(job, 'archive', text).allowed && <small className="queue-status-note">{ttsAction(job, 'archive', text).reason}</small>}</>}</div></td>
          </tr>)}</tbody></table>}
        {!visibleJobs.length && !error && <div className="queue-empty" data-testid="queue-empty"><Inbox size={26} aria-hidden="true"/><strong>{emptyTitle}</strong>{!loading && (filtered ? <button type="button" className="ui-btn ui-btn-sm" onClick={() => change({ q: null, project_id: null, type: null, training_mode: null, model_type: null, status: null })}>{text('清除筛选', 'Clear filters')}</button> : group === 'archive' ? <span>{text('在训练历史里归档的任务会出现在这里。', 'Jobs archived from History appear here.')}</span> : group !== 'history' && <Link className="ui-btn ui-btn-sm" to="/projects">{text('打开项目', 'Open projects')}</Link>)}</div>}
      </div>
      {deleting && <JobDeleteDialog job={isTtsJob(deleting) ? jobs.find(job => job.id === deleting.id) || { ...deleting, allowed_actions: undefined, action_reasons: undefined } : deleting} onClose={() => setDeleting(null)} onDeleted={() => { setDeleting(null); refresh(); }}/>}
      {(total > 0 || page > 1) && <nav className="queue-footer" data-testid="queue-pagination" aria-label={text('任务分页', 'Job pagination')}><span>{text(`共 ${total} 个任务`, `${total} jobs`)}</span><div className="queue-pages"><StudioSelect aria-label={text('每页任务数', 'Jobs per page')} value={String(pageSize)} options={[20, 50, 100].map(value => ({ value: String(value), label: text(`${value} 个 / 页`, `${value} / page`) }))} onValueChange={value => change({ size: value })}/><button type="button" className="ui-btn ui-btn-sm" disabled={loading || page <= 1} onClick={() => change({ page: String(page - 1) })}>{text('上一页', 'Previous')}</button><span className="queue-page-number">{page} / {pages}</span><button type="button" className="ui-btn ui-btn-sm" disabled={loading || page >= pages} onClick={() => change({ page: String(page + 1) })}>{text('下一页', 'Next')}</button></div></nav>}
    </div>
  </section>;
}
