import React from 'react';
import { Link } from 'react-router-dom';
import { useTranslation } from 'react-i18next';
import { Pause, Play, Save, RotateCcw, XCircle, Loader2, Zap } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { Job } from '../../api/types';
import { isTtsJob } from '../../api/tts';
import ProgressBar from '../../components/ProgressBar';
import { useConfirmation } from '../../components/useConfirmation';
import { formatApiError } from '../../utils/errors';
import { formatEta } from '../../utils/format';
import { useWorkspaceText } from '../../utils/workspaceText';
import { projectUrl } from '../../utils/projectVersions';
import { shortTime } from '../../utils/jobs';
import { externalVramWait, failureReason, jobRecoveryMessage } from '../../utils/jobRecovery';
import { TtsTaskActions } from '../Tts/TtsTaskActions';

const DEVICE_WAIT = 'waiting for a free accelerator with enough memory';

/** The line under a job's status: progress while it runs, the reason once it stops. */
export function JobProgressSummary({ job, explainFailure = false }: { job: Job; explainFailure?: boolean }) {
  const text = useWorkspaceText();
  const { t } = useTranslation();
  const progress = job.progress || {};
  if (job.status === 'interrupted') return <small className="queue-status-note">{jobRecoveryMessage(job, text)}</small>;
  const active = ['running', 'pausing', 'cancelling', 'paused'].includes(job.status);
  // A pause another run forced; the job waits until someone resumes it.
  const preempted = ['pausing', 'paused'].includes(job.status) && progress.preempted_by ? text(`为「${progress.preempted_by}」暂停`, `Paused for “${progress.preempted_by}”`) : '';
  if (job.type === 'xyz' && progress.total && active) {
    return <div className="queue-progress"><ProgressBar label={text('测试进度', 'Testing progress')} value={progress.done ?? 0} max={progress.total}/><span>{progress.done ?? 0} / {progress.total} {text('张', 'images')}</span></div>;
  }
  if (active && progress.total_steps) {
    const step = progress.step ?? 0;
    const eta = job.status === 'running' && progress.eta_s != null ? ` · ${text('剩余', 'left')} ${formatEta(progress.eta_s)}` : '';
    return <><div className="queue-progress"><ProgressBar label={text('训练进度', 'Training progress')} value={step} max={progress.total_steps}/><span>{step} / {progress.total_steps} · {Math.floor(step / progress.total_steps * 100)}%{eta}</span></div>{isTtsJob(job) && progress.phase && <small className="queue-status-note">{t(`phase.${progress.phase}`, t('job.phaseInProgress'))}</small>}{preempted && <small className="queue-status-note">{preempted}</small>}</>;
  }
  const wait = externalVramWait(job, text);
  if (wait) return <small className="queue-wait-reason">{wait}</small>;
  if (active || job.status === 'queued') {
    const reason = preempted || (progress.wait_reason && progress.wait_reason !== DEVICE_WAIT ? progress.wait_reason : progress.phase ? t(`phase.${progress.phase}`, t('job.phaseInProgress')) : '');
    return reason ? <small className="queue-status-note">{reason}</small> : null;
  }
  if (job.status === 'scheduled' && job.scheduled_at != null) return <small className="queue-status-note">{text(`${shortTime(job.scheduled_at)} 开始`, `Starts ${shortTime(job.scheduled_at)}`)}</small>;
  if (job.status === 'failed') {
    const reason = explainFailure ? failureReason(job, text) : job.error?.trim().split('\n', 1)[0];
    return reason ? <small className="queue-status-note queue-status-error" title={job.error || undefined}>{reason}</small> : null;
  }
  const elapsed = job.started_at != null && job.finished_at != null ? job.finished_at - job.started_at : null;
  const reached = progress.step != null ? (job.type === 'xyz' ? '' : text(`${progress.step} 步`, `${progress.step} steps`)) : '';
  const parts = [reached, elapsed != null ? text(`用时 ${formatEta(elapsed)}`, `took ${formatEta(elapsed)}`) : ''].filter(Boolean);
  return parts.length ? <small className="queue-status-note">{parts.join(' · ')}</small> : null;
}

export type ContextJob = Job & { project_name?: string | null; version_name?: string | null; version_number?: number | null };
export function JobContext({ job }: { job: ContextJob }) {
  const text = useWorkspaceText();
  if (!job.project_id) return <span className="task-muted">{isTtsJob(job) ? text('历史语音任务', 'Legacy speech job') : text('独立任务', 'Standalone job')}</span>;
  const number = job.version_number ? `v${job.version_number}` : '';
  const name = job.version_name?.trim() || '';
  const includesNumber = number && new RegExp(`^${number}(?:$|[\\s·:：-])`, 'i').test(name);
  const version = number && name && !includesNumber ? `${number} · ${name}` : name || number || text('所属版本', 'Job version');
  return <Link className="task-context" to={projectUrl(job.project_id, job.version_id, 'results')}>
    <strong>{job.project_name || job.project_id}</strong>
    <small>{version}</small>
  </Link>;
}
export function JobStatus({ status }: { status: string }) {
  const text = useWorkspaceText();
  const labels: Record<string, [string, string]> = { running: ['运行中', 'Running'], paused: ['已暂停', 'Paused'], interrupted: ['异常中断', 'Interrupted'], pausing: ['暂停中', 'Pausing'], cancelling: ['取消中', 'Cancelling'], queued: ['排队中', 'Queued'], scheduled: ['已排期', 'Scheduled'], completed: ['已完成', 'Completed'], failed: ['失败', 'Failed'], cancelled: ['已取消', 'Cancelled'] };
  return <span className="task-status" data-status={status}><span className="task-status-dot" aria-hidden="true"/>{labels[status] ? text(...labels[status]) : status}</span>;
}
export function JobActions({ job, onUpdated }: { job: Job; onUpdated: (updated: Job) => void }) {
  if (!isTtsJob(job) && job.status === 'failed' && job.archived_at != null) return null;
  return isTtsJob(job) ? <TtsTaskActions job={job} onUpdated={onUpdated}/> : <ImageJobActions job={job} onUpdated={onUpdated}/>;
}
function ImageJobActions({ job, onUpdated }: { job: Job; onUpdated: (updated: Job) => void }) {
  const text = useWorkspaceText();
  const { confirm, confirmation } = useConfirmation();
  const [busy, setBusy] = React.useState('');
  const [error, setError] = React.useState('');
  const pending = React.useRef(false);
  const current = React.useRef(job.id); current.current = job.id;
  const run = async (action: string) => {
    if (pending.current) return;
    pending.current = true;
    const id = job.id; setBusy(action); setError('');
    try {
      if (action === 'retry' && job.status === 'failed' && job.type !== 'xyz' && !await confirm({ title: text('重试任务', 'Retry job'), message: text('将使用原配置创建新任务，保留失败记录和已有产物。', 'Create a new job with the original settings and keep the failed job and its outputs.'), confirmLabel: text('重试', 'Retry') })) return;
      if (action === 'retry' && job.status === 'interrupted' && !await confirm({ title: text('重新开始任务', 'Start a new run'), message: text('将创建新任务从头运行，原任务和已保存的产物会保留。', 'Create a new job and start from the beginning. The original job and saved outputs are kept.'), confirmLabel: text('重新开始', 'Start again') })) return;
      if (action === 'cancel' && !await confirm({ title: text('取消任务', 'Cancel job'), message: job.status === 'interrupted' && job.recovery && !job.recovery.worker_alive ? text(`取消任务“${job.name}”？任务会移到训练历史，已保存的产物会保留。`, `Cancel “${job.name}”? It will move to History; saved outputs are kept.`) : isTtsJob(job) ? text(`取消任务“${job.name}”？进程将停止，已保存的产物会保留，尚未保存的进度会丢失。`, `Cancel “${job.name}”? The process will stop. Saved outputs are kept; unsaved progress is lost.`) : text(`取消任务“${job.name}”？任务将在安全位置停止。已有产物会保留。`, `Cancel “${job.name}”? It will stop at a safe point. Existing outputs are kept.`), confirmLabel: text('取消任务', 'Cancel job'), danger: true })) return;
      if (action === 'force' && !await confirm({ title: text('强制开始', 'Force start'), message: text(`强制开始“${job.name}”？将跳过显存估算并优先调度；没有空闲显卡时，可暂停的任务会保存状态后让出显卡，语音任务需结束或取消后让出显卡。`, `Force-start “${job.name}”? Skip the memory estimate and prioritize this job. If no GPU is free, pausable jobs save and yield their GPU; speech jobs must finish or be cancelled first.`), confirmLabel: text('强制开始', 'Force start') })) return;
      if (current.current !== id) return;
      const result = await apiClient.post<Job>(`/jobs/${id}/${action}`, {}, { silent: true }); if (current.current === id) onUpdated(result);
    }
    catch (failure) { if (current.current === id) setError(formatApiError(failure)); }
    finally { pending.current = false; setBusy(''); }
  };
  const actions: { key: string; label: string; Icon: typeof Play }[] = [];
  if (!isTtsJob(job) && job.type !== 'xyz' && ['running', 'queued', 'scheduled'].includes(job.status)) actions.push({ key: 'pause', label: text('暂停', 'Pause'), Icon: Pause });
  if (!isTtsJob(job) && job.type !== 'xyz' && job.status === 'paused') actions.push({ key: 'resume', label: text('继续', 'Resume'), Icon: Play });
  if (['interrupted', 'failed'].includes(job.status) && job.type === 'train' && job.recovery?.can_resume && !job.recovery.worker_alive) actions.push({ key: 'resume', label: text('继续训练', 'Continue training'), Icon: Play });
  if (job.forced_at == null && (['queued', 'scheduled'].includes(job.status) || !isTtsJob(job) && job.type !== 'xyz' && job.status === 'paused')) actions.push({ key: 'force', label: text('强制开始', 'Force start'), Icon: Zap });
  if (job.status === 'running' && job.type === 'train') actions.push({ key: 'save', label: text('保存检查点', 'Save checkpoint'), Icon: Save });
  if (['running', 'queued', 'scheduled', 'paused', 'pausing', 'interrupted'].includes(job.status)) actions.push({ key: 'cancel', label: text('取消', 'Cancel'), Icon: XCircle });
  if (job.status === 'failed' && job.type !== 'xyz' && job.recovery?.worker_alive === false) actions.push({ key: 'retry', label: text('重试', 'Retry'), Icon: RotateCcw });
  if (['cancelled', 'completed'].includes(job.status) || job.status === 'failed' && job.type === 'xyz' || job.status === 'interrupted' && job.recovery && !job.recovery.worker_alive) actions.push({ key: 'retry', label: job.type === 'xyz' || job.type === 'tts_sample' ? text('重新生成', 'Generate again') : job.type === 'cache' ? text('重新准备', 'Prepare again') : text('重新训练', 'Run again'), Icon: RotateCcw });
  return <div className="task-actions-wrap"><div className="task-actions">{actions.map(({ key, label, Icon }) => <button key={key} type="button" className="ui-btn ui-btn-sm" disabled={!!busy} data-testid={`job-${key}-${job.id}`} onClick={() => void run(key)}>{busy === key ? <Loader2 size={13} className="animate-spin"/> : <Icon size={13}/>}<span>{label}</span></button>)}</div>{error && <p className="task-inline-error" role="alert">{error}</p>}{confirmation}</div>;
}
