import { Grid2X2, Loader2 } from 'lucide-react';
import MetricValue from '../MetricValue';
import ProgressBar from '../ProgressBar';
import { formatEta, formatSpeed } from '../../utils/format';
import { useWorkspaceText } from '../../utils/workspaceText';
import { isActive, isWaiting, taskProgress, type XyzTask } from './xyzTypes';

const MAX_SEGMENTS = 12;

function phaseLabel(task: XyzTask, text: ReturnType<typeof useWorkspaceText>) {
  if (task.status === 'cancelling') return text('正在取消', 'Cancelling');
  if (isWaiting(task)) return task.wait_reason || text('排队中', 'Queued');
  return ({ loading: text('加载模型', 'Loading model'), encoding_text: text('处理提示词', 'Encoding prompts'), sampling: text('正在出图', 'Sampling'), decoding: text('解码图片', 'Decoding image') } as Record<string, string>)[task.phase] || text('准备中', 'Preparing');
}

export default function XyzProgress({ task }: { task: XyzTask }) {
  const text = useWorkspaceText();
  const waiting = isWaiting(task);
  const share = waiting ? null : taskProgress(task);
  const label = text('测试进度', 'Testing progress');
  const timing = !waiting && task.status !== 'cancelling' && (task.phase === 'sampling' || task.phase === 'decoding');
  const eta = timing ? task.eta_seconds : null;
  const showEta = eta != null && Number.isFinite(eta) && eta >= 0;
  const remaining = showEta ? formatEta(Math.ceil(eta)) : '';
  const etaText = text(remaining.replace('h', ' 小时').replace('m', ' 分').replace('s', ' 秒'), remaining);
  return <div className="xyz-progress">
    <span className="xyz-progress-completion">
      <strong style={{ minInlineSize: `${String(task.total).length}ch` }}><MetricValue text={String(task.done)} value={task.done} contextKey={task.id} updateKey={task.done} active/></strong>
      <strong>{` / ${task.total}`}</strong> {text('已完成', 'complete')}
    </span>
    {share != null && task.total <= MAX_SEGMENTS
      ? <div className="xyz-progress-segments" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={share * 100}>
        {Array.from({ length: task.total }, (_, index) => {
          const percent = Math.max(0, Math.min(100, (share * task.total - index) * 100));
          return <span key={index} className="studio-progress" data-current={percent > 0 && percent < 100 || undefined} aria-hidden="true"><span className="studio-progress-fill" style={{ width: `${percent}%` }}/></span>;
        })}
      </div>
      : waiting ? null : <ProgressBar className="xyz-progress-track" label={label} value={share == null ? undefined : share * 100}/>}
    {showEta ? <span className="xyz-progress-eta">{text('预计剩余', 'Est. remaining')} <strong><MetricValue text={etaText} value={eta} contextKey={task.id} updateKey={eta} active/></strong></span>
      : <span className="xyz-progress-phase">{phaseLabel(task, text)}</span>}
  </div>;
}

export function XyzPendingCell({ task, drawing }: { task: XyzTask; drawing: boolean }) {
  const text = useWorkspaceText();
  const sampling = drawing && task.status !== 'cancelling' && task.phase === 'sampling';
  const decoding = drawing && task.status !== 'cancelling' && task.phase === 'decoding';
  const speed = sampling ? task.sample_steps_per_second : null;
  const step = sampling ? task.sample_step : null;
  const steps = sampling ? task.sample_steps : null;
  const showSpeed = speed != null && Number.isFinite(speed) && speed > 0;
  const rate = showSpeed && speed < 1 ? formatSpeed(speed) : null;
  const speedText = showSpeed ? rate?.actual ?? rate?.shown ?? speed.toFixed(1) : '';
  const showSteps = step != null && steps != null && step >= 0 && steps > 0;
  const contextKey = `${task.id}:${task.cell_index ?? task.done}`;
  return <div className="xyz-cell-pending" data-drawing={drawing || undefined}>
    {drawing ? <Loader2 size={19} className="xyz-cell-spinner animate-spin" aria-hidden="true"/> : <Grid2X2 size={19} aria-hidden="true"/>}
    {showSpeed && <strong className="xyz-cell-speed"><MetricValue text={speedText} value={speed} contextKey={contextKey} updateKey={speed} active/> {text('步/秒', 'steps/s')}</strong>}
    {showSteps && <span className="xyz-cell-steps"><MetricValue text={String(step)} value={step} contextKey={contextKey} updateKey={step} active/>{` / ${steps} ${text('步', 'steps')}`}</span>}
    {!showSpeed && !showSteps && <span>{decoding ? text('解码图片', 'Decoding image') : drawing ? text('生成中', 'Drawing') : isActive(task) ? text('等待生成', 'Waiting') : text('未生成', 'Not generated')}</span>}
  </div>;
}
