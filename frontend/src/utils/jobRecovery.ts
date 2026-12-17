import type { Job } from '../api/types';
import { isTtsJob } from '../api/tts';
import { ttsAction } from '../pages/Tts/ttsJobActions';

type Text = (zh: string, en: string) => string;

export function jobRecoveryMessage(job: Job, text: Text): string {
  if (isTtsJob(job)) {
    const retry = ttsAction(job, 'retry', text);
    if (!retry.allowed) return retry.reason;
    return job.type === 'tts_train'
      ? text('可从头重新训练，已有产物保留。', 'Start training again from the beginning. Existing outputs are kept.')
      : text('可重新生成试听，已有产物保留。', 'Generate the preview again. Existing outputs are kept.');
  }
  const recovery = job.recovery;
  if (!recovery) return text('恢复信息暂不可用，请刷新任务。', 'Recovery information is unavailable. Refresh the job.');
  if (job.status === 'failed') {
    if (recovery.worker_alive) return text('等待原任务进程退出。', 'Waiting for the original process to exit.');
    if (job.type === 'train' && !recovery.can_resume) {
      const reason = recovery.reason;
      if (!reason || reason.startsWith('没有完整的训练恢复点')) return text('没有完整恢复点。重试会创建新任务。', 'No complete resume point. Retrying creates a new job.');
      return text(reason, 'Cannot resume this job. Check the error and retry with a new job.');
    }
  }
  if (recovery.worker_alive) return text('原任务进程尚未退出，请先取消或等待退出。', 'The original worker is still running. Cancel it or wait for it to exit.');
  if (recovery.can_resume) return recovery.step != null
    ? text(`可从第 ${recovery.step} 步的恢复点继续训练。`, `Continue training from the resume point at step ${recovery.step}.`)
    : text('已有完整恢复点，可以继续训练。', 'A complete resume point is available to continue training.');
  if (job.type === 'train') return text('没有可用的完整恢复点，可重新训练。', 'No complete resume point is available. Start a new training run.');
  return job.type === 'cache' ? text('可重新准备缓存。', 'Start cache preparation again.')
    : text('可重新生成。', 'Start generation again.');
}

export function failureReason(job: Job, text: Text): string {
  const error = job.error?.trim();
  if (!error) return text('未记录失败原因', 'No failure reason recorded');
  if (/no space left on device|not enough space on the disk|\bENOSPC\b|磁盘空间不足/i.test(error)) {
    return text('磁盘空间不足，请先释放空间。', 'Disk full. Free up space first.');
  }
  if (/CUDA (?:error: )?out of memory|torch\.cuda\.OutOfMemoryError|显存不足/i.test(error)) {
    return text('显存不足，请释放显存或减小批量。', 'Out of GPU memory. Free up memory or reduce the batch size.');
  }
  if (/dataset source not found/i.test(error)) return text('找不到训练数据目录，请检查路径。', 'Training data folder not found. Check the path.');
  if (/IsADirectoryError/i.test(error)) return text('文件路径指向了目录，请检查路径。', 'A file path points to a folder. Check the path.');
  if (/FileNotFoundError|no such file or directory/i.test(error)) {
    return text('找不到文件或目录，请检查路径。', 'File or folder not found. Check the path.');
  }
  return error.startsWith('Traceback ') ? error.split('\n').at(-1)! : error.split('\n', 1)[0];
}

export function externalVramWait(job: Job, text: Text): string {
  if (job.status !== 'queued' || job.progress?.phase !== 'waiting_for_external_vram') return '';
  const reason = job.progress.wait_reason;
  const match = reason?.match(/^等待外部应用释放显存：(GPU \d+) 当前可用 ([\d.]+ GB)，预计峰值 ([\d.]+ GB)$/);
  return text(reason || '等待外部应用释放显存', match
    ? `Waiting for other apps to free GPU memory. ${match[1]} · ${match[2]} free, estimated peak ${match[3]}`
    : 'Waiting for other apps to free GPU memory');
}
