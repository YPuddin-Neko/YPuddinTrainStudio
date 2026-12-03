import React from 'react';
import { isActive, type XyzTask } from './xyzTypes';

type Offset = { left: number; top: number };
type Position = Offset & { page: number; taskId: string };
type Destination = { page: number; index: number } | Position;
type Follow = 'off' | 'following' | 'paused';

const duration = 220;
const scrollKeys = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'PageUp', 'PageDown', 'Home', 'End', ' ']);
const offsetOf = (element: HTMLElement): Offset => ({ left: element.scrollLeft, top: element.scrollTop });

function cellOffset(viewport: HTMLElement, index: number): Offset | null {
  const cell = viewport.querySelector(`[data-cell-index="${index}"]`);
  if (!cell) return null;
  const origin = viewport.getBoundingClientRect();
  const area = cell.getBoundingClientRect();
  const left = origin.left + viewport.clientLeft;
  const top = origin.top + viewport.clientTop;
  const delta = (start: number, end: number, near: number, size: number) =>
    start < near - 1 ? start - near : Math.max(0, end - near - size);
  const x = delta(area.left, area.right, left, viewport.clientWidth);
  const y = delta(area.top, area.bottom, top, viewport.clientHeight);
  return Math.abs(x) > 1 || Math.abs(y) > 1 ? { left: viewport.scrollLeft + x, top: viewport.scrollTop + y } : null;
}

export function useXyzResultNavigation(
  viewport: React.RefObject<HTMLDivElement | null>,
  task: XyzTask | undefined,
  page: number,
  setPage: (page: number) => void,
  previewOpen: boolean,
) {
  const taskId = task?.id;
  const active = !!task && isActive(task);
  const latest = task?.manifest.cells.reduce<XyzTask['manifest']['cells'][number] | undefined>(
    (last, cell) => !last || cell.index > last.index ? cell : last, undefined);
  const latestIndex = latest?.index;
  const latestPage = latest?.z;
  const [follow, setFollow] = React.useState<Follow>('off');
  const [returnPoint, setReturnPoint] = React.useState<Position | null>(null);
  const back = !!taskId && returnPoint?.taskId === taskId;
  const observed = React.useRef<{ taskId?: string; index: number; active: boolean } | null>(null);
  const pending = React.useRef<Destination | null>(null);
  const frame = React.useRef(0);
  const written = React.useRef<Offset | null>(null);

  const stop = React.useCallback(() => {
    if (frame.current) cancelAnimationFrame(frame.current);
    frame.current = 0;
    pending.current = null;
  }, []);

  const pause = React.useCallback(() => {
    stop();
    setFollow(mode => mode === 'following' ? 'paused' : mode);
  }, [stop]);

  const move = React.useCallback((destination: Destination) => {
    const element = viewport.current;
    if (!element) return;
    const from = offsetOf(element);
    written.current = from;
    const target = 'index' in destination ? cellOffset(element, destination.index) : destination;
    if (!target) { stop(); return; }
    const left = Math.min(Math.max(target.left, 0), element.scrollWidth - element.clientWidth);
    const top = Math.min(Math.max(target.top, 0), element.scrollHeight - element.clientHeight);
    stop();
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
    const write = (progress: number) => {
      const eased = 1 - (1 - progress) ** 3;
      element.scrollLeft = from.left + (left - from.left) * eased;
      element.scrollTop = from.top + (top - from.top) * eased;
      written.current = offsetOf(element);
    };
    if (motion.matches || (from.left === left && from.top === top)) { write(1); return; }
    const start = performance.now();
    const advance = (now: number) => {
      const progress = motion.matches ? 1 : Math.min(1, Math.max(0, (now - start) / duration));
      write(progress);
      frame.current = progress < 1 ? requestAnimationFrame(advance) : 0;
    };
    frame.current = requestAnimationFrame(advance);
  }, [stop, viewport]);

  const go = React.useCallback((destination: Destination) => {
    if (destination.page === page) move(destination);
    else {
      stop();
      pending.current = destination;
      setPage(destination.page);
    }
  }, [move, page, setPage, stop]);

  React.useLayoutEffect(() => {
    const previous = observed.current;
    const sameTask = previous?.taskId === taskId;
    const index = latestIndex ?? -1;
    observed.current = { taskId, active, index: sameTask ? Math.max(previous?.index ?? -1, index) : index };
    if (!sameTask) {
      stop();
      written.current = null;
      setReturnPoint(null);
      if (previous?.taskId) pause();
      return;
    }
    if (pending.current) {
      if (pending.current.page === page) move(pending.current);
      return;
    }
    if (follow !== 'following' || previewOpen || !previous ||
        !(active || previous.active) ||
        index <= previous.index || latestPage == null) return;
    go({ page: latestPage, index });
  }, [active, follow, go, latestIndex, latestPage, move, page, pause, previewOpen, stop, taskId]);

  React.useLayoutEffect(() => stop, [stop]);

  function jump() {
    const element = viewport.current;
    if (!element || !taskId) return;
    if (back && returnPoint) {
      pause();
      setReturnPoint(null);
      go(returnPoint);
    } else if (latest && (page !== latest.z || cellOffset(element, latest.index))) {
      setReturnPoint({ ...offsetOf(element), taskId, page });
      go({ page: latest.z, index: latest.index });
    }
  }

  function toggleFollow(checked: boolean) {
    if (!checked) stop();
    setFollow(checked ? 'following' : 'off');
  }

  return {
    jump, back, canJump: !!latest || back, pause, toggleFollow,
    following: follow !== 'off',
    paused: follow === 'paused' && active,
    gridEvents: {
      onWheel: (event: React.WheelEvent) => { if (!event.ctrlKey) pause(); },
      onTouchMove: pause,
      onPointerDown: (event: React.PointerEvent<HTMLDivElement>) => {
        const element = event.currentTarget;
        if (event.target !== element) return;
        const bounds = element.getBoundingClientRect();
        if (event.clientX >= bounds.left + element.clientWidth || event.clientY >= bounds.top + element.clientHeight) pause();
      },
      onKeyDown: (event: React.KeyboardEvent) => { if (event.target === event.currentTarget && scrollKeys.has(event.key)) pause(); },
      onScroll: (event: React.UIEvent<HTMLDivElement>) => {
        const { left, top } = offsetOf(event.currentTarget);
        if (written.current?.left === left && written.current.top === top) return;
        written.current = null;
        pause();
      },
    },
  };
}
