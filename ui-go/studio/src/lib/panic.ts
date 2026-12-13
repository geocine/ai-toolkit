// Panic mode: every image, video and preview canvas turns into a flat grey
// block (CSS on html.panic), until it is switched off again. Remembered across
// reloads, and applied before the first paint so a reload never flashes them.
// Toggle: the button by the theme switch, Ctrl/Cmd+Shift+H anywhere, or `
// (backquote) when not typing.
import { useCallback, useEffect, useState } from 'react';
import { load, save } from './store';

export const PANIC_KEY = 'aitk.studio.panic';
const EVENT = 'aitk-panic';

export function applyPanic(on: boolean) {
  document.documentElement.classList.toggle('panic', on);
}
applyPanic(load<boolean>(PANIC_KEY, false));

export function setPanic(on: boolean) {
  save(PANIC_KEY, on);
  applyPanic(on);
  window.dispatchEvent(new CustomEvent(EVENT, { detail: on }));
}

export function usePanic(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(() => load<boolean>(PANIC_KEY, false));
  useEffect(() => {
    const f = (e: Event) => setOn((e as CustomEvent<boolean>).detail);
    window.addEventListener(EVENT, f);
    return () => window.removeEventListener(EVENT, f);
  }, []);
  return [on, useCallback((v: boolean) => setPanic(v), [])];
}

const typing = (t: EventTarget | null) => t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));

/** The panic hotkeys, installed once by the app shell. */
export function usePanicHotkey() {
  useEffect(() => {
    const f = (e: KeyboardEvent) => {
      const chord = (e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'h';
      const tick = e.key === '`' && !e.ctrlKey && !e.metaKey && !e.altKey && !typing(e.target);
      if (!chord && !tick) return;
      e.preventDefault();
      setPanic(!document.documentElement.classList.contains('panic'));
    };
    window.addEventListener('keydown', f, true);
    return () => window.removeEventListener('keydown', f, true);
  }, []);
}
