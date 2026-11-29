import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import './styles.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

// a chunk of an older build that the new image no longer has (a tab left open
// across a deploy): load the new build instead of failing
window.addEventListener('vite:preloadError', e => {
  e.preventDefault();
  window.location.reload();
});

// app-shell service worker (public/sw.js): built app only, never in `npm run dev`
if (import.meta.env.PROD && 'serviceWorker' in navigator && location.protocol !== 'file:') {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('./sw.js').catch(() => undefined);
  });
}
