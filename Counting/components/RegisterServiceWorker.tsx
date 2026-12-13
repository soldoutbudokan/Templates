'use client';

import { useEffect } from 'react';

/** Offline support is a production feature; a development server must never be cached. */
export default function RegisterServiceWorker() {
  useEffect(() => {
    if (process.env.NODE_ENV !== 'production' || !('serviceWorker' in navigator)) return;
    navigator.serviceWorker.register('/sw.js').catch(() => { /* The app works without it. */ });
  }, []);
  return null;
}
