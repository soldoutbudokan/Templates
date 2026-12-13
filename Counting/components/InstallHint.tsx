'use client';

import { useEffect, useState } from 'react';

/** Chromium's install offer. Safari has none, so iOS gets a one-line instruction instead. */
interface InstallPromptEvent extends Event { prompt: () => Promise<unknown> }

export default function InstallHint() {
  const [offer, setOffer] = useState<InstallPromptEvent | null>(null);
  const [ios, setIos] = useState(false);

  useEffect(() => {
    const standalone = window.matchMedia('(display-mode: standalone)').matches
      || (navigator as Navigator & { standalone?: boolean }).standalone === true;
    if (standalone) return;
    setIos(/iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1));
    const onOffer = (event: Event) => { event.preventDefault(); setOffer(event as InstallPromptEvent); };
    const onInstalled = () => { setOffer(null); setIos(false); };
    window.addEventListener('beforeinstallprompt', onOffer);
    window.addEventListener('appinstalled', onInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onOffer);
      window.removeEventListener('appinstalled', onInstalled);
    };
  }, []);

  if (offer) return <p className="install-hint"><button className="text-button" onClick={() => { void offer.prompt().catch(() => {}); setOffer(null); }}>Install the app</button> to start a run from your home screen, offline too.</p>;
  if (ios) return <p className="install-hint">Install: tap Share, then “Add to Home Screen”. The app opens on a run and works offline.</p>;
  return null;
}
