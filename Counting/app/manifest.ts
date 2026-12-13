import type { MetadataRoute } from 'next';

/** Installed to a home screen, the app opens on a Quick Play run in the last lane played. */
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: 'Counting · Hi-Lo Trainer',
    short_name: 'Counting',
    description: 'One-minute Hi-Lo counting and blackjack basic-strategy runs.',
    id: '/',
    start_url: '/?play=1',
    scope: '/',
    display: 'standalone',
    orientation: 'portrait',
    background_color: '#0b1d1b',
    theme_color: '#0b1d1b',
    icons: [
      { src: '/icons/icon-192.png', sizes: '192x192', type: 'image/png' },
      { src: '/icons/icon-512.png', sizes: '512x512', type: 'image/png' },
      { src: '/icons/icon-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
    ],
    shortcuts: [
      { name: 'Count', url: '/?play=counting' },
      { name: 'Strategy', url: '/?play=strategy' },
      { name: 'Mixed', url: '/?play=mixed' },
    ],
  };
}
