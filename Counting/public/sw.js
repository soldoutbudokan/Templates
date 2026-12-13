/* Offline shell for the Counting trainer.
 *
 * The app is one page. The worker keeps a copy of that page and of every build
 * file it names, so the installed app opens without a connection. A new page is
 * stored only after all of its files are stored, so the saved copy always works.
 * Progress sync (/api/) is never cached: the app queues its own retries.
 */
const SHELL = 'counting-shell-v1';
const ASSETS = 'counting-assets-v1';
const PAGE = '/';
const NAVIGATION_TIMEOUT_MS = 2500;

function buildFiles(html) {
  const files = new Set();
  for (const match of html.matchAll(/\/_next\/static\/[^"'\\\s)<>]+/g)) files.add(match[0]);
  // The page's inline data names some chunks without the /_next/ prefix.
  for (const match of html.matchAll(/["'](static\/(?:chunks|css|media)\/[^"'\\\s)<>]+)/g)) files.add(`/_next/${match[1]}`);
  return [...files];
}

function fileKey(address) {
  const url = new URL(address, self.location.origin);
  return url.pathname + url.search;
}

async function storePage(response) {
  const html = await response.clone().text();
  const shell = await caches.open(SHELL);
  const saved = await shell.match(PAGE);
  if (saved && await saved.text() === html) return;
  const assets = await caches.open(ASSETS);
  const files = buildFiles(html);
  await Promise.all(files.map(async file => {
    if (await assets.match(file)) return;
    const fetched = await fetch(file, { cache: 'no-cache' });
    if (!fetched.ok) throw new Error(`Could not store ${file}`);
    await assets.put(file, fetched);
  }));
  await shell.put(PAGE, response);
  const current = new Set(files.map(fileKey));
  for (const request of await assets.keys()) {
    if (!current.has(fileKey(request.url))) await assets.delete(request);
  }
}

async function freshPage() {
  const response = await fetch(PAGE, { cache: 'no-cache' });
  if (!response.ok) throw new Error('The page is unavailable.');
  return response;
}

self.addEventListener('install', event => {
  event.waitUntil(freshPage().then(storePage).then(() => self.skipWaiting()));
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith('counting-') && name !== SHELL && name !== ASSETS) await caches.delete(name);
    }
    await self.clients.claim();
  })());
});

async function openPage(event) {
  const saved = await caches.match(PAGE, { cacheName: SHELL });
  const network = fetch(event.request);
  // Registered first, so the copy is taken before the page starts reading the response.
  event.waitUntil(network.then(response => (response.ok && response.type === 'basic' ? storePage(response.clone()) : undefined)).catch(() => {}));
  if (!saved) return network;
  const fresh = network.then(response => (response.ok ? response : saved), () => saved);
  // A slow connection must not hold up a launch that the saved copy can serve.
  const timeout = new Promise(resolve => setTimeout(() => resolve(saved), NAVIGATION_TIMEOUT_MS));
  return Promise.race([fresh, timeout]);
}

async function buildFile(request) {
  const assets = await caches.open(ASSETS);
  const saved = await assets.match(request);
  if (saved) return saved;
  const response = await fetch(request);
  if (response.ok) await assets.put(request, response.clone());
  return response;
}

self.addEventListener('fetch', event => {
  const { request } = event;
  if (request.method !== 'GET') return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin || url.pathname.startsWith('/api/')) return;
  if (request.mode === 'navigate') {
    if (url.pathname === PAGE) event.respondWith(openPage(event));
    return;
  }
  // Build files carry a content hash in their name, so a saved copy never goes stale.
  if (url.pathname.startsWith('/_next/static/')) event.respondWith(buildFile(request));
});
