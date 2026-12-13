import type { Metadata, Viewport } from 'next'
import RegisterServiceWorker from '@/components/RegisterServiceWorker'
import './globals.css'
import './game.css'
import './sync.css'

export const metadata: Metadata = {
  title: 'Card Counting Trainer',
  description: 'Build a steady Hi-Lo count with guided shoe practice, checkpoint feedback, replay, and saved progress.',
  applicationName: 'Counting',
  appleWebApp: { capable: true, title: 'Counting', statusBarStyle: 'black-translucent' },
  formatDetection: { telephone: false },
}

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  viewportFit: 'cover',
  themeColor: '#0b1d1b',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body className="min-h-screen text-white">
        {children}
        <RegisterServiceWorker />
      </body>
    </html>
  )
}
