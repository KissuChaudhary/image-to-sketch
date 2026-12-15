import type { Metadata } from 'next';
import { Bricolage_Grotesque, Plus_Jakarta_Sans, JetBrains_Mono } from 'next/font/google';
import './globals.css';

const bricolage = Bricolage_Grotesque({
  subsets: ['latin'],
  variable: '--font-display',
  display: 'swap',
});

const jakarta = Plus_Jakarta_Sans({
  subsets: ['latin'],
  variable: '--font-sans',
  display: 'swap',
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ['latin'],
  variable: '--font-mono',
  display: 'swap',
});

export const metadata: Metadata = {
  title: 'Plume — Procedural SVG Portrait Studio',
  description:
    'Client-side procedural pen-and-ink SVG portrait engine and non-photorealistic rendering research laboratory.',
  openGraph: {
    title: 'Plume — Procedural SVG Portrait Studio',
    description:
      'Client-side procedural pen-and-ink SVG portrait engine and non-photorealistic rendering research laboratory.',
    type: 'website',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Plume — Procedural SVG Portrait Studio',
    description:
      'Client-side procedural pen-and-ink SVG portrait engine and non-photorealistic rendering research laboratory.',
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${bricolage.variable} ${jakarta.variable} ${jetbrainsMono.variable}`}
    >
      <body
        suppressHydrationWarning
        className="font-sans antialiased bg-[#F4F4F2] text-[#111111] selection:bg-[#2563EB]/15 selection:text-[#111111]"
      >
        {children}
      </body>
    </html>
  );
}
