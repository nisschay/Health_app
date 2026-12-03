import type { Metadata } from "next";
import localFont from "next/font/local";
import { AuthProvider } from "@/lib/auth-context";
import { Toaster } from "@/components/ui/sonner";
import BackendWakeupOverlay from "./BackendWakeupOverlay";

// Tailwind plus the old styles, layered so the two designs can sit side by side (see tailwind.css).
import "./tailwind.css";

// Fonts ship with the app. next/font/google downloaded them during the build, and when
// Google answered badly the Vercel build failed ("An error occurred in next/font").
const bodyFont = localFont({
  src: "../node_modules/@fontsource-variable/figtree/files/figtree-latin-wght-normal.woff2",
  weight: "300 900",
  variable: "--font-body-face",
  display: "swap",
});
const displayFont = localFont({
  src: "../node_modules/@fontsource-variable/newsreader/files/newsreader-latin-wght-normal.woff2",
  weight: "200 800",
  variable: "--font-display-face",
  display: "swap",
});

// The new screens' font. The old screens keep theirs until they move over.
const geistSans = localFont({
  src: "../node_modules/geist/dist/fonts/geist-sans/Geist-Variable.woff2",
  weight: "100 900",
  variable: "--font-sans",
  display: "swap",
});

// Applies the saved theme before the first paint, and keeps "System" in step with the device. The old screens
// read data-theme; the new ones read the "dark" class.
const themeScript = `try { const m = matchMedia("(prefers-color-scheme: dark)"); const apply = () => { const t = localStorage.getItem("health-app.theme"); const dark = t === "dark" || ((!t || t === "system") && m.matches); document.documentElement.classList.toggle("dark", dark); document.documentElement.dataset.theme = dark ? "dark" : "light"; }; apply(); m.addEventListener("change", apply); } catch {}`;

export const metadata: Metadata = {
  title: "LabTrail",
  description:
    "Follow your family’s lab results over time. Not medical advice.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en-IN"
      suppressHydrationWarning
      className={`${bodyFont.variable} ${displayFont.variable} ${geistSans.variable}`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body>
        <AuthProvider>{children}</AuthProvider>
        <BackendWakeupOverlay />
        <Toaster position="top-center" />
      </body>
    </html>
  );
}
