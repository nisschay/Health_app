import type { Metadata } from "next";
import localFont from "next/font/local";
import { AuthProvider } from "@/lib/auth-context";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Toaster } from "@/components/ui/sonner";
import BackendWakeupOverlay from "./BackendWakeupOverlay";

import "./globals.css";

// Fonts ship with the app. next/font/google downloads them during the build, and when
// Google answered badly the Vercel build failed ("An error occurred in next/font").
const geistSans = localFont({
  src: "../node_modules/geist/dist/fonts/geist-sans/Geist-Variable.woff2",
  weight: "100 900",
  variable: "--font-sans",
  display: "swap",
});

export const metadata: Metadata = {
  title: "LabTrail",
  description: "Follow your family’s lab results over time. Not medical advice.",
};

// Applies the saved theme before the first paint, so a dark-mode user never sees a white flash.
const themeScript = `try { const t = localStorage.getItem("health-app.theme"); const dark = t === "dark" || ((!t || t === "system") && matchMedia("(prefers-color-scheme: dark)").matches); document.documentElement.classList.toggle("dark", dark); } catch {}`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en-IN" suppressHydrationWarning className={geistSans.variable}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body className="min-h-svh bg-background font-sans text-foreground antialiased">
        <TooltipProvider>
          <AuthProvider>{children}</AuthProvider>
        </TooltipProvider>
        <BackendWakeupOverlay />
        <Toaster position="top-center" />
      </body>
    </html>
  );
}
