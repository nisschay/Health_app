"use client";
import { Toaster as Sonner, type ToasterProps } from "sonner";

/** Toasts styled with the app's colours; light or dark follows the page. */
export function Toaster(props: ToasterProps) {
  return (
    <Sonner
      style={
        {
          "--normal-bg": "var(--popover)",
          "--normal-text": "var(--popover-foreground)",
          "--normal-border": "var(--border)",
        } as React.CSSProperties
      }
      {...props}
    />
  );
}
