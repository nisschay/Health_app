"use client";
import { useState } from "react";
import { Label } from "@/components/ui/label";

const THEME_KEY = "health-app.theme";

function applyTheme(theme: string) {
  const dark =
    theme === "dark" ||
    (theme === "system" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark);
  // The screens not yet on the new design read data-theme.
  document.documentElement.dataset.theme = dark ? "dark" : "light";
}

export function ThemePicker() {
  const [theme, setTheme] = useState(() =>
    typeof window === "undefined"
      ? "system"
      : localStorage.getItem(THEME_KEY) || "system",
  );
  return (
    <div className="grid gap-2">
      <Label htmlFor="theme">Theme</Label>
      <select
        id="theme"
        className="h-9 rounded-md border border-input bg-transparent px-2 text-sm shadow-xs focus-visible:ring-2 focus-visible:ring-ring/50 focus-visible:outline-none w-48"
        value={theme}
        onChange={(e) => {
          const t = e.target.value;
          setTheme(t);
          localStorage.setItem(THEME_KEY, t);
          applyTheme(t);
        }}
      >
        <option value="system">System</option>
        <option value="light">Light</option>
        <option value="dark">Dark</option>
      </select>
    </div>
  );
}
