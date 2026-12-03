"use client";
import { useEffect, useState } from "react";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

export const THEME_KEY = "health-app.theme";

export function applyTheme(theme: string) {
  const dark =
    theme === "dark" ||
    (theme === "system" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark);
}

export function ThemePicker() {
  const [theme, setTheme] = useState(() =>
    typeof window === "undefined"
      ? "system"
      : localStorage.getItem(THEME_KEY) || "system",
  );
  useEffect(() => {
    if (theme !== "system") return;
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const follow = () => applyTheme("system");
    media.addEventListener("change", follow);
    return () => media.removeEventListener("change", follow);
  }, [theme]);
  return (
    <div className="grid gap-2">
      <Label htmlFor="theme">Theme</Label>
      <Select
        value={theme}
        onValueChange={(t) => {
          setTheme(t);
          localStorage.setItem(THEME_KEY, t);
          applyTheme(t);
        }}
      >
        <SelectTrigger id="theme" className="w-48">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="system">System</SelectItem>
          <SelectItem value="light">Light</SelectItem>
          <SelectItem value="dark">Dark</SelectItem>
        </SelectContent>
      </Select>
    </div>
  );
}
