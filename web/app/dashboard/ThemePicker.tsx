"use client";
import { useState } from "react";
import { Field } from "@/components/ui/field";
import { NativeSelect } from "@/components/ui/native-select";

const THEME_KEY = "health-app.theme";

function applyTheme(theme: string) {
  const dark =
    theme === "dark" ||
    (theme === "system" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark);
}

export function ThemePicker() {
  const [theme, setTheme] = useState(() =>
    typeof window === "undefined"
      ? "light"
      : localStorage.getItem(THEME_KEY) || "light",
  );
  return (
    <Field label="Theme" htmlFor="theme">
      <NativeSelect
        id="theme"
        className="w-48"
        value={theme}
        onChange={(e) => {
          const t = e.target.value;
          setTheme(t);
          localStorage.setItem(THEME_KEY, t);
          applyTheme(t);
        }}
      >
        <option value="light">Light</option>
        <option value="dark">Dark</option>
        <option value="system">Same as this device</option>
      </NativeSelect>
    </Field>
  );
}
