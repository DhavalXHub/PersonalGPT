import { useEffect } from "react";

export type ThemeChoice = "system" | "light" | "dark";

function systemTheme(): "light" | "dark" {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

/** Keep <html data-theme> in step with the chosen theme and, for "system", with the OS setting. */
export function useTheme(choice: ThemeChoice): void {
  useEffect(() => {
    const apply = () => {
      document.documentElement.dataset.theme = choice === "system" ? systemTheme() : choice;
    };
    apply();
    if (choice !== "system") return;
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    query.addEventListener("change", apply);
    return () => {
      query.removeEventListener("change", apply);
    };
  }, [choice]);
}
