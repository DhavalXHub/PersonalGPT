import { useEffect } from "react";

export interface Command {
  id: string;
  label: string;
  keys?: string;
  run: () => void;
}

function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
}

function matches(event: KeyboardEvent, keys: string): boolean {
  const parts = keys.toLowerCase().split("+");
  const key = parts.at(-1);
  const wantCtrl = parts.includes("ctrl");
  const wantShift = parts.includes("shift");
  // Punctuation such as "?" needs Shift on most layouts, so Shift only counts for letters and digits.
  const shiftMatters = key !== undefined && /^[a-z0-9]$/.test(key);
  const shiftOk = !shiftMatters || event.shiftKey === wantShift;
  return event.key.toLowerCase() === key && event.ctrlKey === wantCtrl && shiftOk && !event.altKey && !event.metaKey;
}

/** Global keyboard shortcuts. Plain-letter shortcuts are ignored while typing in a field. */
export function useShortcuts(commands: Command[]): void {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      for (const command of commands) {
        if (!command.keys || !matches(event, command.keys)) continue;
        if (!command.keys.toLowerCase().includes("ctrl") && isTyping(event.target)) continue;
        event.preventDefault();
        command.run();
        return;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [commands]);
}
