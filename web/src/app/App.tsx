import { Bookmark, ClipboardCheck, FlaskConical, FolderOpen, Keyboard, MessageSquare, Settings, ShieldCheck } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { getJson, sendJson } from "../api/client";
import type { Settings as SavedSettings } from "../api/types";
import { ScreenError } from "../components/ScreenError";
import { CommandPalette } from "../features/palette/CommandPalette";
import { ShortcutsDialog } from "../features/palette/ShortcutsDialog";
import { ResourcesPopover } from "../features/status/ResourcesPopover";
import type { Command } from "./commands";
import { useShortcuts } from "./commands";
import { navigate, useRoute } from "./route";
import type { Route } from "./route";
import { useTheme } from "./theme";
import type { ThemeChoice } from "./theme";
import { railItem } from "./rail";

// Each screen is its own file, fetched when first opened, so a screen does not wait for the code of
// the others (the answer renderer with its syntax highlighting is most of the total).
const AskScreen = lazy(() => import("../features/ask/AskScreen").then((m) => ({ default: m.AskScreen })));
const FilesScreen = lazy(() => import("../features/files/FilesScreen").then((m) => ({ default: m.FilesScreen })));
const MemoryScreen = lazy(() => import("../features/memory/MemoryScreen").then((m) => ({ default: m.MemoryScreen })));
const ForgeScreen = lazy(() => import("../features/forge/ForgeScreen").then((m) => ({ default: m.ForgeScreen })));
const EvaluationScreen = lazy(() => import("../features/evaluation/EvaluationScreen").then((m) => ({ default: m.EvaluationScreen })));
const PrivacyScreen = lazy(() => import("../features/privacy/PrivacyScreen").then((m) => ({ default: m.PrivacyScreen })));
const SettingsScreen = lazy(() => import("../features/settings/SettingsScreen").then((m) => ({ default: m.SettingsScreen })));

const NAV: { screen: Route["screen"]; label: string; icon: LucideIcon }[] = [
  { screen: "ask", label: "Ask", icon: MessageSquare },
  { screen: "files", label: "Files", icon: FolderOpen },
  { screen: "memory", label: "Memory", icon: Bookmark },
  { screen: "forge", label: "Forge", icon: FlaskConical },
  { screen: "evaluation", label: "Evaluation", icon: ClipboardCheck },
  { screen: "privacy", label: "Privacy", icon: ShieldCheck },
  { screen: "settings", label: "Settings", icon: Settings },
];

const TITLES: Record<Route["screen"], string> = { ask: "Ask", files: "My files", memory: "Memory", forge: "Forge studio", evaluation: "Evaluation", privacy: "Privacy", settings: "Settings" };

export function App() {
  const route = useRoute();
  const [theme, setTheme] = useState<ThemeChoice>("system");
  const [themeError, setThemeError] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  useTheme(theme);

  // A saved theme is a convenience: if it cannot be read, the default applies, and each screen
  // reports a server it cannot reach on its own.
  useEffect(() => {
    getJson<SavedSettings>("/api/settings").then(
      (saved) => {
        if (saved.theme) setTheme(saved.theme);
      },
      () => undefined,
    );
  }, []);

  useEffect(() => {
    document.title = `${TITLES[route.screen]} · PersonalGPT`;
  }, [route.screen]);

  const chooseTheme = useCallback((next: ThemeChoice) => {
    setTheme(next);
    setThemeError(null);
    sendJson("PUT", "/api/settings", { values: { theme: next } }).catch(() => {
      setThemeError("The theme changed in this window but could not be saved, so the next start uses the old one.");
    });
  }, []);

  const commands = useMemo<Command[]>(
    () => [
      { id: "palette", label: "Open the command palette", keys: "Ctrl+K", run: () => { setPaletteOpen(true); } },
      { id: "new", label: "New conversation", keys: "Ctrl+Shift+O", run: () => { navigate({ screen: "ask", conversationId: null }); } },
      { id: "focus", label: "Write a message", keys: "/", run: () => { document.getElementById("composer")?.focus(); } },
      { id: "ask", label: "Go to Ask", run: () => { navigate({ screen: "ask", conversationId: null }); } },
      { id: "files", label: "Go to My files", run: () => { navigate({ screen: "files" }); } },
      { id: "memory", label: "Go to Memory", run: () => { navigate({ screen: "memory" }); } },
      { id: "forge", label: "Go to Forge studio", run: () => { navigate({ screen: "forge" }); } },
      { id: "evaluation", label: "Go to Evaluation", run: () => { navigate({ screen: "evaluation" }); } },
      { id: "privacy", label: "Go to Privacy", run: () => { navigate({ screen: "privacy" }); } },
      { id: "settings", label: "Go to Settings", run: () => { navigate({ screen: "settings" }); } },
      { id: "light", label: "Use the light theme", run: () => { chooseTheme("light"); } },
      { id: "dark", label: "Use the dark theme", run: () => { chooseTheme("dark"); } },
      { id: "system", label: "Match the Windows theme", run: () => { chooseTheme("system"); } },
      { id: "shortcuts", label: "Show keyboard shortcuts", keys: "?", run: () => { setShortcutsOpen(true); } },
    ],
    [chooseTheme],
  );
  useShortcuts(commands);

  return (
    <div className="flex h-dvh min-h-0 bg-paper text-ink">
      <a href="#main" className="sr-only z-50 rounded-control bg-ink px-4 py-2 text-on-ink focus:not-sr-only focus:fixed focus:top-2 focus:left-2">
        Skip to content
      </a>
      <nav aria-label="Main" className="flex w-20 shrink-0 flex-col gap-1 overflow-y-auto border-r border-line bg-paper p-2">
        <img src="/favicon.svg" alt="PersonalGPT" className="mx-auto mt-1 mb-4 size-8" />
        {NAV.map((item) => {
          const Icon = item.icon;
          const current = route.screen === item.screen;
          return (
            <a
              key={item.screen}
              href={item.screen === "ask" ? "#/ask" : `#/${item.screen}`}
              aria-current={current ? "page" : undefined}
              className={`${railItem} aria-[current=page]:bg-surface aria-[current=page]:font-medium aria-[current=page]:text-ink`}
            >
              <Icon aria-hidden className="size-5 shrink-0" strokeWidth={1.75} />
              {item.label}
            </a>
          );
        })}
        <div className="mt-auto flex flex-col gap-1">
          <ResourcesPopover />
          <button
            type="button"
            onClick={() => {
              setShortcutsOpen(true);
            }}
            className={railItem}
          >
            <Keyboard aria-hidden className="size-5 shrink-0" strokeWidth={1.75} />
            Shortcuts
          </button>
        </div>
      </nav>
      <main id="main" className="min-w-0 flex-1">
        <ScreenError screen={route.screen}>
          <Suspense fallback={null}>
          {route.screen === "ask" && <AskScreen key="ask" conversationId={route.conversationId} />}
          {route.screen === "files" && <FilesScreen />}
          {route.screen === "memory" && <MemoryScreen />}
          {route.screen === "forge" && <ForgeScreen />}
          {route.screen === "evaluation" && <EvaluationScreen />}
          {route.screen === "privacy" && <PrivacyScreen />}
          {route.screen === "settings" && <SettingsScreen theme={theme} onTheme={chooseTheme} themeError={themeError} />}
          </Suspense>
        </ScreenError>
      </main>
      <CommandPalette
        open={paletteOpen}
        onClose={() => {
          setPaletteOpen(false);
        }}
        commands={commands}
      />
      <ShortcutsDialog
        open={shortcutsOpen}
        onClose={() => {
          setShortcutsOpen(false);
        }}
        commands={commands}
      />
    </div>
  );
}
