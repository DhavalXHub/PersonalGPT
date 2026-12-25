import { Radio, RadioGroup } from "@headlessui/react";
import type { ThemeChoice } from "../../app/theme";
import { Notice } from "../../components/Notice";
import { Personas } from "./Personas";
import { Voice } from "./VoiceSettings";
import { WritingStyle } from "./WritingStyle";
import { YourData } from "./YourData";

interface SettingsScreenProps {
  theme: ThemeChoice;
  onTheme: (theme: ThemeChoice) => void;
  themeError: string | null;
}

const THEMES: { value: ThemeChoice; label: string }[] = [
  { value: "system", label: "Match Windows" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

export function SettingsScreen({ theme, onTheme, themeError }: SettingsScreenProps) {
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-2xl flex-col gap-10 px-6 py-10">
        <h1 className="text-h1 font-semibold">Settings</h1>
        <section aria-labelledby="appearance">
          <h2 id="appearance" className="text-h3 font-semibold">
            Appearance
          </h2>
          <RadioGroup value={theme} onChange={onTheme} aria-label="Theme" className="mt-3 flex flex-wrap gap-2">
            {THEMES.map((t) => (
              <Radio key={t.value} value={t.value} className="inline-flex min-h-11 cursor-pointer items-center rounded-control border border-line px-4 text-ui data-checked:border-ink data-checked:font-medium data-focus:outline-2 data-focus:outline-accent">
                {t.label}
              </Radio>
            ))}
          </RadioGroup>
          {themeError && (
            <div className="mt-3">
              <Notice tone="error">{themeError}</Notice>
            </div>
          )}
        </section>
        <Voice />
        <WritingStyle />
        <Personas />
        <YourData />
      </div>
    </div>
  );
}

