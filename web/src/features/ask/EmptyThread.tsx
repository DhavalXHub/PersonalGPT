import { Notice } from "../../components/Notice";

interface EmptyThreadProps {
  gpuBusyWith: string | null;
  hasModels: boolean;
}

/** What a new conversation shows before the first message. */
export function EmptyThread({ gpuBusyWith, hasModels }: EmptyThreadProps) {
  return (
    <div className="frame py-16">
      <div className="lane flex flex-col gap-4">
      <h2 className="text-h2 font-semibold">What would you like to know?</h2>
      <p className="text-body text-muted">
        Everything stays on this laptop. Answers that use your files show where each sentence came from.
      </p>
      {!hasModels && (
        <Notice tone="warning">
          No assistant model is downloaded yet. Run <code className="font-mono">scripts\setup.ps1</code>, then reload this page.
        </Notice>
      )}
      {gpuBusyWith && (
        <Notice>
          The GPU is busy with {gpuBusyWith}. A small model will answer on the CPU, more slowly, until it finishes.
        </Notice>
      )}
      </div>
    </div>
  );
}
