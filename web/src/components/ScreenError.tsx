import { Component, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { Button } from "./Button";

interface Props {
  /** Changes when the user goes to another screen, which clears the error. */
  screen: string;
  children: ReactNode;
}

interface State {
  error: Error | null;
  screen: string;
}

/** Shows a plain error page in place of a screen that failed to draw or to load, instead of a blank app. */
export class ScreenError extends Component<Props, State> {
  override state: State = { error: null, screen: this.props.screen };

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error };
  }

  static getDerivedStateFromProps(props: Props, state: State): Partial<State> | null {
    return props.screen === state.screen ? null : { error: null, screen: props.screen };
  }

  override render() {
    const { error } = this.state;
    if (error === null) return this.props.children;
    // A screen's code is fetched when it is first opened; after an update the old file is gone.
    const stale = /dynamically imported module|Failed to fetch|Importing a module script failed/i.test(error.message);
    return (
      <div className="h-full overflow-y-auto">
        <div role="alert" className="mx-auto flex max-w-2xl flex-col gap-4 px-6 py-10">
          <h1 className="text-h1 font-semibold">This screen could not be shown</h1>
          {stale ? (
            <StaleReason />
          ) : (
            <p className="max-w-[62ch] text-body text-muted">
              Something went wrong while drawing it. Your conversations, files and memories are not affected. Reload to
              try again.
            </p>
          )}
          <p className="font-mono text-ui text-muted">{error.message}</p>
          <div>
            <Button
              variant="primary"
              onClick={() => {
                window.location.reload();
              }}
            >
              Reload
            </Button>
          </div>
        </div>
      </div>
    );
  }
}

/** A screen's code could not be fetched: either the app was updated, or its server is not running. */
function StaleReason() {
  const [server, setServer] = useState<"checking" | "up" | "down">("checking");
  useEffect(() => {
    fetch("/api/health", { cache: "no-store" }).then(
      (r) => {
        setServer(r.ok ? "up" : "down");
      },
      () => {
        setServer("down");
      },
    );
  }, []);
  return (
    <p className="max-w-[62ch] text-body text-muted" aria-live="polite">
      {server === "down"
        ? "PersonalGPT's server is not running. Start it with scripts\\start.ps1, then reload this page. Nothing you saved is lost."
        : "The app was updated or restarted while this page was open. Reload to get the new version. Nothing you saved is lost."}
    </p>
  );
}
