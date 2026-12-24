import { ShieldQuestion } from "lucide-react";
import { useState } from "react";
import { sendJson } from "../../api/client";
import type { PendingAction } from "../../api/types";
import { Button } from "../../components/Button";

interface ApprovalRequestProps {
  action: PendingAction;
  onDecided: () => void;
  onError: (message: string) => void;
}

/** The exact action the assistant wants to take, waiting for the user's yes or no. */
export function ApprovalRequest({ action, onDecided, onError }: ApprovalRequestProps) {
  const [busy, setBusy] = useState(false);
  const decide = async (approve: boolean) => {
    setBusy(true);
    try {
      await sendJson("POST", `/api/actions/${action.id}`, { approve });
      onDecided();
    } catch (error) {
      onError(error instanceof Error ? error.message : "The decision could not be saved.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <section aria-label="Action waiting for your approval" className="lane rounded-control border border-accent/60 bg-surface px-4 py-3">
      <p className="flex items-center gap-2 text-ui font-medium">
        <ShieldQuestion aria-hidden className="size-4 text-accent" strokeWidth={1.75} />
        Waiting for your approval
      </p>
      <p className="mt-1.5 text-body">{action.summary}</p>
      <p className="mt-1 text-caption text-muted">Nothing happens until you choose.</p>
      <div className="mt-3 flex gap-2">
        <Button variant="primary" disabled={busy} onClick={() => void decide(true)}>
          Approve
        </Button>
        <Button variant="outline" disabled={busy} onClick={() => void decide(false)}>
          Decline
        </Button>
      </div>
    </section>
  );
}
