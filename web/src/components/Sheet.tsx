import { Dialog, DialogPanel, DialogTitle } from "@headlessui/react";
import { X } from "lucide-react";
import type { ReactNode } from "react";
import { IconButton } from "./Button";

interface SheetProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  width?: string;
  /** Which edge it slides in from. */
  side?: "left" | "right";
  /** False for content that brings its own padding, such as the conversation list. */
  padded?: boolean;
}

/** A panel that slides in from one edge. Focus is trapped inside, Escape closes it, and focus returns
 * to what opened it. */
export function Sheet({ open, onClose, title, children, width = "max-w-xl", side = "right", padded = true }: SheetProps) {
  const edge =
    side === "right"
      ? "right-0 justify-end"
      : "left-0 justify-start";
  const panel =
    side === "right"
      ? "border-l data-closed:translate-x-6"
      : "border-r data-closed:-translate-x-6";
  return (
    <Dialog open={open} onClose={onClose} className="relative z-40">
      <div className="fixed inset-0 bg-scrim" aria-hidden />
      <div className={`fixed inset-y-0 ${edge} flex w-full`}>
        <DialogPanel
          transition
          className={`flex h-full w-full ${width} flex-col ${panel} border-line bg-paper shadow-xl transition duration-180 ease-out-expo data-closed:opacity-0`}
        >
          <header className="flex items-center justify-between gap-4 border-b border-line py-2 pr-2 pl-6">
            <DialogTitle className="text-body font-semibold">{title}</DialogTitle>
            <IconButton label="Close" onClick={onClose}>
              <X className="size-5" strokeWidth={1.75} />
            </IconButton>
          </header>
          <div className={`min-h-0 flex-1 overflow-y-auto ${padded ? "px-6 py-5" : ""}`}>{children}</div>
        </DialogPanel>
      </div>
    </Dialog>
  );
}
