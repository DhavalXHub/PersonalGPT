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
}

/** A panel that slides in from the right. Focus is trapped inside and returned on close. */
export function Sheet({ open, onClose, title, children, width = "max-w-xl" }: SheetProps) {
  return (
    <Dialog open={open} onClose={onClose} className="relative z-40">
      <div className="fixed inset-0 bg-ink/20" aria-hidden />
      <div className="fixed inset-y-0 right-0 flex w-full justify-end">
        <DialogPanel
          transition
          className={`flex h-full w-full ${width} flex-col border-l border-line bg-paper shadow-xl transition duration-180 ease-out-expo data-closed:translate-x-6 data-closed:opacity-0`}
        >
          <header className="flex items-center justify-between gap-4 border-b border-line py-2 pr-2 pl-6">
            <DialogTitle className="text-body font-semibold">{title}</DialogTitle>
            <IconButton label="Close" onClick={onClose}>
              <X className="size-5" strokeWidth={1.75} />
            </IconButton>
          </header>
          <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">{children}</div>
        </DialogPanel>
      </div>
    </Dialog>
  );
}
