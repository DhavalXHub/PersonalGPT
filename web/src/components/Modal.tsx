import { Dialog, DialogPanel, DialogTitle } from "@headlessui/react";
import type { ReactNode } from "react";

interface ModalProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: ReactNode;
  width?: string;
}

/** A centred dialog. Focus is trapped inside and returned to the opener on close. */
export function Modal({ open, onClose, title, children, width = "max-w-md" }: ModalProps) {
  return (
    <Dialog open={open} onClose={onClose} className="relative z-50">
      <div className="fixed inset-0 bg-ink/25" aria-hidden />
      <div className="fixed inset-0 flex items-start justify-center p-4 pt-[12vh]">
        <DialogPanel
          transition
          className={`w-full ${width} rounded-sheet border border-line bg-paper p-6 shadow-xl transition duration-150 ease-out-expo data-closed:scale-98 data-closed:opacity-0`}
        >
          <DialogTitle className="mb-4 text-h3 font-semibold">{title}</DialogTitle>
          {children}
        </DialogPanel>
      </div>
    </Dialog>
  );
}
