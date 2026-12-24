export function Kbd({ children }: { children: string }) {
  return (
    <kbd className="inline-flex min-w-6 items-center justify-center rounded border border-line bg-raised px-1.5 font-sans text-caption text-muted">
      {children}
    </kbd>
  );
}
