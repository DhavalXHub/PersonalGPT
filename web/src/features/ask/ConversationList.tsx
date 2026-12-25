import { Menu, MenuButton, MenuItem, MenuItems } from "@headlessui/react";
import { Download, Ellipsis, Pencil, Pin, PinOff, Plus, Search, Trash2 } from "lucide-react";
import { useState } from "react";
import type { Conversation } from "../../api/types";
import { Button } from "../../components/Button";
import { Modal } from "../../components/Modal";

/** The server sends at most this many conversations (assistant/conversations.py, `search`). */
const LIST_LIMIT = 200;

interface ConversationListProps {
  conversations: Conversation[];
  activeId: string | null;
  query: string;
  onQuery: (query: string) => void;
  onNew: () => void;
  onOpen: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onPin: (id: string, pinned: boolean) => void;
  onDelete: (id: string) => void;
}

export function ConversationList(props: ConversationListProps) {
  const { conversations, activeId, query } = props;
  const [renaming, setRenaming] = useState<Conversation | null>(null);
  const [deleting, setDeleting] = useState<Conversation | null>(null);
  const pinned = conversations.filter((c) => c.pinned);
  const rest = conversations.filter((c) => !c.pinned);

  return (
    <nav aria-label="Conversations" className="flex h-full min-h-0 flex-col">
      <div className="flex flex-col gap-2 p-3">
        <Button icon={<Plus aria-hidden className="size-4" strokeWidth={2} />} onClick={props.onNew}>
          New conversation
        </Button>
        <label className="relative block">
          <span className="sr-only">Search conversations</span>
          <Search aria-hidden className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted" strokeWidth={1.75} />
          <input
            type="search"
            value={query}
            placeholder="Search"
            onChange={(event) => {
              props.onQuery(event.target.value);
            }}
            className="min-h-11 w-full rounded-control border border-line bg-paper pr-3 pl-9 text-ui placeholder:text-muted"
          />
        </label>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
        {conversations.length === 0 && <p className="px-3 py-2 text-ui text-muted">{query ? "No conversation matches." : "No conversations yet."}</p>}
        {pinned.length > 0 && <Group title="Pinned" items={pinned} {...props} onRenameStart={setRenaming} onDeleteStart={setDeleting} activeId={activeId} />}
        {rest.length > 0 && <Group title={pinned.length > 0 ? "Recent" : null} items={rest} {...props} onRenameStart={setRenaming} onDeleteStart={setDeleting} activeId={activeId} />}
        {conversations.length >= LIST_LIMIT && (
          <p className="px-3 py-2 text-ui text-muted">
            {query ? `Showing the ${String(LIST_LIMIT)} most recent matches. Add a word to narrow it.` : `Showing the ${String(LIST_LIMIT)} most recent. Search to find older ones.`}
          </p>
        )}
      </div>
      <RenameDialog
        conversation={renaming}
        onClose={() => {
          setRenaming(null);
        }}
        onSave={(title) => {
          if (renaming) props.onRename(renaming.id, title);
          setRenaming(null);
        }}
      />
      <Modal
        open={deleting !== null}
        onClose={() => {
          setDeleting(null);
        }}
        title="Delete this conversation?"
      >
        <p className="text-body">
          “{deleting?.title}” and all its messages will be removed from this laptop. This cannot be undone.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <Button
            variant="quiet"
            onClick={() => {
              setDeleting(null);
            }}
          >
            Keep it
          </Button>
          <Button
            variant="danger"
            onClick={() => {
              if (deleting) props.onDelete(deleting.id);
              setDeleting(null);
            }}
          >
            Delete
          </Button>
        </div>
      </Modal>
    </nav>
  );
}

interface GroupProps extends ConversationListProps {
  title: string | null;
  items: Conversation[];
  onRenameStart: (c: Conversation) => void;
  onDeleteStart: (c: Conversation) => void;
}

function Group({ title, items, activeId, onOpen, onPin, onRenameStart, onDeleteStart }: GroupProps) {
  return (
    <section className="mt-2">
      {title && <h2 className="px-3 pb-1 text-caption font-medium text-muted">{title}</h2>}
      <ul>
        {items.map((c) => (
          <li key={c.id} className="group relative flex items-center">
            <a
              href={`#/ask/${c.id}`}
              aria-current={c.id === activeId ? "page" : undefined}
              onClick={(event) => {
                event.preventDefault();
                onOpen(c.id);
              }}
              className="flex min-h-11 min-w-0 flex-1 items-center rounded-control px-3 pr-11 text-ui hover:bg-paper aria-[current=page]:bg-paper aria-[current=page]:font-medium"
            >
              <span className="truncate">{c.title}</span>
            </a>
            <Menu>
              <MenuButton aria-label={`Actions for ${c.title}`} className="absolute right-0 inline-flex size-11 items-center justify-center rounded-control text-muted opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 hover:text-ink data-open:opacity-100">
                <Ellipsis aria-hidden className="size-4" strokeWidth={1.75} />
              </MenuButton>
              <MenuItems anchor="bottom end" className="z-50 w-48 rounded-sheet border border-line bg-raised p-1 shadow-lg focus:outline-none">
                <Item icon={c.pinned ? PinOff : Pin} label={c.pinned ? "Unpin" : "Pin"} onClick={() => { onPin(c.id, !c.pinned); }} />
                <Item icon={Pencil} label="Rename" onClick={() => { onRenameStart(c); }} />
                <MenuItem>
                  <a href={`/api/conversations/${c.id}/export.md`} download className="flex min-h-11 items-center gap-2 rounded-control px-3 text-ui data-focus:bg-surface">
                    <Download aria-hidden className="size-4 text-muted" strokeWidth={1.75} />
                    Export as Markdown
                  </a>
                </MenuItem>
                <Item icon={Trash2} label="Delete" danger onClick={() => { onDeleteStart(c); }} />
              </MenuItems>
            </Menu>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Item({ icon: Icon, label, onClick, danger = false }: { icon: typeof Pin; label: string; onClick: () => void; danger?: boolean }) {
  return (
    <MenuItem>
      <button type="button" onClick={onClick} className={`flex min-h-11 w-full items-center gap-2 rounded-control px-3 text-ui data-focus:bg-surface ${danger ? "text-danger" : ""}`}>
        <Icon aria-hidden className={`size-4 ${danger ? "" : "text-muted"}`} strokeWidth={1.75} />
        {label}
      </button>
    </MenuItem>
  );
}

function RenameDialog({ conversation, onClose, onSave }: { conversation: Conversation | null; onClose: () => void; onSave: (title: string) => void }) {
  return (
    <Modal open={conversation !== null} onClose={onClose} title="Rename conversation">
      {conversation && <RenameForm initial={conversation.title} onCancel={onClose} onSave={onSave} />}
    </Modal>
  );
}

function RenameForm({ initial, onCancel, onSave }: { initial: string; onCancel: () => void; onSave: (title: string) => void }) {
  const [title, setTitle] = useState(initial);
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        if (title.trim()) onSave(title.trim());
      }}
    >
      <label htmlFor="rename" className="text-ui font-medium">
        Title
      </label>
      <input
        id="rename"
        autoFocus
        maxLength={200}
        value={title}
        onChange={(event) => {
          setTitle(event.target.value);
        }}
        className="mt-1 min-h-11 w-full rounded-control border border-line bg-raised px-3 text-body"
      />
      <div className="mt-6 flex justify-end gap-2">
        <Button variant="quiet" onClick={onCancel}>
          Cancel
        </Button>
        <Button variant="primary" type="submit" disabled={!title.trim()}>
          Save
        </Button>
      </div>
    </form>
  );
}

