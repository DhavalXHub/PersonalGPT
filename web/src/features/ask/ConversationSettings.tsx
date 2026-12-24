import { Field, Label, Select, Textarea } from "@headlessui/react";
import { useState } from "react";
import type { ConversationDetail, Persona } from "../../api/types";
import { Button } from "../../components/Button";
import { Sheet } from "../../components/Sheet";

interface ConversationSettingsProps {
  open: boolean;
  conversation: ConversationDetail;
  personas: Persona[];
  onClose: () => void;
  onSave: (changes: { persona_id: string | null; system_prompt: string }) => void;
}

export function ConversationSettings({ open, conversation, personas, onClose, onSave }: ConversationSettingsProps) {
  return (
    <Sheet open={open} onClose={onClose} title="Conversation settings" width="max-w-lg">
      {open && <SettingsForm key={conversation.id} conversation={conversation} personas={personas} onSave={onSave} onCancel={onClose} />}
    </Sheet>
  );
}

function SettingsForm({ conversation, personas, onSave, onCancel }: { conversation: ConversationDetail; personas: Persona[]; onSave: ConversationSettingsProps["onSave"]; onCancel: () => void }) {
  const [personaId, setPersonaId] = useState(conversation.persona_id ?? "");
  const [prompt, setPrompt] = useState(conversation.system_prompt);
  return (
    <form
      className="flex flex-col gap-5"
      onSubmit={(event) => {
        event.preventDefault();
        onSave({ persona_id: personaId || null, system_prompt: prompt });
      }}
    >
      <Field>
        <Label className="text-ui font-medium">Persona</Label>
        <Select
          value={personaId}
          onChange={(event) => {
            setPersonaId(event.target.value);
          }}
          className="mt-1 min-h-11 w-full rounded-control border border-line bg-raised px-3 text-body"
        >
          <option value="">None</option>
          {personas.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
        </Select>
        <p className="mt-1 text-caption text-muted">Personas are managed in Settings.</p>
      </Field>
      <Field>
        <Label className="text-ui font-medium">System prompt for this conversation</Label>
        <Textarea
          value={prompt}
          maxLength={8000}
          rows={8}
          onChange={(event) => {
            setPrompt(event.target.value);
          }}
          placeholder="For example: answer in short bullet points."
          className="mt-1 w-full resize-y rounded-control border border-line bg-raised px-3 py-2 text-body placeholder:text-muted"
        />
      </Field>
      <div className="flex justify-end gap-2">
        <Button variant="quiet" onClick={onCancel}>
          Cancel
        </Button>
        <Button variant="primary" type="submit">
          Save
        </Button>
      </div>
    </form>
  );
}
