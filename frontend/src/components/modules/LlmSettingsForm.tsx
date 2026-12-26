"use client";

import { BrutalButton } from "@/components/brutal/BrutalButton";
import { BrutalInput } from "@/components/brutal/BrutalInput";
import { BrutalPanel } from "@/components/brutal/BrutalPanel";
import { LlmChoice, LlmProviderId, Settings } from "@/lib/api/types";
import { useUpdateLlmMutation } from "@/react-query/mutations/useWorkspaceMutations";
import { useState } from "react";

const LABEL = "flex flex-col gap-1 font-mono text-xs uppercase text-[var(--cm-text-muted)]";

export function LlmSettingsForm({ settings }: { settings: Settings }) {
  const [draft, setDraft] = useState<LlmChoice>(settings.llm);
  const save = useUpdateLlmMutation();
  const selected = settings.llmProviders.find((p) => p.provider === draft.provider);

  function selectProvider(id: LlmProviderId) {
    const next = settings.llmProviders.find((p) => p.provider === id);
    if (!next) return;
    save.reset();
    setDraft({ provider: next.provider, model: next.model, fastModel: next.fastModel });
  }

  return (
    <BrutalPanel>
      <form
        className="flex flex-col gap-4"
        onSubmit={(e) => {
          e.preventDefault();
          save.mutate(draft);
        }}
      >
        <p className="font-mono text-xs uppercase text-[var(--cm-text-muted)]">AI model</p>
        <label className={LABEL}>
          Provider
          <select
            value={draft.provider}
            onChange={(e) => selectProvider(e.target.value as LlmProviderId)}
            className="border-2 border-[var(--cm-border)] bg-[var(--cm-bg)] px-3 py-2 text-sm normal-case text-[var(--cm-text)]"
          >
            {settings.llmProviders.map((p) => (
              <option key={p.provider} value={p.provider}>
                {p.label}
                {p.configured ? "" : " (no API key)"}
              </option>
            ))}
          </select>
        </label>
        <label className={LABEL}>
          Main model, writes replies
          <BrutalInput
            value={draft.model}
            onChange={(e) => setDraft({ ...draft, model: e.target.value })}
            maxLength={100}
            required
          />
        </label>
        <label className={LABEL}>
          Fast model, plans searches and checks facts
          <BrutalInput
            value={draft.fastModel}
            onChange={(e) => setDraft({ ...draft, fastModel: e.target.value })}
            maxLength={100}
            required
          />
        </label>
        <p className="text-xs font-body text-[var(--cm-text-muted)]">
          Chat excerpts are sent to the provider you pick. No retraining or reindexing is needed.
        </p>
        {selected && !selected.configured ? (
          <p className="text-xs font-body text-[var(--cm-warning)]">
            Set {selected.keyEnv} in backend/.env and restart the API to use {selected.label}.
          </p>
        ) : null}
        {save.error ? (
          <p role="alert" className="text-xs font-body text-[var(--cm-error)]">
            {save.error.message}
          </p>
        ) : null}
        <div className="flex items-center gap-3">
          <BrutalButton type="submit" disabled={save.isPending || !selected?.configured}>
            {save.isPending ? "Saving…" : "Save"}
          </BrutalButton>
          {save.isSuccess ? (
            <span role="status" className="font-mono text-xs uppercase">
              Saved
            </span>
          ) : null}
        </div>
      </form>
    </BrutalPanel>
  );
}
