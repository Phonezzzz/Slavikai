import { useState } from 'react';
import { useLanguage } from '../language';

const options = [
  ['temperature', 'Temperature', 'number'], ['top_p', 'Top P', 'number'],
  ['max_tokens', 'Maximum output tokens', 'number'], ['mode', 'Configured mode', 'mode'],
  ['thinking_enabled', 'Thinking requested', 'bool'], ['reasoning_effort', 'Reasoning effort', 'effort'],
  ['reasoning_summary', 'Reasoning summary requested', 'bool'],
  ['reasoning_summary_wait', 'Wait for reasoning summary', 'bool'], ['diffusing', 'Diffusing requested', 'bool'],
  ['web_search_enabled', 'Web search requested', 'bool'],
] as const;
const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
const display = (value: unknown, kind: string): string => {
  if (value === null) return 'Not set';
  if (kind === 'number' && typeof value === 'number' && Number.isFinite(value)) return String(value);
  if (kind === 'bool' && typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (kind === 'mode' && (value === 'default' || value === 'planner')) return value;
  if (kind === 'effort' && ['instant', 'low', 'medium', 'high', 'max'].includes(value as string)) return value as string;
  return 'Unavailable';
};
function DocumentedSamplingEffects({ snapshot }: { snapshot: Record<string, unknown> }) {
  const { t } = useLanguage();
  const effects = snapshot.documented_sampling_effects;
  const values = snapshot.values;
  if (record(effects) && effects.basis === 'provider_documentation' && effects.profile === 'deepseek_flash'
    && record(values) && effects.thinking === values.thinking_enabled && record(effects.top_p)) {
    if (effects.thinking === false && effects.top_p.kind === 'fixed' && effects.top_p.value === 1) {
      return <p className="mt-2 text-xs text-zinc-400">{t('DeepSeek Flash documentation, not measured: Top P is fixed at 1.0 when thinking is off. The loaded value is still saved; it is not effective in this mode.')}</p>;
    }
    if (effects.thinking === true && record(effects.temperature) && effects.temperature.kind === 'ignored'
      && effects.top_p.kind === 'range' && effects.top_p.min === 0.95 && effects.top_p.max === 1) {
      return <p className="mt-2 text-xs text-zinc-400">{t('DeepSeek Flash documentation, not measured: Temperature has no effect in thinking mode. Top P applies in 0.95–1.0; smaller values are treated as 0.95. Temperature remains read only; Top P can be edited below.')}</p>;
    }
  }
  return <p className="mt-2 text-xs text-zinc-500">{t('Actual sampling effects are unverified. A saved value may be ignored or limited by the provider.')}</p>;
}

function ContextCapability({ snapshot }: { snapshot: Record<string, unknown> }) {
  const { t } = useLanguage();
  const cap = snapshot.context_capability;
  if (record(cap) && cap.status === 'verified' && cap.source === 'verified_capability'
    && typeof cap.context_limit_tokens === 'number' && Number.isSafeInteger(cap.context_limit_tokens) && cap.context_limit_tokens > 0) {
    return <p className="mt-2 text-xs text-zinc-400">{t('Saved provider-catalog evidence (not a live check): context limit')} {cap.context_limit_tokens} {t('tokens.')}</p>;
  }
  if (record(cap) && cap.status === 'configured'
    && typeof cap.context_limit_tokens === 'number' && Number.isSafeInteger(cap.context_limit_tokens) && cap.context_limit_tokens > 0) {
    return <p className="mt-2 text-xs text-zinc-400">{t('Context limit configured manually:')} {cap.context_limit_tokens} {t('tokens (not a provider-verified capability).')}</p>;
  }
  return <p className="mt-2 text-xs text-zinc-500">{t('Context limit: unknown (no verified provider evidence saved).')}</p>;
}

export function ModelConfigView({ snapshot }: { snapshot: unknown }) {
  const { t } = useLanguage();
  if (!record(snapshot) || snapshot.state !== 'available' || snapshot.basis !== 'loaded_default_model_at_refresh'
    || !record(snapshot.values) || !record(snapshot.presence) || !record(snapshot.identity)
    || typeof snapshot.source !== 'string' || typeof snapshot.identity.provider !== 'string' || typeof snapshot.identity.model !== 'string') return <p className="mt-4 text-xs text-zinc-500">{t('Saved model options are unavailable.')}</p>;
  const values = snapshot.values, presence = snapshot.presence;
  const unavailable = Array.isArray(snapshot.unavailable_fields) ? snapshot.unavailable_fields : [];
  return <section aria-label={t('Saved model options')} className="mt-4 border-t border-zinc-800 pt-4">
    <h4 className="text-sm font-medium text-zinc-200">{t('Saved model options · Read only')}</h4>
    <p className="mt-2 text-xs text-zinc-400">{snapshot.identity.provider} / {snapshot.identity.model}</p>
    <p className="mt-2 text-xs text-zinc-500">{t('Source:')} {snapshot.source}{t('. Loaded at Settings refresh, separately from your selection draft. Already running chats may use different options. Provider support varies; this is not a capability check.')}</p>
    <DocumentedSamplingEffects snapshot={snapshot} />
    <ContextCapability snapshot={snapshot} />
    <table className="mt-3 w-full text-left text-xs text-zinc-300"><thead><tr><th className="py-2">{t('Option')}</th><th>{t('Loaded value')}</th></tr></thead><tbody>
      {options.map(([key, label, kind]) => <tr key={key} className="border-t border-zinc-800"><th scope="row" className="py-2 font-normal">{t(label)}</th><td>{t(unavailable.includes(key) ? 'Unavailable' : display(values[key], kind))}</td></tr>)}
      {([['api_key', 'Credential override present'], ['base_url', 'Endpoint override present'], ['extra_headers', 'Additional headers present'], ['system_prompt', 'Prompt override present']] as const).map(([key, label]) => <tr key={key} className="border-t border-zinc-800"><th scope="row" className="py-2 font-normal">{t(label)}</th><td>{t(typeof presence[key] === 'boolean' ? presence[key] ? 'Yes' : 'No' : 'Unavailable')}</td></tr>)}
    </tbody></table>
    <p className="mt-3 text-xs text-zinc-500">{t('Presence flags describe the saved configuration, not active credential precedence. Credential, endpoint, header and prompt contents are not displayed. Change these options in the server configuration.')}</p>
    <p className="mt-2 text-xs text-zinc-500">{t('The saved web-search request does not report an executed search. Actual use depends on the selected model and runtime policy.')}</p>
  </section>;
}


type GenerationField = 'temperature' | 'top_p';
export type GenerationOptionsPatch = Partial<Record<GenerationField, number | null>>;
export type GenerationTarget = { provider: string; model: string };
const generationFields = [
  { key: 'temperature', label: 'Temperature', min: 0, max: 2, nullable: false },
  { key: 'top_p', label: 'Top P', min: 0, max: 1, nullable: true },
] as const;

type EditableField = { key: GenerationField; label: string; min: number; max: number; nullable: boolean; saved: number | null };
export function readGenerationOptions(snapshot: unknown): { target: GenerationTarget; fields: EditableField[] } | null {
  if (!record(snapshot) || snapshot.state !== 'available' || snapshot.basis !== 'loaded_default_model_at_refresh'
    || !record(snapshot.identity) || !record(snapshot.values) || !record(snapshot.editable_generation_options)
    || snapshot.editable_generation_options.basis !== 'adapter_serialization' || !record(snapshot.editable_generation_options.fields)) return null;
  const { provider, model } = snapshot.identity;
  if (typeof provider !== 'string' || !provider || typeof model !== 'string' || !model) return null;
  const advertised = snapshot.editable_generation_options.fields;
  const values = snapshot.values;
  const unavailable = Array.isArray(snapshot.unavailable_fields) ? snapshot.unavailable_fields : [];
  const fields: EditableField[] = [];
  for (const field of generationFields) {
    const spec = advertised[field.key], saved = values[field.key];
    // The server may advertise a narrower documented range (DeepSeek Flash
    // thinking Top P), never a wider one than this control understands.
    if (!record(spec) || typeof spec.min !== 'number' || typeof spec.max !== 'number'
      || !Number.isFinite(spec.min) || !Number.isFinite(spec.max)
      || spec.min < field.min || spec.max > field.max || spec.min >= spec.max
      || spec.nullable !== field.nullable || unavailable.includes(field.key)) continue;
    const editableField = { ...field, min: spec.min, max: spec.max };
    if (saved === null && field.nullable) fields.push({ ...editableField, saved });
    else if (typeof saved === 'number' && Number.isFinite(saved) && saved >= field.min && saved <= field.max) fields.push({ ...editableField, saved });
  }
  return fields.length ? { target: { provider, model }, fields } : null;
}

export function GenerationOptionsEditor({ snapshot, disabled, onSave }: {
  snapshot: unknown; disabled: boolean; onSave: (target: GenerationTarget, patch: GenerationOptionsPatch) => void;
}) {
  const editable = readGenerationOptions(snapshot);
  if (!editable) return null;
  return <GenerationOptionsForm key={JSON.stringify(editable)} {...editable} disabled={disabled} onSave={onSave} />;
}

function GenerationOptionsForm({ target, fields, disabled, onSave }: {
  target: GenerationTarget; fields: EditableField[]; disabled: boolean;
  onSave: (target: GenerationTarget, patch: GenerationOptionsPatch) => void;
}) {
  const { t } = useLanguage();
  const [draft, setDraft] = useState<Partial<Record<GenerationField, string>>>(() => Object.fromEntries(fields.map(field => [field.key, field.saved === null ? '' : String(field.saved)])));
  const patch: GenerationOptionsPatch = {};
  let valid = true;
  for (const field of fields) {
    const raw = draft[field.key] ?? '';
    const value = raw === '' ? null : Number(raw);
    if (value === null ? !field.nullable : !Number.isFinite(value) || value < field.min || value > field.max) valid = false;
    if (value !== field.saved) patch[field.key] = value;
  }
  return <section aria-label={t('Editable generation options')} className="mt-4 border-t border-zinc-800 pt-4">
    <h4 className="text-sm font-medium text-zinc-200">{t('Editable generation options')}</h4>
    <p className="mt-2 text-xs text-zinc-400">{target.provider} / {target.model}</p>
    <p className="mt-2 text-xs text-zinc-500">{t('Saved default only. Active runs and explicit chat overrides are unchanged; chats using this default may use new values on their next request. Adapter support is not a live compatibility check.')}</p>
    <div className="mt-3 grid gap-3 md:grid-cols-2">
      {fields.map(field => <label key={field.key} className="text-sm text-zinc-300">
        <span className="mb-1 block">{t(field.label)}</span>
        <input aria-label={t(field.label)} type="number" min={field.min} max={field.max} step="any" disabled={disabled}
          value={draft[field.key] ?? ''} onChange={event => {
            // A malformed numeric value must not be interpreted as a nullable reset.
            const value = event.currentTarget.validity.badInput ? 'invalid' : event.currentTarget.value;
            setDraft(current => ({ ...current, [field.key]: value }));
          }} className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-2 text-zinc-100 disabled:opacity-50" />
        <span className="text-xs text-zinc-500">{field.min}–{field.max}{field.nullable ? ` · ${t('Leave empty to use provider default')}` : ''}</span>
      </label>)}
    </div>
    <button type="button" disabled={disabled || !valid || Object.keys(patch).length === 0}
      onClick={() => { if (!disabled && valid && Object.keys(patch).length) onSave(target, patch); }}
      className="mt-3 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-sm text-zinc-100 disabled:opacity-50">{t('Save generation options')}</button>
  </section>;
}
