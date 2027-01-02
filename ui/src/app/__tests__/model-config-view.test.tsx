import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { Settings } from '../components/Settings';
const config = { state: 'available', basis: 'loaded_default_model_at_refresh', source: 'Saved default model configuration with loader defaults', identity: { provider: 'local', model: 'saved-fixture' }, values: { temperature: 0.23, top_p: 0.61, max_tokens: 2345, mode: 'default', thinking_enabled: true, reasoning_effort: 'high', reasoning_summary: true, reasoning_summary_wait: false, diffusing: null, web_search_enabled: true }, presence: { api_key: true, base_url: true, extra_headers: true, system_prompt: true }, unavailable_fields: [], unsupported_fields: [] };
const setup = (owner = true, value: unknown = config) => {
  const mock = vi.fn(async (url: string, _init?: RequestInit) => {
    if (url === '/ui/api/settings') return new Response(JSON.stringify({ settings: { can_manage_installation: owner, preferences_subject: owner ? 'owner' : 'member', preferences_etag: 'tag', model: { provider: 'local', model: 'saved-fixture' }, model_config_snapshot: value } }));
    throw new Error(url);
  });
  vi.stubGlobal('fetch', mock);
  return mock;
};
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
const advanced = async () => {
  fireEvent.click(await screen.findByRole('button', { name: 'Models and connections' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Advanced saved model options' }));
};
it('shows saved safe values and presence flags without dirtying settings or probing a model', async () => {
  const mock = setup();
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  const region = await screen.findByRole('region', { name: 'Saved model options' });
  expect(within(region).getByText('0.23')).toBeTruthy();
  expect(within(region).getByText('2345')).toBeTruthy();
  expect(within(region).getByText('high')).toBeTruthy();
  expect(within(region).getByText(/local.*saved-fixture/)).toBeTruthy();
  expect(within(region).getByText(/Already running chats may use different options/)).toBeTruthy();
  expect(within(region).getByText(/Actual sampling effects are unverified/)).toBeTruthy();
  expect(within(region).getByRole('row', { name: 'Web search requested Yes' })).toBeTruthy();
  expect(within(region).queryByText(/loader does not restore this field/)).toBeNull();
  expect(region.querySelector('input,textarea,select')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Save changes' }));
  await screen.findByText('No changes to save.');
  expect(mock.mock.calls.some(([url, init]) => init?.method === 'POST' || url.startsWith('/ui/api/models') || url.includes('/capabilities'))).toBe(false);
});
it.each([null, { state: 'unavailable' }, { ...config, basis: 'active_chat' }])('does not invent saved options when unavailable', async value => {
  setup(true, value);
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  await screen.findByText('Saved model options are unavailable.');
  expect(screen.queryByText('0.7')).toBeNull();
});
it('never renders owner diagnostics to a member', async () => {
  setup(false);
  render(<Settings isOpen onClose={() => undefined} />);
  await screen.findByRole('button', { name: 'Memory' });
  expect(screen.queryByRole('button', { name: 'Models and connections' })).toBeNull();
  expect(screen.queryByText('0.23')).toBeNull();
});
it('keeps saved identity separate from an unsaved provider selection', async () => {
  const mock = setup();
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  fireEvent.change(screen.getByRole('combobox', { name: 'Provider' }), { target: { value: 'openrouter' } });
  const view = screen.getByRole('region', { name: 'Saved model options' });
  expect(within(view).getByText(/local.*saved-fixture/)).toBeTruthy();
  expect(mock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});
it('does not send the read-only snapshot when saving another Memory setting', async () => {
  const mock = setup();
  render(<Settings isOpen onClose={() => undefined} />);
  fireEvent.click(await screen.findByRole('button', { name: 'Memory' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Advanced memory settings' }));
  fireEvent.change(screen.getByRole('spinbutton', { name: 'Inbox size' }), { target: { value: '321' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save changes' }));
  await screen.findByText('Settings saved.');
  const writes = mock.mock.calls.filter(([, init]) => init?.method === 'POST');
  expect(writes).toHaveLength(1);
  expect(JSON.parse(writes[0][1]?.body as string)).toEqual(expect.objectContaining({ memory: expect.objectContaining({ inbox_max_items: 321 }) }));
  expect(JSON.parse(writes[0][1]?.body as string).model_config_snapshot).toBeUndefined();
  expect(JSON.parse(writes[0][1]?.body as string).model).toBeUndefined();
});
it('does not echo untrusted non-scalar values from malformed diagnostics', async () => {
  setup(true, { ...config, values: { ...config.values, temperature: 'SECRET_VALUE', mode: { secret: 'SECRET_OBJECT' } } });
  const h = render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  expect(h.container.textContent).not.toContain('SECRET_');
  expect(screen.getAllByText('Unavailable').length).toBeGreaterThan(0);
});

it.each([true, false])('shows the saved web-search request without granting or activating it (%s)', async value => {
  const mock = setup(true, { ...config, values: { ...config.values, web_search_enabled: value } });
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  const region = await screen.findByRole('region', { name: 'Saved model options' });
  expect(within(region).getByRole('row', { name: `Web search requested ${value ? 'Yes' : 'No'}` })).toBeTruthy();
  expect(region.querySelector('input,textarea,select')).toBeNull();
  expect(mock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});

const editable = { ...config, editable_generation_options: { basis: 'adapter_serialization', fields: {
  temperature: { min: 0, max: 2, nullable: false }, top_p: { min: 0, max: 1, nullable: true },
} } };
const generationSetup = (initial: unknown = editable, conflict = false) => {
  let snapshot = initial;
  const mock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url !== '/ui/api/settings') throw new Error(url);
    if (init?.method === 'POST') {
      if (conflict) {
        snapshot = { ...editable, identity: { provider: 'local', model: 'new-fixture' }, values: { ...editable.values, temperature: 0.9 } };
        return new Response(JSON.stringify({ error: { code: 'default_model_changed', message: 'Saved default model changed. Refresh Settings before editing.' } }), { status: 409 });
      }
      const options = JSON.parse(init.body as string).model.generation_options;
      snapshot = { ...(snapshot as typeof editable), values: { ...(snapshot as typeof editable).values, ...options } };
    }
    return new Response(JSON.stringify({ settings: { can_manage_installation: true, preferences_subject: 'owner', preferences_etag: 'tag', model: { provider: 'local', model: 'saved-fixture' }, model_config_snapshot: snapshot } }));
  });
  vi.stubGlobal('fetch', mock);
  return mock;
};
it('edits only advertised sampling fields in an explicit separate exact-route save and reads back persisted values', async () => {
  const mock = generationSetup();
  const onSaved = vi.fn();
  render(<Settings isOpen onClose={() => undefined} onSaved={onSaved} />);
  await advanced();
  const editor = await screen.findByRole('region', { name: 'Editable generation options' });
  fireEvent.change(screen.getByRole('combobox', { name: 'Provider' }), { target: { value: 'openrouter' } });
  const temperature = within(editor).getByRole('spinbutton', { name: 'Temperature' }) as HTMLInputElement;
  const topP = within(editor).getByRole('spinbutton', { name: 'Top P' }) as HTMLInputElement;
  expect(temperature.value).toBe('0.23');
  expect(topP.value).toBe('0.61');
  fireEvent.change(temperature, { target: { value: '0.4' } });
  fireEvent.change(topP, { target: { value: '' } });
  expect(mock.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(0);
  fireEvent.click(within(editor).getByRole('button', { name: 'Save generation options' }));
  await screen.findByText('Generation options saved.');
  const writes = mock.mock.calls.filter(([, init]) => init?.method === 'POST');
  expect(writes).toHaveLength(1);
  expect(JSON.parse(writes[0][1]?.body as string)).toEqual({ model: { provider: 'local', model: 'saved-fixture', generation_options: { temperature: 0.4, top_p: null } } });
  expect((screen.getByRole('spinbutton', { name: 'Temperature' }) as HTMLInputElement).value).toBe('0.4');
  expect((screen.getByRole('button', { name: 'Save generation options' }) as HTMLButtonElement).disabled).toBe(true);
  expect(mock.mock.calls.some(([url]) => url.includes('/models') || url.includes('/capabilities'))).toBe(false);
  expect(onSaved).not.toHaveBeenCalled(); // General save callback refreshes provider catalog.
  expect((screen.getByRole('combobox', { name: 'Provider' }) as HTMLSelectElement).value).toBe('openrouter');
});
it('refuses invalid values and ignores unsupported advertised fields; sends only changed allowed field', async () => {
  const mock = generationSetup({ ...editable, editable_generation_options: { basis: 'adapter_serialization', fields: { temperature: editable.editable_generation_options.fields.temperature, max_tokens: { min: 0, max: 10000, nullable: false } } } });
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  const editor = await screen.findByRole('region', { name: 'Editable generation options' });
  expect(within(editor).queryByRole('spinbutton', { name: 'Top P' })).toBeNull();
  expect(within(editor).getAllByRole('spinbutton')).toHaveLength(1);
  const temperature = within(editor).getByRole('spinbutton', { name: 'Temperature' });
  const save = within(editor).getByRole('button', { name: 'Save generation options' }) as HTMLButtonElement;
  fireEvent.change(temperature, { target: { value: '3' } });
  expect(save.disabled).toBe(true);
  fireEvent.change(temperature, { target: { value: '0.5' } });
  fireEvent.click(save);
  await screen.findByText('Generation options saved.');
  expect(JSON.parse(mock.mock.calls.filter(([, init])=>init?.method==='POST')[0][1]?.body as string).model.generation_options).toEqual({ temperature: 0.5 });
});
it('refreshes after 409, discards stale editor draft and does not retry the write', async () => {
  const mock = generationSetup(editable, true);
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  fireEvent.change(await screen.findByRole('spinbutton', { name: 'Temperature' }), { target: { value: '0.4' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save generation options' }));
  await screen.findByText('Saved default model changed. Refresh Settings before editing.');
  const editor = await screen.findByRole('region', { name: 'Editable generation options' });
  expect(within(editor).getByText(/local.*new-fixture/)).toBeTruthy();
  expect((within(editor).getByRole('spinbutton', { name: 'Temperature' }) as HTMLInputElement).value).toBe('0.9');
  expect(mock.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(1);
  expect(mock.mock.calls.filter(([url, init]) => url === '/ui/api/settings' && init?.method !== 'POST').length).toBeGreaterThanOrEqual(2);
});

it('separates saved Flash Top P from the documented fixed non-thinking value', async () => {
  const mock = generationSetup({
    ...editable,
    identity: { provider: 'deepseek', model: 'deepseek-flash' },
    values: { ...config.values, thinking_enabled: false },
    editable_generation_options: { basis: 'adapter_serialization', fields: { temperature: editable.editable_generation_options.fields.temperature } },
    documented_sampling_effects: { basis: 'provider_documentation', profile: 'deepseek_flash', thinking: false, top_p: { kind: 'fixed', value: 1 } },
  });
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  const view = await screen.findByRole('region', { name: 'Saved model options' });
  expect(within(view).getByRole('row', {name: 'Top P 0.61'})).toBeTruthy();
  expect(within(view).getByText(/Top P is fixed at 1.0 when thinking is off/)).toBeTruthy();
  const editor = screen.getByRole('region', { name: 'Editable generation options' });
  expect(within(editor).queryByRole('spinbutton', { name: 'Top P' })).toBeNull();
  expect(mock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);
});

it('edits only documented Flash thinking Top P and reads back the saved value', async () => {
  const mock = generationSetup({
    ...editable,
    identity: { provider: 'deepseek', model: 'deepseek-flash' },
    values: { ...config.values, thinking_enabled: true },
    editable_generation_options: { basis: 'adapter_serialization', fields: { top_p: { min: 0.95, max: 1, nullable: true } } },
    documented_sampling_effects: { basis: 'provider_documentation', profile: 'deepseek_flash', thinking: true, temperature: { kind: 'ignored' }, top_p: { kind: 'range', min: 0.95, max: 1 } },
  });
  render(<Settings isOpen onClose={() => undefined} />);
  await advanced();
  const view = await screen.findByRole('region', { name: 'Saved model options' });
  expect(within(view).getByText(/Temperature has no effect in thinking mode/)).toBeTruthy();
  expect(within(view).getByText(/0.95–1.0/)).toBeTruthy();
  expect(within(view).getByText(/not measured/)).toBeTruthy();
  expect(within(view).getByText(/Temperature remains read only; Top P can be edited below/)).toBeTruthy();
  const editor = screen.getByRole('region', { name: 'Editable generation options' });
  expect(within(editor).queryByRole('spinbutton', { name: 'Temperature' })).toBeNull();
  const topP = within(editor).getByRole('spinbutton', { name: 'Top P' }) as HTMLInputElement;
  expect(topP.value).toBe('0.61');
  expect(topP.min).toBe('0.95');
  expect(topP.max).toBe('1');
  const save = within(editor).getByRole('button', { name: 'Save generation options' }) as HTMLButtonElement;
  expect(save.disabled).toBe(true);
  fireEvent.change(topP, { target: { value: '0.97' } });
  expect(save.disabled).toBe(false);
  fireEvent.click(save);
  await screen.findByText('Generation options saved.');
  const writes = mock.mock.calls.filter(([, init]) => init?.method === 'POST');
  expect(writes).toHaveLength(1);
  expect(JSON.parse(writes[0][1]?.body as string)).toEqual({
    model: { provider: 'deepseek', model: 'deepseek-flash', generation_options: { top_p: 0.97 } },
  });
  expect((screen.getByRole('spinbutton', { name: 'Top P' }) as HTMLInputElement).value).toBe('0.97');
});
