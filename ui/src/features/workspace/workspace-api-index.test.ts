import { afterEach, describe, expect, it, vi } from 'vitest';
import { postWorkspaceIndex } from './workspace-api';

const mockFetch = (payload: unknown, ok = true) => {
  vi.stubGlobal('fetch', vi.fn(async () => ({
    ok,
    status: ok ? 200 : 500,
    json: async () => payload,
    text: async () => JSON.stringify(payload),
  })));
};

afterEach(() => vi.unstubAllGlobals());

describe('postWorkspaceIndex', () => {
  it('ok:false body is an error, not a scan cap', async () => {
    mockFetch({ ok: false, truncated: true, errors: 1, message: '/secret/path' });
    await expect(postWorkspaceIndex({})).rejects.toThrow('Failed to index workspace.');
    await expect(postWorkspaceIndex({})).rejects.not.toThrow('/secret/path');
  });
  it('errors without cap stay distinct from cap', async () => {
    mockFetch({ ok: true, indexed_code: 1, indexed_docs: 0, skipped: 0, truncated: true, cap_reached: false, errors: 2 });
    const r = await postWorkspaceIndex({});
    expect(r.truncated).toBe(true);
    expect(r.capReached).toBe(false);
    expect(r.errors).toBe(2);
  });
  it('cap-only reports capReached', async () => {
    mockFetch({ ok: true, indexed_code: 2, indexed_docs: 0, skipped: 0, truncated: true, cap_reached: true, errors: 0 });
    const r = await postWorkspaceIndex({});
    expect(r.capReached).toBe(true);
    expect(r.errors).toBe(0);
  });
});
