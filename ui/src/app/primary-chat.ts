// Server-authoritative designation, not a local browser hint or execution grant.
export type KnownPrimaryChat = { kind: 'known'; sessionId: string | null; revision: string | null };
export type PrimaryChatState =
  | { kind: 'loading' | 'unsupported' | 'unavailable' }
  | KnownPrimaryChat;

const endpoint = '/ui/api/primary-session';
const revisionPattern = /^[0-9a-f]{32}$/;
export const readPrimaryRevision = (value: unknown): string | null =>
  typeof value === 'string' && value.length === 32 && revisionPattern.test(value) ? value : null;

const parse = (payload: unknown): PrimaryChatState => {
  if (!payload || typeof payload !== 'object') return {kind:'unavailable'};
  const {session_id, revision} = payload as {session_id?:unknown;revision?:unknown};
  if (
    (session_id !== null && (typeof session_id !== 'string' || !session_id.trim()
      || session_id.trim() !== session_id || session_id.length > 256)) ||
    (revision !== null && readPrimaryRevision(revision) === null) ||
    (session_id !== null && revision === null)
  ) return {kind:'unavailable'};
  return {kind:'known',sessionId:session_id,revision:revision as string|null};
};

const PRIMARY_READ_TIMEOUT_MS = 6000;

export async function fetchPrimaryChat(): Promise<PrimaryChatState> {
  const controller = new AbortController();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const deadline = new Promise<PrimaryChatState>(resolve => {
    timer = setTimeout(() => {
      controller.abort();
      resolve({kind:'unavailable'});
    }, PRIMARY_READ_TIMEOUT_MS);
  });
  const read = async (): Promise<PrimaryChatState> => {
    try {
      const response = await fetch(endpoint, {signal:controller.signal, credentials: 'same-origin', cache: 'no-store'});
      if (response.status === 404 || response.status === 405) return {kind:'unsupported'};
      if (!response.ok) return {kind:'unavailable'};
      return parse(await response.json());
    } catch {
      return {kind:'unavailable'};
    }
  };
  // Bound both transport and body, even if an intermediary ignores
  // abort. The race has exactly one result, so late data cannot publish
  // over a later refresh. Never apply this to the designation mutation.
  try {
    return await Promise.race([read(), deadline]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

export async function updatePrimaryChat(
  sessionId: string | null,
  expectedRevision: string | null,
  expectedTargetHistoryRevision: string | null,
): Promise<{kind:'confirmed'; pointer: PrimaryChatState} | {kind:'conflict'|'unknown'}> {
  try {
    const response = await fetch(endpoint, {
      method:'PUT', credentials: 'same-origin', cache: 'no-store',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({
        session_id:sessionId,expected_revision:expectedRevision,
        expected_target_history_revision:expectedTargetHistoryRevision,
      }),
    });
    if (response.status === 409 || response.status === 404) return {kind:'conflict'};
    if (!response.ok) return {kind:'unknown'};
    const pointer = parse(await response.json());
    if (pointer.kind !== 'known' || pointer.sessionId !== sessionId || pointer.revision === null) return {kind:'unknown'};
    return {kind:'confirmed',pointer};
  } catch {
    // Outcome may be unknown after a failed response; never retry the write.
    return {kind:'unknown'};
  }
}
