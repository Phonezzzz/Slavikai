import { useEffect, useRef, useState } from 'react';
import { useLanguage } from '../language';

type Account = { id: string; label: string; provider: string | null; status: string };
type Snapshot = {
  status: 'enabled' | 'unavailable';
  accounts: Account[];
  authorization_status: string | null;
};

const API_PATH = '/ui/api/chatgpt-plan';
const BUTTON = 'rounded-md border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-100 hover:bg-zinc-800 disabled:opacity-50';
const ACCOUNT_STATUS = new Map([
  ['connected', 'Connected'],
  ['disabled', 'Subscription access not granted'],
  ['expired', 'Sign-in required'],
  ['disconnected', 'Disconnected'],
]);
const AUTHORIZATION_STATUS = new Map([
  ['pending', 'Waiting for ChatGPT sign-in to finish.'],
  ['connected', 'Your last ChatGPT sign-in was confirmed.'],
  ['disabled', 'OpenAI did not grant subscription access at the last sign-in.'],
  ['expired', 'ChatGPT sign-in timed out. Start again.'],
  ['failed', 'Your last ChatGPT sign-in failed. Start again.'],
]);

const ACCOUNT_ERRORS = new Map([
  ['owner_required', 'Sign in as the owner through Cloudflare Access.'],
  ['invalid_origin', 'Confirm this action in the open SlavikAI tab.'],
  ['invalid_request_error', 'The ChatGPT account request was invalid.'],
  ['chatgpt_plan_unavailable', 'ChatGPT subscriptions are unavailable on this installation.'],
  ['chatgpt_plan_storage', 'ChatGPT account storage is unavailable.'],
  ['chatgpt_plan_disconnected', 'The selected ChatGPT account is unavailable or has changed.'],
  ['chatgpt_plan_revoked', 'ChatGPT access has expired or been revoked. Sign in again.'],
  ['chatgpt_plan_registration', 'OpenAI rejected client registration.'],
  ['chatgpt_plan_quota', 'The ChatGPT subscription limit has been reached.'],
  ['chatgpt_plan_rate_limit', 'Too many ChatGPT requests. Try again later.'],
  ['chatgpt_plan_authorization', 'OpenAI rejected authorization.'],
  ['chatgpt_plan_blocked', 'OpenAI restricted subscription access.'],
  ['chatgpt_plan_upstream_unavailable', 'OpenAI is temporarily unavailable.'],
  ['chatgpt_plan_upstream', 'OpenAI rejected the request.'],
  ['chatgpt_plan_transport', 'Could not reach OpenAI in time.'],
  ['chatgpt_plan_response', 'Could not read the OpenAI response.'],
  ['chatgpt_plan_loopback', 'The local ChatGPT sign-in callback is unavailable.'],
]);

async function request(path: string, signal: AbortSignal, body?: object): Promise<unknown> {
  const response = await fetch(`${API_PATH}${path}`, {
    signal,
    cache: 'no-store',
    ...(body && { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  });
  const payload: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const code = (payload as { error?: { code?: unknown } } | null)?.error?.code;
    throw new Error((typeof code === 'string' && ACCOUNT_ERRORS.get(code)) || 'The ChatGPT account request failed.');
  }
  return payload;
}

function isAccount(value: unknown): value is Account {
  if (!value || typeof value !== 'object') return false;
  const account = value as Partial<Account>;
  return typeof account.id === 'string' && typeof account.label === 'string'
    && (account.provider === null || typeof account.provider === 'string')
    && typeof account.status === 'string';
}

function parseSnapshot(payload: unknown): Snapshot {
  if (payload && typeof payload === 'object') {
    const { status, accounts, authorization_status } = payload as Partial<Snapshot>;
    if ((status === 'enabled' || status === 'unavailable') && Array.isArray(accounts) && accounts.every(isAccount)) {
      return { status, accounts, authorization_status: typeof authorization_status === 'string' ? authorization_status : null };
    }
  }
  throw new Error('The server did not confirm the status of your ChatGPT accounts.');
}

function parseAuthorizationUrl(payload: unknown): string {
  const value = payload && typeof payload === 'object'
    ? (payload as { authorization_url?: unknown }).authorization_url
    : null;
  if (typeof value === 'string') {
    try {
      const url = new URL(value);
      if (url.origin === 'https://auth.openai.com' && url.pathname === '/api/accounts/authorize' && !url.username && !url.password) {
        return url.href;
      }
    } catch {
      // Reject malformed URLs with the same message as unexpected destinations.
    }
  }
  throw new Error('The server did not return a valid OpenAI sign-in link.');
}

type Props = {
  available: boolean;
  unavailableReason?: string | null;
  onRefreshModels?: () => Promise<unknown>;
};

export function ChatGptPlanAccounts({ available, unavailableReason, onRefreshModels }: Props) {
  const { t } = useLanguage();
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [authorizationLink, setAuthorizationLink] = useState<string | null>(null);
  const operation = useRef<AbortController | null>(null);

  const loadAccounts = async (signal: AbortSignal) => {
    const next = parseSnapshot(await request('', signal));
    if (!signal.aborted) setSnapshot(next);
  };

  const run = async (action: (signal: AbortSignal) => Promise<void>) => {
    if (operation.current) return;
    const controller = new AbortController();
    operation.current = controller;
    setBusy(true);
    setError(null);
    setNotice(null);
    setAuthorizationLink(null);
    try {
      await action(controller.signal);
    } catch (error) {
      if (!controller.signal.aborted) {
        setError(error instanceof Error && !(error instanceof TypeError) ? error.message : 'The ChatGPT account request failed.');
      }
    } finally {
      if (operation.current === controller) {
        operation.current = null;
        setBusy(false);
      }
    }
  };

  useEffect(() => {
    setSnapshot(null);
    if (available) void run(loadAccounts);
    return () => {
      operation.current?.abort();
      operation.current = null;
    };
  }, [available]);

  const refresh = async (signal: AbortSignal) => {
    const [accounts, models] = await Promise.allSettled([loadAccounts(signal), onRefreshModels?.()]);
    if (accounts.status === 'rejected') throw accounts.reason;
    if (models.status === 'rejected') throw new Error('Could not refresh the model catalog. Try refreshing again.');
  };

  const authorize = (accountId?: string) => {
    void run(async (signal) => {
      const tab = window.open('', '_blank');
      if (tab) tab.opener = null;
      try {
        const body = accountId ? { account_id: accountId, reconsent: true } : {};
        const url = parseAuthorizationUrl(await request('/authorize', signal, body));
        if (signal.aborted) {
          tab?.close();
          return;
        }
        if (tab && !tab.closed) {
          tab.location.replace(url);
        } else {
          setAuthorizationLink(url);
        }
        setSnapshot((current) => current ? { ...current, authorization_status: 'pending' } : current);
        setNotice('Finish signing in on the OpenAI page. When SlavikAI shows the result, return here and select “Refresh accounts and models”.');
      } catch (error) {
        tab?.close();
        throw error;
      }
    });
  };

  const disconnect = (accountId: string) => {
    void run(async (signal) => {
      const payload = await request('/disconnect', signal, { account_id: accountId });
      if (signal.aborted) return;
      const revoked = (payload as { revoked?: unknown } | null)?.revoked;
      setNotice(revoked === true
        ? 'Disconnected in SlavikAI. OpenAI confirmed that access was revoked.'
        : 'Disconnected in SlavikAI. OpenAI did not confirm that access was revoked.');
      await refresh(signal);
    });
  };

  if (!available) {
    return <p className="text-xs text-zinc-400">
      {unavailableReason === 'local_mode'
        ? t('SlavikAI is running without sign-in. On the computer running the server, open the protected SlavikAI address and sign in as the owner through Cloudflare Access. Once the server enables subscriptions, you will see “Sign in with ChatGPT” here.')
        : unavailableReason === 'disabled'
          ? t('ChatGPT subscriptions are disabled on the server. For local installations using Cloudflare Access, set SLAVIK_CHATGPT_PLAN_LOCAL=true and restart SlavikAI.')
          : t('ChatGPT subscriptions are unavailable on this installation.')}
    </p>;
  }

  const enabled = snapshot?.status === 'enabled';
  const authorizationStatus = AUTHORIZATION_STATUS.get(snapshot?.authorization_status ?? '');
  return (
    <div className="space-y-3 text-xs">
      <div className="flex flex-wrap gap-2">
        {enabled ? <button type="button" className={BUTTON} disabled={busy} onClick={() => authorize()}>
          {snapshot.accounts.length ? t('Add ChatGPT account') : t('Sign in with ChatGPT')}
        </button> : null}
        <button type="button" className={BUTTON} disabled={busy} onClick={() => { void run(refresh); }}>
          {t('Refresh accounts and models')}
        </button>
      </div>
      {busy ? <p role="status" className="text-zinc-400">{t('Updating ChatGPT subscription…')}</p> : null}
      {snapshot?.status === 'unavailable' ? <p className="text-zinc-400">{t('ChatGPT subscriptions are unavailable on this installation.')}</p> : null}
      {enabled && authorizationStatus ? <p role="status" className="text-zinc-400">{t(authorizationStatus)}</p> : null}
      {notice ? <p role="status" className="text-zinc-300">{t(notice)}</p> : null}
      {error ? <p role="alert" className="text-amber-200">{t(error)}</p> : null}
      {authorizationLink ? <a href={authorizationLink} target="_blank" rel="noopener noreferrer" className="inline-block text-zinc-100 underline">
        {t('Open the OpenAI sign-in page')}
      </a> : null}
      {enabled ? snapshot.accounts.map((account) => (
        <div key={account.id} role="group" aria-label={account.label} className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 pt-3">
          <div>
            <p className="font-medium text-zinc-100">{account.label}</p>
            <p className="mt-1 text-zinc-400">{t(ACCOUNT_STATUS.get(account.status) ?? 'Unknown status')}</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className={BUTTON} disabled={busy} onClick={() => authorize(account.id)}>{t('Sign in again')}</button>
            {account.provider !== null || account.status === 'disabled' ? <button type="button" className={BUTTON} disabled={busy} onClick={() => disconnect(account.id)}>
              {t('Disconnect')}
            </button> : null}
          </div>
        </div>
      )) : null}
    </div>
  );
}
