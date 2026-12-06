export type Evidence = {id: string; title: string; kind: string; excerpt: string; url?: string; review_status: string; publisher: string}
export type Plan = {intent: string; rationale: string; training: null | {type: string; duration_min: number; zone: string; structure?: string}; nutrition: {kcal: number; protein_g: number; carb_g: number; fat_g: number; hydration_l: number}; recovery: {sleep_target_min: number; modalities: string[]}; constraints_applied: string[]; citations: string[]}
export type Revision = {id: string; date: string; version: number; outcome: string; plan: Plan; evidence: Evidence[]; verdicts: {constraint_id: string; severity: string; detail: string}[]}
export type Run = {id: string; conversation_id: string; status: string; request: {message: string; mode: string; date: string}; error?: string; result?: {answer: string; outcome: string; revision?: Revision; evidence: Evidence[]; route?: {mode: string; reason: string}; cost?: {kind: string; usd: number}}}
export type Event = {run_id: string; seq: number; event: string; timestamp: string; stage: string; payload: Record<string, unknown>}
export type Settings = {hosted_consent: boolean; search_consent: boolean; adult_confirmed: boolean; applicability_confirmed: boolean; run_budget_usd: number; daily_budget_usd: number; retention_days: number; timezone: string; appearance: 'light' | 'dark' | 'system'}
export type Caps = {default_date: string; modes: {id: string; name: string; available: boolean; reason: string}[]; providers: {id: string; name: string; available: boolean; reason: string}[]; search: {available: boolean}; limitations: string[]}
export type Context = {date: string; profile: null | Record<string, unknown>; quality: {status: string; simulated: boolean; latest_date?: string; missing: string[]; warnings: string[]; counts: Record<string, number>; sources: string[]}; state: null | {signals: {readiness: number | null; sleep_min_last: number | null; sleep_debt_min: number | null; hrv_ms: number | null; resting_hr: number | null; limiter: string | null}; load: null | {acwr: number; acute_load: number; chronic_load: number}; calendar: {max_session_min: number; meeting_min: number}; nutrition: unknown}; revisions: Revision[]}
export type Trend = {date: string; sleep_min: number | null; workout_min: number; planned_min: number | null; intent: string | null; feedback: null | {adherence: string; note: string; perceived_effort: number | null}}

export async function api<T>(path: string, method = 'GET', body?: unknown, key?: string): Promise<T> {
  const response = await fetch('/api/v1' + path, { method, credentials: 'same-origin', headers: { 'Content-Type': 'application/json', 'X-Coach-Client': 'local-ui', ...(key ? { 'Idempotency-Key': key } : {}) }, body: body === undefined ? undefined : JSON.stringify(body) })
  const data = await response.json()
  if (!response.ok) throw new Error(data.detail || 'The local service could not complete this request.')
  return data
}

export const newKey = () => crypto.randomUUID()
export const terminal = (status: string) => ['completed', 'cancelled', 'failed', 'interrupted'].includes(status)
export const modeName = (mode: string) => mode.split('_').map(x => x[0].toUpperCase() + x.slice(1)).join(' ')
export const shortDate = (date: string) => new Date(date + 'T12:00:00').toLocaleDateString(undefined, {month: 'short', day: 'numeric'})

export async function streamRun(id: string, after: number, signal: AbortSignal, receive: (event: Event) => void) {
  const response = await fetch(`/api/v1/runs/${encodeURIComponent(id)}/events?after=${after}`, {signal})
  if (!response.ok || !response.body) throw new Error('Activity stream is unavailable. Reconnect to recover events.')
  const reader = response.body.getReader(), decoder = new TextDecoder()
  let pending = ''
  try {
    while (true) {
      const {done, value} = await reader.read()
      if (done) break
      pending += decoder.decode(value, {stream: true})
      const frames = pending.split('\n\n'); pending = frames.pop() || ''
      if (pending.length > 256_000) throw new Error('Invalid stream frame')
      for (const frame of frames) {
        const text = frame.split('\n').filter(l => l.startsWith('data: ')).map(l => l.slice(6)).join('\n')
        if (!text) continue
        const event: Event = JSON.parse(text)
        if (!Number.isSafeInteger(event.seq) || event.run_id !== id || typeof event.event !== 'string') throw new Error('Invalid stream event')
        receive(event)
      }
    }
  } finally { reader.releaseLock() }
}
