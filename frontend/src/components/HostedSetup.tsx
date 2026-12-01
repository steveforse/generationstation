import { useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, Loader2, Play, Square, Trash2 } from 'lucide-react'
import type { HostSession } from '../session'
import type { ProviderLauncher, ProviderSetup, SearchTestResult } from '../types'

type Status = { running: boolean; message: string }
/** Which form is shown: a saved provider (its index), the one new provider being set up, or none. */
type Active = number | 'draft' | null

const gateway = (): ProviderSetup => ({ name: '', base_url: '', api_key_env: '' })
/** Popular OpenAI-compatible services, offered under "Add" with their address and usual token variable filled in. */
const GATEWAYS: { key: string; label: string; setup: ProviderSetup }[] = [
  { key: 'openrouter', label: 'OpenRouter', setup: { name: 'OpenRouter', base_url: 'https://openrouter.ai/api', api_key_env: 'OPENROUTER_API_KEY' } },
  { key: 'openai', label: 'OpenAI', setup: { name: 'OpenAI', base_url: 'https://api.openai.com', api_key_env: 'OPENAI_API_KEY' } },
  { key: 'groq', label: 'Groq', setup: { name: 'Groq', base_url: 'https://api.groq.com/openai', api_key_env: 'GROQ_API_KEY' } },
  { key: 'together', label: 'Together AI', setup: { name: 'Together AI', base_url: 'https://api.together.xyz', api_key_env: 'TOGETHER_API_KEY' } },
  { key: 'litellm', label: 'LiteLLM (your own server)', setup: { name: 'LiteLLM', base_url: '', api_key_env: 'LITELLM_API_KEY' } },
]
const localTool = (): ProviderLauncher => ({ kind: 'opencode-shim', host: '127.0.0.1', port: 18788 })
const openCode = (): ProviderSetup => ({ name: 'OpenCode', launcher: localTool() })
const kindOf = (item: ProviderSetup) => item.launcher ? 'OpenCode' : 'OpenAI-compatible gateway'
const same = (a: ProviderSetup[], b: ProviderSetup[]) => JSON.stringify(a) === JSON.stringify(b)
const reasonOf = (reason: unknown, fallback: string) => reason instanceof Error ? reason.message : fallback

/** Host settings: the hosted chat providers. A provider is either an OpenAI-compatible gateway on the network (OpenRouter, OpenAI, Groq,
 * Together AI, a LiteLLM server and so on), or OpenCode, served by the OpenCode shim on this computer, which the host can start and stop.
 * One provider's form is shown at a time: the picker switches between the saved ones, and choosing a kind under "Add" shows a single
 * new form (choosing again replaces it; nothing is added until Save).
 * The token is never entered here: a gateway names the environment variable (in the host's environment or its .env file) that holds it. */
export function HostedSetup({ session, connected }: { session: HostSession; connected: boolean }) {
  const [saved, setSaved] = useState<ProviderSetup[] | null>(null)
  const [fromFile, setFromFile] = useState<ProviderSetup[]>([])
  const [items, setItems] = useState<ProviderSetup[]>([])
  const [draft, setDraft] = useState<ProviderSetup | null>(null)
  const [draftKind, setDraftKind] = useState('')  // which "Add" entry the draft came from, so the picker shows it
  const [active, setActive] = useState<Active>(null)
  const [result, setResult] = useState<SearchTestResult | null>(null)
  const [status, setStatus] = useState<Status | null>(null)
  const [busy, setBusy] = useState<'' | 'save' | 'test' | 'start' | 'stop'>('')
  const [message, setMessage] = useState<SearchTestResult | null>(null)

  const item = active === 'draft' ? draft : active === null ? null : items[active] ?? null

  /** Ask whether the OpenCode shim is running (a check only: nothing is started). */
  const checkStatus = async (launcher: ProviderLauncher | undefined) => {
    setStatus(null)
    if (!launcher) return
    try { setStatus(await session.launcherStatus(launcher)) }
    catch (reason) { setStatus({ running: false, message: reasonOf(reason, 'Its status could not be checked.') }) }
  }

  /** Show one form, clearing what was shown for the previous one. */
  const show = (next: Active, shown: ProviderSetup | null) => {
    setActive(next); setResult(null)
    void checkStatus(shown?.launcher)
  }

  useEffect(() => {
    if (!connected) return
    session.providerSetups().then((all) => {
      const mine = all.filter((entry) => entry.origin === 'settings')
      setSaved(mine); setItems(mine); setDraft(null); setFromFile(all.filter((entry) => entry.origin === 'file'))
      show(mine.length ? 0 : null, mine[0] ?? null)
    }).catch(() => setSaved(null))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session, connected])

  const change = (patch: Partial<ProviderSetup>) => {
    if (active === 'draft') setDraft((current) => current && { ...current, ...patch })
    else if (active !== null) setItems((list) => list.map((entry, at) => at === active ? { ...entry, ...patch } : entry))
    setResult(null); setMessage(null)
  }
  const changeLocal = (patch: Partial<ProviderLauncher>) => {
    if (!item) return
    setStatus(null)
    change({ launcher: { ...(item.launcher ?? localTool()), ...patch } })
  }
  const changed = draft !== null || (!!saved && !same(items, saved))

  const pick = (value: string) => {
    setMessage(null)
    if (value.startsWith('new-')) {
      const preset = GATEWAYS.find((entry) => `new-${entry.key}` === value)
      const fresh = value === 'new-opencode' ? openCode() : preset ? { ...preset.setup } : gateway()
      setDraft(fresh); setDraftKind(value); show('draft', fresh)
    } else if (value !== '') {
      setDraft(null); show(Number(value), items[Number(value)] ?? null)
    }
  }
  const remove = () => {
    setMessage(null)
    if (active === 'draft') { setDraft(null); show(items.length ? 0 : null, items[0] ?? null); return }
    if (active === null) return
    const next = items.filter((_, at) => at !== active)
    const at = next.length ? Math.min(active, next.length - 1) : null
    setItems(next); show(at, at === null ? null : next[at])
  }
  const test = async () => {
    if (!item) return
    setBusy('test')
    try { setResult(await session.testProvider(item)) }
    catch (reason) { setResult({ ok: false, message: reasonOf(reason, 'The test could not run.') }) }
    finally { setBusy(''); void checkStatus(item.launcher) }
  }
  const act = async (action: 'start' | 'stop') => {
    if (!item?.launcher) return
    setBusy(action)
    try { setResult(await session.launcherAction(item.launcher, action)) }
    catch (reason) { setResult({ ok: false, message: reasonOf(reason, 'It could not be changed.') }) }
    finally { setBusy(''); void checkStatus(item.launcher) }
  }
  const save = async () => {
    setBusy('save'); setMessage(null)
    try {
      const all = await session.saveProviderSetups(draft ? [...items, draft] : items)
      const mine = all.filter((entry) => entry.origin === 'settings')
      // After saving a new provider, keep showing it (it is now the last saved one); otherwise stay where we were.
      const at = !mine.length ? null : active === 'draft' ? mine.length - 1 : Math.min(typeof active === 'number' ? active : 0, mine.length - 1)
      setSaved(mine); setItems(mine); setDraft(null)
      show(at, at === null ? null : mine[at])
      setMessage({ ok: true, message: mine.length ? 'Saved. Tick the models to offer on the Models page, under Hosted.' : 'Saved. No hosted providers are set up here.' })
    } catch (reason) { setMessage({ ok: false, message: reasonOf(reason, 'It could not be saved.') }) }
    finally { setBusy('') }
  }

  const spinner = <Loader2 size={16} className="spin" aria-hidden="true" />
  const note = (entry: SearchTestResult | null) => entry && <p className={`settings-result ${entry.ok ? 'settings-ok' : 'settings-problem'}`} role="status">
    {entry.ok ? <CheckCircle2 size={16} aria-hidden="true" /> : <AlertCircle size={16} aria-hidden="true" />}{entry.message}</p>
  const local = ['127.0.0.1', 'localhost'].includes((item?.launcher?.host ?? '').trim())
  const pickerValue = active === 'draft' ? draftKind : active === null ? '' : String(active)

  return <form className="profile-card settings-section" onSubmit={(event) => { event.preventDefault(); void save() }} aria-labelledby="hosted-title">
    <h2 id="hosted-title">Hosted chat models</h2>
    <p className="settings-help">The chat can also use models from a hosted provider. An <strong>OpenAI-compatible gateway</strong> runs on the network, such as OpenRouter, OpenAI, Groq, Together AI or your own LiteLLM server: what you send in a chat goes to it. Choose one under Add to fill in its address. <strong>OpenCode</strong> runs through the OpenCode shim (<code>tools/opencode-compat-shim/</code>), on this computer or another one; on this computer, Start and Stop run it. The chat offers a provider's models only while it can be reached.</p>
    {fromFile.map((entry) => <p key={entry.id} className="settings-source">{entry.name} is set up in this host's runtimes file.</p>)}

    <div className="field">
      <label htmlFor="hp-pick">Provider</label>
      <select id="hp-pick" className="text-input" value={pickerValue} disabled={!connected || !!busy} onChange={(event) => pick(event.target.value)}>
        {active === null && <option value="" disabled>{items.length ? 'Choose a provider…' : 'None set up here yet: add one'}</option>}
        {items.length > 0 && <optgroup label="Set up">
          {items.map((entry, index) => <option key={index} value={String(index)}>{entry.name || kindOf(entry)} ({kindOf(entry)})</option>)}
        </optgroup>}
        {items.length < 10 && <optgroup label="Add">
          {GATEWAYS.map((entry) => <option key={entry.key} value={`new-${entry.key}`}>{entry.label}</option>)}
          <option value="new-opencode">OpenCode</option>
          <option value="new-gateway">Other OpenAI-compatible gateway</option>
        </optgroup>}
      </select>
    </div>

    {item && <fieldset className="hosted-setup" disabled={!connected || !!busy}>
      <legend>{active === 'draft' ? `New ${kindOf(item)}` : kindOf(item)}</legend>
      <div className="field"><label htmlFor="hp-name">Name</label>
        <input id="hp-name" className="text-input" value={item.name} placeholder={item.launcher ? 'OpenCode' : 'LiteLLM'} onChange={(event) => change({ name: event.target.value })} /></div>
      {!item.launcher && <>
        <div className="field"><label htmlFor="hp-url">Gateway address</label>
          <input id="hp-url" className="text-input" type="url" inputMode="url" value={item.base_url ?? ''} placeholder="https://litellm.example.com" onChange={(event) => change({ base_url: event.target.value })} /></div>
        <div className="field"><label htmlFor="hp-key">Token variable</label>
          <input id="hp-key" className="text-input" value={item.api_key_env ?? ''} placeholder="LITELLM_API_KEY" onChange={(event) => change({ api_key_env: event.target.value })} />
          <small>The name of the environment variable that holds the token (in this host's environment or its .env file), not the token.</small></div>
      </>}
      {item.launcher && <>
        <div className="field"><label htmlFor="hp-host">Shim address</label>
          <input id="hp-host" className="text-input" value={item.launcher.host ?? ''} placeholder="127.0.0.1" onChange={(event) => changeLocal({ host: event.target.value })}
            onBlur={() => void checkStatus(item.launcher)} />
          <small>A host name or IP address. Use 127.0.0.1 for a shim on this computer, which the host can start and stop; a shim elsewhere is started and stopped there.</small></div>
        <div className="field"><label htmlFor="hp-port">Shim port</label>
          <input id="hp-port" className="text-input" type="number" inputMode="numeric" min={1024} max={65535} value={item.launcher.port ?? ''} placeholder="18788"
            onChange={(event) => changeLocal({ port: event.target.value === '' ? undefined : Number(event.target.value) })}
            onBlur={() => void checkStatus(item.launcher)} /></div>
        {status && note({ ok: status.running, message: status.message })}
      </>}
      <div className="field"><label className="hosted-meetings"><input type="checkbox" checked={!!item.meetings} onChange={(event) => change({ meetings: event.target.checked })} /> Allow meeting notes to use this provider</label>
        <small>Meeting notes send a meeting's whole transcript to the model that writes the notes. When no local model fits, an allowed provider's model writes them instead. Off keeps every meeting on this computer.</small></div>
      <div className="settings-actions">
        {item.launcher && local && <>
          <button type="button" className="button button-secondary" disabled={status?.running === true} onClick={() => void act('start')}>{busy === 'start' ? spinner : <Play size={16} aria-hidden="true" />}Start</button>
          <button type="button" className="button button-secondary" disabled={status?.running !== true} onClick={() => void act('stop')}>{busy === 'stop' ? spinner : <Square size={16} aria-hidden="true" />}Stop</button>
        </>}
        <button type="button" className="button button-secondary" onClick={() => void test()}>{busy === 'test' && spinner}Test</button>
        <button type="button" className="button button-secondary" onClick={remove}><Trash2 size={16} aria-hidden="true" />{active === 'draft' ? 'Discard' : 'Remove'}</button>
      </div>
      {note(result)}
    </fieldset>}

    <div className="settings-actions">
      <button type="submit" className="button button-primary" disabled={!connected || !!busy || !changed}>{busy === 'save' && spinner}Save</button>
    </div>
    {note(message)}
  </form>
}
