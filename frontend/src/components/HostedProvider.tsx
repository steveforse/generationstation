import { useState } from 'react'
import { RefreshCw } from 'lucide-react'
import type { HostedProvider } from '../types'

/** What a model gives back, and the page a ticked one is offered on. */
const OUTPUTS = [
  { key: 'text', label: 'Chat', where: 'the Chat' },
  { key: 'transcription', label: 'Transcription', where: 'the Transcription page and the chat’s transcribe tool' },
  { key: 'speech', label: 'Speech', where: 'the Speech page and the chat’s speak tool' },
] as const

/** One hosted provider on the Models page: every model it lists, grouped by what it gives back, with a box for each one to offer where
 * that kind is used. Nothing runs on this computer for these models, so there is no start or stop, only the choice and the state of the
 * connection. */
export function HostedProviderSection({ provider, onChoose, onRefresh }: { provider: HostedProvider; onChoose: (ids: string[]) => Promise<void>; onRefresh: () => Promise<void> }) {
  const [filter, setFilter] = useState('')
  const [freeOnly, setFreeOnly] = useState(false)
  const anyFree = provider.models.some((model) => model.free === true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const on = provider.models.filter((model) => model.enabled)
  const shown = provider.models.filter((model) => (!freeOnly || model.free === true) && `${model.name} ${model.id}`.toLowerCase().includes(filter.trim().toLowerCase()))
  const run = async (work: () => Promise<void>) => {
    setBusy(true); setError('')
    try { await work() } catch (reason) { setError(reason instanceof Error ? reason.message : 'That did not work.') } finally { setBusy(false) }
  }
  const toggle = (id: string, enabled: boolean) => run(() => onChoose(provider.models.filter((model) => (model.id === id ? enabled : model.enabled)).map((model) => model.id)))
  const id = `hosted-${provider.id}`
  return <section className="models-group hosted-group" aria-labelledby={id}>
    <div className="models-group-bar">
      <h2 className="models-group-heading" id={id}><span>{provider.name}</span><span className="models-group-count">{on.length} of {provider.models.length}</span></h2>
      <button type="button" className="button button-small button-secondary" disabled={busy} onClick={() => run(onRefresh)}><RefreshCw size={14} aria-hidden="true" /> Refresh</button>
    </div>
    <div className="hosted-card">
      <p className="hosted-note">Hosted models run on {provider.address ?? 'a gateway'}, not on this computer, so what you send them (messages, recordings, text to speak) goes there. Tick the ones to offer.
        {provider.token_variable && <> The token comes from <code>{provider.token_variable}</code> where the backend starts{provider.token_set ? '.' : ', and it is not set.'}</>}</p>
      {provider.error && <p className="hosted-error" role="alert">{provider.error}</p>}
      {error && <p className="hosted-error" role="alert">{error}</p>}
      {provider.models.length > 8 && <input className="hosted-filter" type="search" placeholder="Filter models" aria-label={`Filter ${provider.name} models`} value={filter} onChange={(event) => setFilter(event.target.value)} />}
      {anyFree && <label className="hosted-free-only"><input type="checkbox" checked={freeOnly} onChange={(event) => setFreeOnly(event.target.checked)} /> Free models only ({provider.models.filter((model) => model.free === true).length})</label>}
      {OUTPUTS.map((output) => {
        const items = shown.filter((model) => (model.output ?? 'text') === output.key)
        const all = provider.models.filter((model) => (model.output ?? 'text') === output.key)
        if (all.length === 0) return null
        const heading = `${id}-${output.key}`
        return <div key={output.key} className="hosted-output" role="group" aria-labelledby={heading}>
          <h3 className="hosted-output-heading" id={heading}>{output.label} <span className="models-group-count">{all.filter((model) => model.enabled).length} of {all.length}</span></h3>
          <p className="hosted-output-note">Offered on {output.where}.</p>
          <ul className="hosted-models">
            {items.map((model) => <li key={model.id}><label><input type="checkbox" checked={model.enabled} disabled={busy} onChange={(event) => toggle(model.id, event.target.checked)} /> <span>{model.name}</span>{model.name !== model.id && <code>{model.id}</code>}{model.free === true && <span className="hosted-free">Free</span>}</label></li>)}
            {items.length === 0 && <li className="hosted-none">No model matches.</li>}
          </ul>
        </div>
      })}
      {provider.models.length === 0 && !provider.error && <p className="hosted-none">The provider lists no models this app can use.</p>}
    </div>
  </section>
}
