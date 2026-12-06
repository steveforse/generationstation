import { useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, Loader2, RotateCw } from 'lucide-react'
import type { HostSession } from '../session'
import type { McpServer } from '../types'

const STATE: Record<McpServer['state'], string> = { off: 'Off', starting: 'Starting…', ready: 'Running', stopping: 'Stopping…', error: 'Not running' }

/** Programs on the host whose tools the chat can use (MCP servers). They are set up in the host's runtimes file; here they are only turned on and off. */
export function ProgramsSetup({ session, connected }: { session: HostSession; connected: boolean }) {
  const [servers, setServers] = useState<McpServer[] | null>(null)
  const [busy, setBusy] = useState('')
  const [problem, setProblem] = useState('')

  useEffect(() => {
    if (!connected) return
    session.mcpServers().then((value) => { setServers(value); setProblem('') })
      .catch((reason) => setProblem(reason instanceof Error ? reason.message : 'The programs could not be loaded.'))
  }, [session, connected])

  const act = async (id: string, action: () => Promise<McpServer[]>) => {
    setBusy(id); setProblem('')
    try { setServers(await action()) } catch (reason) { setProblem(reason instanceof Error ? reason.message : 'That did not work.') } finally { setBusy('') }
  }
  if (servers !== null && servers.length === 0 && !problem) return null
  return <section className="profile-card settings-section" aria-labelledby="programs-title">
    <h2 id="programs-title">Programs</h2>
    <p className="settings-help">Programs on this computer that the chat can work in, through their MCP servers (such as Blender). They are set up in the host's runtimes file. While one is on and running, the chat offers its tools.</p>
    {servers === null && !problem && <p className="settings-help"><Loader2 size={16} className="spin" aria-hidden="true" /> Loading…</p>}
    {(servers ?? []).map((server) => <div key={server.id} className="field program-row">
      <label className="program-switch">
        <input type="checkbox" checked={server.enabled} disabled={!!busy} onChange={(event) => void act(server.id, () => session.setMcpServer(server.id, event.target.checked))} />
        <strong>{server.name}</strong>
        <span className={`program-state ${server.state === 'ready' ? 'settings-ok' : server.state === 'error' ? 'settings-problem' : ''}`}>
          {busy === server.id ? <Loader2 size={14} className="spin" aria-hidden="true" /> : server.state === 'ready' ? <CheckCircle2 size={14} aria-hidden="true" /> : server.state === 'error' ? <AlertCircle size={14} aria-hidden="true" /> : null}
          {STATE[server.state]}{server.state === 'ready' ? ` · ${server.tools.length} tools` : ''}
        </span>
        {server.enabled && <button type="button" className="button button-secondary button-small" disabled={!!busy} onClick={() => void act(server.id, () => session.restartMcpServer(server.id))}><RotateCw size={14} aria-hidden="true" />Restart</button>}
      </label>
      {server.description && <small className="settings-source">{server.description}</small>}
      {server.state === 'error' && server.message && <small className="settings-result settings-problem" role="status">{server.message}</small>}
      {server.state === 'ready' && <small className="settings-source">Tools: {server.tools.join(', ')}</small>}
    </div>)}
    {problem && <p className="settings-result settings-problem" role="alert"><AlertCircle size={16} aria-hidden="true" />{problem}</p>}
  </section>
}
