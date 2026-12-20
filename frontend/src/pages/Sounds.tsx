import { useState } from 'react'
import type { FormHooks } from '../components/Runtime'
import { LICENSE_WORD } from '../components/Runtime'
import type { SavedHost } from '../hosts'
import { dropped } from '../roleDraft'
import { SOUND_EXAMPLES, soundKit } from '../soundDraft'
import type { HostStore } from '../store'
import type { Runtime } from '../types'
import { ServicePage } from './Service'
import { type Member, useConsolidated } from './useConsolidated'

const memberOf = (runtime: Runtime): Member | undefined => {
  const sound = runtime.generation?.sound
  return sound ? { kit: soundKit(sound), modes: (runtime.generation?.modes ?? []).map((item) => item.key).concat(runtime.generation?.modes?.length ? [] : Object.keys(sound.roles)) } : undefined
}

/** One page for every sound model (effects and ambience), like Music for song models: what is typed (the description, the length, a
 * loop) is kept by role, so changing the model carries it over; only what the new model has no place for is left out. */
export function SoundsPage({ store, host, modelId }: { store: HostStore; host?: SavedHost; modelId?: string }) {
  const { start, runtimes, running, chosen, chosenId, member, mode, draft, form, hooks: shared, setPickedId, reuseElsewhere } = useConsolidated(store, host, modelId, memberOf)
  const [command, setCommand] = useState<FormHooks['command']>()
  const sound = chosen?.generation?.sound ?? undefined
  const hooks: FormHooks = { ...shared, command }
  const promptField = sound?.roles[mode]?.prompt
  const left = member ? dropped(draft, member.kit, mode) : ''
  const fill = (text: string) => promptField && setCommand((current) => ({ n: (current?.n ?? 0) + 1, mode, field: promptField, apply: () => text }))
  const picker = <div className="decide-picker-row">
    {running.length > 1 && <label className="decide-picker"><span>Model making sounds</span>
      <select aria-label="Model making sounds" value={chosenId} onChange={(event) => setPickedId(event.target.value)}>
        {running.map((runtime) => <option key={runtime.id} value={runtime.id}>{runtime.name} ({runtime.license ? LICENSE_WORD[runtime.license.use] : 'Licence not reviewed'})</option>)}</select></label>}
  </div>
  const above = sound && chosen ? <div className="speech-guidance" aria-label="Describing a sound">
    <p>{sound.guidance}</p>
    {promptField && <div className="speech-cues"><span>Start from:</span>
      {SOUND_EXAMPLES.map(([label, text]) => <button key={label} type="button" className="chip" title={text} onClick={() => fill(text)}>{label}</button>)}</div>}
    {left && <p className="speech-notice" role="status">{chosen.name} has no place for {left}, so {left.includes(' and ') || left.includes(',') ? 'they are' : 'it is'} left out here and kept for when you switch back.</p>}
  </div> : null
  return <ServicePage store={store} host={host} modelId={chosen?.id ?? ''}
    group={{
      title: 'Sounds', noun: 'sound', description: 'Make sound effects and ambience, such as waves, birdsong or rain, with whichever sound model is running. What you type carries over when you change the model.',
      ids: runtimes.map((runtime) => runtime.id), picker, above, reuseElsewhere, none: runtimes.length > 0 && running.length === 0,
      form: { key: `${chosenId}:${form.n}`, start, hooks },
    }} />
}
