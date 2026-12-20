import { useEffect, useId, useRef, useState } from 'react'
import { AlertCircle, AlertTriangle, ArrowUpRight, Ban, Check, CheckCircle2, ChevronDown, Clock, Copy, Download, FileText, Film, HelpCircle, Hourglass, Image as ImageIcon, Loader2, Lock, MessageCircleMore, Music, Pencil, RotateCcw, Sparkles, Trash2, Unlock, X } from 'lucide-react'
import { formatBytes } from '../api'
import type { Generation, Host, InputField, Job, JobFile, JobOutput, Launch, Model, ModelMemory, Refusal, Runtime, RamRoom, RuntimeEstimate, RuntimeLicense, RuntimeSetting, SettingValue, UploadRecord } from '../types'
import { FilePicker, type FileItem } from './FilePicker'
import { CropEditor, shapeAspect } from './CropEditor'
import { estimateFit, isUnified } from './Resources'
import { WorkloadIcon } from './WorkloadIcon'
import { RefusalDetails } from './Refusal'
import { StatePill } from './StatePill'
import { Markdown } from './Markdown'
import { MakeNotes, MeetingHistory, NotesEditor, type NotesEditRequest } from './MeetingNotes'
import { spokenLine } from '../voiceSample'
import { guessColumn, headerOf } from '../spreadsheet'

/**
 * How a dropdown option reads: the plugin's own name for it, else the value with a capital first letter.
 * Codes such as "q8_0" or "f16" are shown in capitals.
 */
export function optionLabel(value: string, labels?: Record<string, string> | null) {
  if (labels?.[value]) return labels[value]
  if (/^[a-z]+\d/.test(value)) return value.toUpperCase()
  return value.charAt(0).toUpperCase() + value.slice(1)
}

/** A "?" beside a setting's label: its explanation shows on hover or keyboard focus, and toggles on tap. */
export function HelpTip({ label, text }: { label: string; text: string }) {
  const id = useId()
  const [open, setOpen] = useState(false)
  return <span className="help-tip" onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>
    <button type="button" className="help-tip-button" aria-label={`What ${label} does`} aria-describedby={id} aria-expanded={open}
      onClick={() => setOpen((current) => !current)} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)}
      onKeyDown={(event) => { if (event.key === 'Escape') setOpen(false) }}><HelpCircle size={18} /></button>
    <span role="tooltip" id={id} className={`help-tip-text ${open ? 'help-tip-open' : ''}`}>{text}</span>
  </span>
}

/** A setting's label row: the label (tied to its control) and, when there is help, a "?" with the explanation. */
function FieldLabel({ htmlFor, label, suffix = '', help }: { htmlFor: string; label: string; suffix?: string; help?: string }) {
  return <span className="field-label"><label htmlFor={htmlFor}>{label}{suffix && <span className="field-label-suffix">{suffix}</span>}</label>{help && <HelpTip label={label} text={help} />}</span>
}

export function defaultLaunch(runtime: Runtime, presetKey: string): Launch {
  const preset = runtime.presets[presetKey]
  const settings: Record<string, SettingValue> = {}
  for (const setting of preset?.settings ?? []) settings[setting.key] = setting.default
  // Reuse the last start's choices when it used the same preset.
  if (runtime.last_launch?.preset === presetKey) {
    for (const [key, value] of Object.entries(runtime.last_launch.settings)) if (key in settings) settings[key] = value
    return { preset: presetKey, settings, gpus: [...runtime.last_launch.gpus] }
  }
  return { preset: presetKey, settings, gpus: [...(preset?.gpus ?? [])] }
}

export function settingProblem(setting: RuntimeSetting, value: SettingValue) {
  if (setting.kind === 'bool' || setting.kind === 'choice') return ''
  if (value === null) return setting.kind === 'optional_int' ? '' : 'Required.'
  if (typeof value !== 'number' || !Number.isInteger(value)) return 'Enter a whole number.'
  if (setting.minimum !== null && value < setting.minimum) return `At least ${setting.minimum}.`
  if (setting.maximum !== null && value > setting.maximum) return `At most ${setting.maximum}.`
  return ''
}

export type GenerateHandlers = {
  jobs: Job[]; jobErrors: Record<string, string>
  onGenerate: (runtime: Runtime, inputs: Record<string, string | number | string[] | null>) => Promise<boolean>
  fileUrl: (job: Job, output: JobOutput) => Promise<string>
  inputUrl: (job: Job, name: string) => Promise<string>
}

export const makeLabel: Record<string, string> = { audio: 'Make a song', image: 'Make a picture', video: 'Make a video' }
const resultWord: Record<string, string> = { audio: 'song', image: 'picture', video: 'video' }
const runningWord: Record<string, string> = { audio: 'Composing', image: 'Painting', video: 'Rendering' }
/** The button, the word for one result, and the word for making one: the plugin's own, else its output kind's. */
const labelOf = (generation: Generation, kind = generation.output_kind) => generation.make_label ?? makeLabel[kind] ?? 'Make something'
/** Whether the model makes more than one kind of result (H3: videos and pictures). */
const mixed = (generation: Generation) => (generation.modes ?? []).some((mode) => mode.output_kind && mode.output_kind !== generation.output_kind)
const nounOf = (generation: Generation) => generation.result_noun ?? (mixed(generation) ? 'result' : resultWord[generation.output_kind] ?? 'result')
const makingOf = (generation: Generation) => generation.result_noun || mixed(generation) ? 'Working' : runningWord[generation.output_kind] ?? 'Working'
/** What one result is: its mode's kind, else the model's. */
export const jobKind = (job: Job, generation: Generation) =>
  (generation.modes ?? []).find((mode) => mode.key === job.inputs?.mode)?.output_kind ?? generation.output_kind

/** "39 s", "2 min 25 s". */
export function formatSeconds(seconds: number) {
  if (seconds < 90) return `${Math.round(seconds)} s`
  const minutes = Math.floor(seconds / 60)
  const rest = Math.round(seconds - minutes * 60)
  return rest ? `${minutes} min ${rest} s` : `${minutes} min`
}

/** The measured time for these choices on the card the model is running on, from the plugin's timings. */
export function expectedTime(runtime: Runtime, generation: Generation, values: Record<string, string>) {
  const launch = runtime.last_launch
  const gpu = launch?.gpus[0]
  const timing = (generation.timings ?? []).find((item) =>
    (item.preset == null || item.preset === launch?.preset)
    && (item.gpu == null || item.gpu === gpu)
    && Object.entries(item.when).every(([key, value]) => values[key] === value))
  if (!timing) return ''
  const card = gpu == null ? undefined : launch ? runtime.presets[launch.preset]?.allowed_gpus.find((item) => item.index === gpu)?.name : undefined
  let text = `Usually about ${formatSeconds(timing.seconds)}${card ? ` on the ${card}` : ''}${timing.note ? `, ${timing.note}` : ''}.`
  if (timing.first_seconds) text += ` The first one after a start takes about ${formatSeconds(timing.first_seconds)} while it prepares.`
  return text
}

/** The fields of the form a job was made with: its mode's, or the only form's. */
export function fieldsFor(generation: Generation, mode?: unknown) {
  const modes = generation.modes ?? []
  return modes.length ? (modes.find((item) => item.key === mode) ?? modes[0]).inputs : generation.inputs
}

export type Choice = { value: string; label: string }
export type FormStart = { mode?: string; inputs?: Job['inputs']; files?: Record<string, FileItem[]> }
/** A change a page makes to one field of the form: insert at the cursor, or replace the whole value. `n` makes each one new. */
export type FieldCommand = { n: number; mode: string; field: string; apply: (current: string, start: number | null, end: number | null) => string }
/** What a page that hosts the form may want from it: the values as they change, which tab is open, starting values for each tab, and field changes. */
export type FormHooks = {
  starts?: Record<string, FormStart>; onValues?: (mode: string, values: Record<string, string>, files: Record<string, FileItem[]>) => void
  onMode?: (mode: string) => void; command?: FieldCommand
  /** Which tabs the page shows (a model that serves two pages shows each its own). */
  showModes?: (mode: string) => boolean
  /** Write down a voice sample (by its upload ID); the form pre-fills "what the sample says" with it. Speech models only. */
  transcribe?: (uploadId: string) => Promise<string>
}

/** The generation form; with several modes, one tab per mode, each keeping its own entries. */
export function GenerateForm({ runtime, generation, onGenerate, error, initial, ahead = 0, upload, hooks, hostedChoices }: {
  runtime: Runtime; generation: Generation; error?: string; onGenerate: GenerateHandlers['onGenerate']
  initial?: FormStart; ahead?: number; upload: (file: File) => Promise<UploadRecord>; hooks?: FormHooks
  /** Hosted models a choice with `extra_options` adds to its menu (meeting notes' text model). */
  hostedChoices?: Choice[]
}) {
  const modes = (generation.modes ?? []).filter((item) => hooks?.showModes?.(item.key) ?? true)
  const [mode, setMode] = useState(() => modes.find((item) => item.key === initial?.mode)?.key ?? modes[0]?.key ?? '')
  const label = labelOf(generation)
  const current = modes.find((item) => item.key === mode) ?? modes[0]
  const currentKey = current?.key ?? ''
  // The hosting page hears only changes of tab, not the tab the form opened on (and not the effect run twice in development).
  const reported = useRef(currentKey)
  useEffect(() => { if (currentKey !== reported.current) { reported.current = currentKey; hooks?.onMode?.(currentKey) } }, [currentKey]) // eslint-disable-line react-hooks/exhaustive-deps
  if (!modes.length) return <ModeForm hostedChoices={hostedChoices} runtime={runtime} generation={generation} fields={generation.inputs} onGenerate={onGenerate} error={error} initial={initial} ahead={ahead} upload={upload} label={label} hooks={hooks} active />
  return <div className="generate-modes">
    {modes.length > 1 && <div className="mode-tabs" role="tablist" aria-label="How to make it">
      {modes.map((item) => <button key={item.key} type="button" role="tab" id={`${runtime.id}-tab-${item.key}`} aria-selected={item.key === current.key}
        aria-controls={`${runtime.id}-panel-${item.key}`} className={`mode-tab ${item.key === current.key ? 'mode-tab-on' : ''}`} onClick={() => setMode(item.key)}>{item.label}</button>)}
    </div>}
    {modes.map((item) => <div key={item.key} role="tabpanel" id={`${runtime.id}-panel-${item.key}`} aria-labelledby={modes.length > 1 ? `${runtime.id}-tab-${item.key}` : undefined} hidden={item.key !== current.key}>
      <p className="mode-help">{item.help}</p>
      <ModeForm hostedChoices={hostedChoices} runtime={runtime} generation={generation} fields={item.inputs} mode={item.key} onGenerate={onGenerate} error={item.key === current.key ? error : undefined}
        initial={hooks?.starts?.[item.key] ?? (initial?.mode === item.key || (!initial?.mode && item.key === modes[0].key) ? initial : undefined)} ahead={ahead} upload={upload}
        label={labelOf(generation, item.output_kind ?? generation.output_kind)} hooks={hooks} active={item.key === current.key} />
    </div>)}
  </div>
}

function ModeForm({ runtime, generation, fields, mode, onGenerate, error, initial, ahead, upload, label, hooks, active, hostedChoices }: {
  hostedChoices?: Choice[]
  runtime: Runtime; generation: Generation; fields: InputField[]; mode?: string; onGenerate: GenerateHandlers['onGenerate']; error?: string
  initial?: FormStart; ahead: number; upload: (file: File) => Promise<UploadRecord>; label: string; hooks?: FormHooks; active?: boolean
}) {
  const [values, setValues] = useState<Record<string, string>>(() => Object.fromEntries(fields.filter((field) => field.kind !== 'files').map((field) => {
    let start = initial?.inputs?.[field.key] ?? field.default
    if (field.kind === 'choice' && !field.options.includes(String(start)) && !(field.extra_options && String(start).includes(':'))) start = field.default  // an option since renamed
    return [field.key, start == null || Array.isArray(start) ? '' : String(start)]
  })))
  const [files, setFiles] = useState<Record<string, FileItem[]>>(() => initial?.files ?? {})
  // A page hosting the form hears the open tab's values as they change, and may change a field (insert a cue, clear one).
  // A tab that has just become the open one is not heard until its values change, so its blank fields do not overwrite what the page holds.
  const wasActive = useRef(active)
  useEffect(() => { if (active && wasActive.current) hooks?.onValues?.(mode ?? '', values, files); wasActive.current = !!active }, [values, files, active]) // eslint-disable-line react-hooks/exhaustive-deps
  // A voice sample that has just been recorded or chosen is written down, and the words fill "what the sample says" unless the
  // person has typed their own there; a later sample replaces words this wrote, never words the person typed.
  const speechRoles = generation.speech && mode !== generation.speech.scene ? generation.speech.roles[mode ?? ''] : undefined
  const sampleKey = speechRoles?.sample, wordsKey = speechRoles?.sample_text
  const sampleId = sampleKey ? files[sampleKey]?.find((item) => item.status === 'ready')?.id : undefined
  const [listening, setListening] = useState(false)
  const written = useRef('')
  const valuesNow = useRef(values)
  valuesNow.current = values
  const transcribe = hooks?.transcribe
  useEffect(() => {
    if (!sampleId || !wordsKey || !transcribe) return
    const typed = valuesNow.current[wordsKey] ?? ''
    if (typed && typed !== written.current) return  // the person's own words (or a saved voice's): keep them
    let stale = false
    setListening(true)
    transcribe(sampleId).then((text) => {
      if (stale || !text) return
      const before = written.current
      written.current = text
      setValues((current) => { const now = current[wordsKey] ?? ''; return !now || now === before ? { ...current, [wordsKey]: text } : current })
    }, () => undefined).finally(() => { if (!stale) setListening(false) })
    return () => { stale = true; setListening(false) }
  }, [sampleId]) // eslint-disable-line react-hooks/exhaustive-deps
  const lastCommand = useRef(hooks?.command?.n)
  useEffect(() => {
    const command = hooks?.command
    if (!command || command.n === lastCommand.current) return
    lastCommand.current = command.n
    if (command.mode !== (mode ?? '')) return
    const element = document.getElementById(`${runtime.id}-${mode ?? 'input'}-${command.field}`) as HTMLInputElement | HTMLTextAreaElement | null
    setValues((current) => ({ ...current, [command.field]: command.apply(current[command.field] ?? '', element?.selectionStart ?? null, element?.selectionEnd ?? null) }))
  }, [hooks?.command?.n]) // eslint-disable-line react-hooks/exhaustive-deps
  const [advanced, setAdvanced] = useState(() => fields.some((field) => field.advanced && initial?.inputs?.[field.key] != null && initial.inputs[field.key] !== field.default))
  const [sending, setSending] = useState(false)
  // Width and height pairs stay in the clip's proportions unless unlocked.
  const [locked, setLocked] = useState(true)
  const firstPicture = fields.filter((field) => field.kind === 'files').flatMap((field) => files[field.key] ?? []).find((item) => item.kind === 'image' && item.url)
  const [pictureAspect, setPictureAspect] = useState<number | null>(null)
  useEffect(() => {
    if (!firstPicture) { setPictureAspect(null); return }
    const image = new Image()
    image.onload = () => setPictureAspect(image.naturalWidth / image.naturalHeight)
    image.src = firstPicture.url
  }, [firstPicture?.url])
  const pairRatio = (field: InputField) => shapeAspect(values[field.shape_field ?? 'shape'] ?? '') ?? pictureAspect ?? 16 / 9
  const widthField = fields.find((field) => field.ratio_role === 'width' && field.ratio_partner)
  const ratioNow = widthField ? pairRatio(widthField) : null
  useEffect(() => {
    // A new shape (or picture) re-derives the height from the width while locked.
    if (!widthField || !locked || ratioNow === null) return
    const width = Number(values[widthField.key])
    if (width > 0) setValues((current) => ({ ...current, [widthField.ratio_partner!]: String(Math.round(width / ratioNow)) }))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ratioNow, locked])
  // A spreadsheet's column field is a menu of the file's header, read in the browser from the start of the chosen file.
  const columnField = fields.find((field) => field.kind === 'column' && field.source)
  const sheet = columnField ? files[columnField.source ?? '']?.[0] : undefined
  const [headers, setHeaders] = useState<string[]>([])
  useEffect(() => {
    if (!columnField || !sheet?.url) { setHeaders([]); return }
    let stale = false
    fetch(sheet.url).then((response) => response.blob()).then((blob) => blob.slice(0, 65536).text()).then((text) => {
      if (stale) return
      const names = headerOf(text, sheet.name)
      setHeaders(names)
      if (names.length) setValues((current) => names.includes(current[columnField.key] ?? '') ? current : { ...current, [columnField.key]: guessColumn(names) })
    }).catch(() => { if (!stale) setHeaders([]) })
    return () => { stale = true }
  }, [sheet?.key, sheet?.url]) // eslint-disable-line react-hooks/exhaustive-deps
  const problem = (field: InputField) => {
    if (field.kind === 'files') return (files[field.key] ?? []).some((item) => item.status === 'error') ? 'Remove the files that could not be added.' : ''
    const raw = values[field.key] ?? ''
    if (!raw.trim()) return field.required ? 'Required.' : ''
    if ((field.kind === 'text' || field.kind === 'textarea' || field.kind === 'column') && field.max_length && raw.length > field.max_length) return `At most ${field.max_length} characters.`
    if (field.kind === 'int' || field.kind === 'seed') {
      const number = Number(raw)
      if (!Number.isInteger(number)) return 'Enter a whole number.'
      if ((field.minimum !== null && number < field.minimum) || (field.maximum !== null && number > field.maximum)) return `Between ${field.minimum} and ${field.maximum}.`
    }
    return ''
  }
  const uploading = Object.values(files).some((items) => items.some((item) => item.status === 'uploading'))
  const valid = fields.every((field) => !Object.entries(field.show_when ?? {}).every(([key, value]) => values[key] === value) || !problem(field)) && !uploading
  const submit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!valid) return
    const inputs: Record<string, string | number | string[] | null> = mode ? { mode } : {}
    for (const field of fields) {
      if (!Object.entries(field.show_when ?? {}).every(([key, value]) => values[key] === value)) continue  // hidden: not sent
      if (field.kind === 'crop') {
        const raw = values[field.key] ?? ''
        if (raw && cropAspect(field) !== null && (files[field.target ?? ''] ?? []).length) inputs[field.key] = raw
        continue
      }
      if (field.kind === 'files') {
        const ids = (files[field.key] ?? []).map((item) => item.id).filter((id): id is string => !!id)
        if (ids.length) inputs[field.key] = ids
        continue
      }
      const raw = (values[field.key] ?? '').trim()
      if (!raw) continue
      inputs[field.key] = field.kind === 'int' || field.kind === 'seed' ? Number(raw) : raw
    }
    setSending(true)
    await onGenerate(runtime, inputs)
    setSending(false)
  }
  // The clip's proportions when a framing box applies: a shape other than "match picture", or a custom size.
  const cropAspect = (crop: InputField) => {
    const shape = values[crop.shape_field ?? 'shape'] ?? ''
    const custom = values.resolution === 'custom'
    return shapeAspect(shape, custom ? values.width : undefined, custom ? values.height : undefined)
  }
  const framing = (field: InputField) => fields.filter((crop) => crop.kind === 'crop' && crop.target === field.key).map((crop) => {
    const aspect = cropAspect(crop)
    const picture = (files[field.key] ?? []).find((item) => item.kind === 'image' && item.url)
    if (aspect === null || !picture) return null
    return <div className="framing" key={crop.key}><small>Framing: the box is what the clip shows.</small>
      <CropEditor src={picture.url} label={field.label} aspect={aspect} value={values[crop.key] ?? ''}
        onChange={(next) => setValues((current) => ({ ...current, [crop.key]: next }))} /></div>
  })
  const renderField = (field: InputField) => {
    const id = `${runtime.id}-${mode ?? 'input'}-${field.key}`
    const value = values[field.key] ?? ''
    const set = (next: string) => setValues((current) => {
      const updated = { ...current, [field.key]: next }
      const number = Number(next)
      if (locked && field.ratio_partner && next.trim() && number > 0) {
        const ratio = pairRatio(field)
        updated[field.ratio_partner] = String(Math.round(field.ratio_role === 'width' ? number / ratio : number * ratio))
      }
      return updated
    })
    const shown = field.kind === 'files' ? problem(field) : value && problem(field)
    return <div className={`field ${field.kind === 'textarea' ? 'field-wide' : ''} ${field.kind === 'files' ? 'field-files' : ''}`} key={field.key}>
      <FieldLabel htmlFor={id} label={field.label} suffix={field.required || field.kind === 'files' ? '' : ' (optional)'} help={field.help} />
      {field.kind === 'files' ? <><FilePicker id={id} field={field} record={runtime.workload === 'speech' && (field.accept ?? []).join() === 'audio'} items={files[field.key] ?? []} upload={upload}
          onChange={(update) => setFiles((current) => ({ ...current, [field.key]: update(current[field.key] ?? []) }))} />{framing(field)}</>
        : field.kind === 'textarea' ? <textarea id={id} className="text-input generate-textarea" rows={10} maxLength={field.max_length ?? undefined} placeholder={field.placeholder ?? undefined} value={value} onChange={(event) => set(event.target.value)} />
        : field.kind === 'column' && headers.length ? <select id={id} className="text-input" value={value} onChange={(event) => set(event.target.value)}>{headers.map((name) => <option key={name} value={name}>{name}</option>)}</select>
        : field.kind === 'int' && field.slider && field.minimum !== null && field.maximum !== null ? <div className="slider-field">
          <input id={id} type="range" min={field.minimum} max={field.maximum} step={field.step ?? 1} value={value || String(field.default ?? field.minimum)}
            onChange={(event) => set(event.target.value)} />
          <output htmlFor={id}>{field.scale ? (Number(value || field.default || 0) / field.scale).toFixed(2) : Number(value || field.default || 0).toLocaleString()}</output>
        </div>
        : field.kind === 'choice' ? <select id={id} className="text-input" value={value} onChange={(event) => set(event.target.value)}>{field.options.map((option) => <option key={option} value={option}>{optionLabel(option, field.option_labels)}</option>)}
          {field.extra_options && (hostedChoices ?? []).map((choice) => <option key={choice.value} value={choice.value}>{choice.label}</option>)}</select>
          : <input id={id} className="text-input" type={field.kind === 'text' || field.kind === 'column' ? 'text' : 'number'} step={field.kind === 'text' || field.kind === 'column' ? undefined : 1} min={field.kind === 'int' ? field.minimum ?? undefined : undefined} max={field.kind === 'int' ? field.maximum ?? undefined : undefined} maxLength={field.max_length ?? undefined} placeholder={field.placeholder ?? (field.kind === 'seed' ? 'Random' : undefined)} value={value} onChange={(event) => set(event.target.value)} />}
      {listening && field.key === wordsKey && <p className="field-help" role="status"><Loader2 size={14} className="spin" aria-hidden="true" /> Writing down what the sample says…</p>}
      {field.guide && field.guide.length > 0 && <details className="field-guide disclosure"><summary><ChevronDown size={16} aria-hidden="true" className="disclosure-chevron" />Writing guide</summary><ul>
        {field.guide.map((tip) => { const [head, ...rest] = tip.split(': '); return <li key={tip}>{rest.length ? <><strong>{head}:</strong> {rest.join(': ')}</> : tip}</li> })}
      </ul></details>}
      {field.ratio_role === 'width' && field.ratio_partner && <button type="button" className="text-button ratio-lock" aria-pressed={locked}
        onClick={() => setLocked(!locked)}>{locked ? <Lock size={16} /> : <Unlock size={16} />}{locked ? 'Locked to the shape’s proportions' : 'Proportions unlocked'}</button>}
      {shown && <small className="field-problem"><AlertCircle size={16} aria-hidden="true" />{shown}</small>}
    </div>
  }
  // Fields such as the custom size appear only while they apply (resolution "custom").
  const shown = (field: InputField) => Object.entries(field.show_when ?? {}).every(([key, value]) => values[key] === value)
  const basic = fields.filter((field) => !field.advanced && field.kind !== 'crop' && shown(field))
  const extra = fields.filter((field) => field.advanced && field.kind !== 'crop' && shown(field))
  // Files lead the form (a picture to start from), except a files field that a choice brings up (a palette file): it stays by that choice.
  const leading = (field: InputField) => field.kind === 'files' && !field.show_when
  const fileFields = basic.filter(leading)
  const otherFields = basic.filter((field) => !leading(field))
  const expected = expectedTime(runtime, generation, mode ? { ...values, mode } : values)
  // Why the Make button is off, from the same checks that switch it off.
  const lower = (text: string) => text.charAt(0).toLowerCase() + text.slice(1)
  const blocking = fields.find((field) => shown(field) && problem(field))
  const missing = sending ? '' : uploading ? 'Wait for the upload to finish.'
    : blocking ? (problem(blocking) === 'Required.' ? `Add ${lower(blocking.label)} first.` : `${blocking.label}: ${lower(problem(blocking))}`) : ''
  const missingId = `${runtime.id}-${mode ?? 'input'}-missing`
  return <form className="generate-form" onSubmit={submit} aria-label={label}>
    {fileFields.length > 0 && <div className="generate-files">{fileFields.map(renderField)}</div>}
    <div className="generate-fields">{otherFields.map(renderField)}</div>
    {extra.length > 0 && <><button type="button" className="text-button" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}><ChevronDown size={16} className={advanced ? 'chevron-open' : ''} /> More options</button>
      {advanced && <div className="generate-fields">{extra.map(renderField)}</div>}</>}
    {error && <div className="form-error" role="alert"><AlertCircle size={16} />{error}</div>}
    <div className="generate-actions">{(expected || ahead > 0) && <span className="generate-expected"><Clock size={16} /><span>{expected}{ahead > 0 && <> {ahead === 1 ? 'One is' : `${ahead} are`} ahead in the queue; this one starts after {ahead === 1 ? 'it' : 'them'}.</>}</span></span>}<span className="generate-submit">{!valid && missing && <span className="generate-missing" id={missingId}>{missing}</span>}<button className="button button-primary button-lg" type="submit" disabled={!valid || sending} aria-describedby={!valid && missing ? missingId : undefined}><Sparkles size={16} />{sending ? 'Sending…' : uploading ? 'Uploading…' : ahead > 0 ? 'Add to queue' : label}</button></span></div>
  </form>
}

export function jobTitle(job: Job) {
  const text = typeof job.inputs.prompt === 'string' ? job.inputs.prompt : typeof job.inputs.style === 'string' ? job.inputs.style : typeof job.inputs.instructions === 'string' ? job.inputs.instructions : ''
  // A meeting has no prompt: it is named after the recording it was made from.
  const recording = Array.isArray(job.inputs.recording) ? job.inputs.recording[0]?.original : undefined
  // A decision over a spreadsheet says which file it read.
  const sheet = Array.isArray(job.inputs.table) ? job.inputs.table[0]?.original : undefined
  // A sprite sheet redone or recoloured, or made from someone's sprite, without a description: named after that file.
  const source = ['sheet', 'sprite'].map((key) => job.inputs[key]).find(Array.isArray)?.[0]?.original
  return (text.trim() && sheet ? `${text.trim()} (${sheet})` : text.trim()) || recording?.trim() || source?.trim() || 'Untitled'
}

/** Seconds the worker took, or the wall-clock time from request to finish for results made before it reported that. */
export function jobSeconds(job: Job) {
  const reported = job.details?.seconds
  if (typeof reported === 'number') return reported
  if (!job.finished_at) return null
  const seconds = (Date.parse(job.finished_at) - Date.parse(job.created_at)) / 1000
  return Number.isFinite(seconds) && seconds >= 0 ? seconds : null
}

const statusLabel = (job: Job) => ({ queued: 'Queued', running: job.progress ?? 'Working', done: 'Done', failed: 'Did not work', cancelled: 'Cancelled' }[job.status] ?? job.status)
const active = (job: Job) => job.status === 'queued' || job.status === 'running'
const ordinal = (n: number) => n === 1 ? 'next' : `${n}${n === 2 ? 'nd' : n === 3 ? 'rd' : 'th'} in line`

/** Each queued job's place in line (1 = starts next), from oldest to newest. */
export function queuePositions(jobs: Job[]) {
  const queued = jobs.filter((job) => job.status === 'queued').sort((a, b) => a.created_at.localeCompare(b.created_at))
  return Object.fromEntries(queued.map((job, index) => [job.id, index + 1]))
}
export const when = (iso: string) => new Date(iso).toLocaleString(undefined, { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })

const THUMBNAIL = 'thumbnail.jpg'
const isThumbnail = (job: Job, output: JobOutput) => output.name === (typeof job.details?.thumbnail === 'string' ? job.details.thumbnail : THUMBNAIL)

/** A result's preview: the worker's thumbnail, else a picture itself, else an icon for its kind. */
export function ResultThumb({ job, kind, fileUrl }: { job: Job; kind: string; fileUrl: GenerateHandlers['fileUrl'] }) {
  const [url, setUrl] = useState('')
  const source = job.status === 'done' ? job.outputs.find((output) => isThumbnail(job, output)) ?? job.outputs.find((output) => output.mime.startsWith('image/')) : undefined
  useEffect(() => {
    if (!source) return
    let cancelled = false
    let made = ''
    fileUrl(job, source).then((next) => { made = next; if (!cancelled) setUrl(next) }).catch(() => undefined)
    return () => { cancelled = true; if (made) URL.revokeObjectURL(made); setUrl('') }
    // Fetch each result's preview once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id, source?.name])
  const Icon = job.status === 'cancelled' ? Ban : kind === 'audio' ? Music : kind === 'image' ? ImageIcon : kind === 'document' ? FileText : Film
  return <span className={`result-thumb ${url ? '' : 'result-thumb-empty'} thumb-${job.status}`} aria-hidden="true">
    {url ? <img src={url} alt="" /> : job.status === 'running' ? <Loader2 size={24} className="spin" /> : job.status === 'queued' ? <Hourglass size={22} /> : <Icon size={22} />}
    {job.status === 'done' && kind === 'video' && url && <span className="result-thumb-play" />}
  </span>
}

/** The results sidebar: every result of this model, newest first, with a preview. */
export function ResultsRail({ jobs, generation, selectedId, onSelect, fileUrl, onCancel }: {
  jobs: Job[]; generation: Generation; selectedId?: string; onSelect: (job: Job) => void; fileUrl: GenerateHandlers['fileUrl']
  onCancel: (job: Job) => Promise<string>
}) {
  const word = nounOf(generation)
  const modeLabel = (job: Job) => (generation.modes ?? []).length > 1 ? generation.modes?.find((item) => item.key === job.inputs.mode)?.label : undefined
  const choices = (job: Job) => fieldsFor(generation, job.inputs.mode).filter((field) => field.kind === 'choice' && !field.advanced)
  const places = queuePositions(jobs)
  const working = jobs.filter((job) => job.status === 'running').length
  const waiting = Object.keys(places).length
  const [problems, setProblems] = useState<Record<string, string>>({})
  const [cancelling, setCancelling] = useState<Record<string, boolean>>({})
  const cancel = async (job: Job) => {
    setCancelling((current) => ({ ...current, [job.id]: true }))
    const problem = await onCancel(job)
    setCancelling((current) => ({ ...current, [job.id]: false }))
    setProblems((current) => ({ ...current, [job.id]: problem }))
  }
  return <aside className="results-rail" aria-label={`Your ${word}s`}>
    <div className="results-rail-head"><h2>Your {word}s</h2><span>{[working ? `${working} ${makingOf(generation).toLowerCase()}` : '', waiting ? `${waiting} queued` : ''].filter(Boolean).join(' · ') || jobs.length}</span></div>
    {jobs.length === 0 ? <p className="results-empty">Nothing yet. What you make appears here.</p>
      : <ul className="results-list">{jobs.map((job) => {
        const seconds = jobSeconds(job)
        const settings = [modeLabel(job) ?? '', ...choices(job).filter((field) => job.inputs[field.key] != null).map((field) => optionLabel(String(job.inputs[field.key]), field.option_labels))].filter(Boolean).join(' · ')
        const time = [when(job.created_at), job.status === 'done' && seconds != null ? formatSeconds(seconds) : ''].filter(Boolean).join(' · ')
        const status = job.status === 'queued' ? `Queued · ${ordinal(places[job.id] ?? 1)}`
          : job.status === 'running' ? `${makingOf(generation)} · ${job.progress ?? 'starting'}`
            : job.status === 'done' ? '' : statusLabel(job)
        const StatusIcon = job.status === 'running' ? Loader2 : job.status === 'queued' ? Hourglass : job.status === 'failed' ? AlertCircle : job.status === 'cancelled' ? Ban : CheckCircle2
        return <li key={job.id} className={`result-row ${job.id === selectedId ? 'result-item-on' : ''} row-${job.status}`}>
          <button type="button" className="result-item" aria-current={job.id === selectedId} onClick={() => onSelect(job)}>
            <ResultThumb job={job} kind={jobKind(job, generation)} fileUrl={fileUrl} />
            <span className="result-text"><strong>{jobTitle(job)}</strong>
              {status && <small className={`result-status status-${job.status}`}><StatusIcon size={14} aria-hidden="true" className={job.status === 'running' ? 'spin' : undefined} />{status}</small>}
              {job.status === 'done' && settings && <small className="result-meta" title={settings}>{settings}</small>}
              <small className="result-time">{time}</small>
              {problems[job.id] && <small className="operation-error">{problems[job.id]}</small>}</span>
          </button>
          {active(job) && <button type="button" className="icon-button result-cancel" aria-label={`Cancel ${jobTitle(job)}`} title="Cancel"
            disabled={cancelling[job.id] || job.progress === 'Cancelling'} onClick={() => void cancel(job)}><X size={16} /></button>}
        </li>
      })}</ul>}
  </aside>
}

function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return <><dt>{label}</dt><dd>{children}</dd></>
}

/** One result: the file, how it was made (everything typed, what the model actually used, the model settings), and its actions. */
/** A frame of the video worth showing: the first of several samples (a tenth of the way in, then onward) that is not
 * nearly black or flat. Recordings often open on black, and a first-frame thumbnail then says nothing. */
function VideoThumb({ src, label }: { src: string; label: string }) {
  const [frame, setFrame] = useState('')
  useEffect(() => {
    let cancelled = false
    const video = document.createElement('video')
    video.muted = true; video.preload = 'auto'; video.src = src
    const canvas = document.createElement('canvas')
    const seek = (at: number) => new Promise<void>((resolve) => {
      const done = () => { video.removeEventListener('seeked', done); video.removeEventListener('error', done); resolve() }
      video.addEventListener('seeked', done); video.addEventListener('error', done)
      video.currentTime = at
    })
    const run = async () => {
      await new Promise<void>((resolve) => { video.addEventListener('loadeddata', () => resolve(), { once: true }); video.addEventListener('error', () => resolve(), { once: true }) })
      const length = Number.isFinite(video.duration) ? video.duration : 0
      if (!length || !video.videoWidth) return
      canvas.width = 320; canvas.height = Math.max(1, Math.round(320 * video.videoHeight / video.videoWidth))
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) return
      let best = { score: -1, url: '' }
      for (const share of [0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.02]) {
        if (cancelled) return
        await seek(length * share)
        context.drawImage(video, 0, 0, canvas.width, canvas.height)
        const { data } = context.getImageData(0, 0, canvas.width, canvas.height)
        let sum = 0, square = 0
        const pixels = data.length / 4
        for (let i = 0; i < data.length; i += 4) { const y = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]; sum += y; square += y * y }
        const mean = sum / pixels
        const spread = Math.sqrt(Math.max(0, square / pixels - mean * mean))
        const score = Math.min(mean, 80) + Math.min(spread, 40) // bright enough and with something in it
        if (score > best.score) best = { score, url: canvas.toDataURL('image/jpeg', 0.8) }
        if (mean > 25 && spread > 12) { best = { score, url: canvas.toDataURL('image/jpeg', 0.8) }; break }
      }
      if (!cancelled && best.url) setFrame(best.url)
    }
    void run().catch(() => undefined)
    return () => { cancelled = true; video.removeAttribute('src'); video.load() }
  }, [src])
  return frame ? <img src={frame} alt={label} /> : <span className="file-icon"><Film size={22} /></span>
}

/** A job's reference file, fetched with the access token. */
function InputThumb({ job, file, inputUrl }: { job: Job; file: JobFile; inputUrl: GenerateHandlers['inputUrl'] }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    let cancelled = false
    let made = ''
    inputUrl(job, file.name).then((next) => { made = next; if (!cancelled) setUrl(next) }).catch(() => undefined)
    return () => { cancelled = true; if (made) URL.revokeObjectURL(made) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id, file.name])
  return <a className="input-thumb" href={url || undefined} download={file.original} title={file.original}>
    {file.kind === 'image' && url ? <img src={url} alt={file.original} /> : file.kind === 'video' && url ? <VideoThumb src={url} label={file.original} />
      : <span className="file-icon">{file.kind === 'audio' ? <Music size={22} /> : ['transcript', 'document', 'palette'].includes(file.kind) ? <FileText size={22} /> : <Film size={22} />}</span>}
    <small>{file.original}</small>
  </a>
}

/** Files a result offers as one menu per kind, so six or eight downloads are two buttons. Others keep their own button. */
const DOWNLOAD_GROUPS: { label: string; files: Record<string, string> }[] = [
  { label: 'Download transcript', files: { 'transcript.md': 'Readable text (.md)', 'transcript.srt': 'Captions (.srt)', 'transcript.vtt': 'Captions for the web (.vtt)', 'transcript.txt': 'Plain text (.txt)', 'transcript.json': 'With times and speakers, for programs (.json)', 'transcript-raw.json': 'Before correction (.json)' } },
  { label: 'Download notes', files: { 'notes.md': 'Notes (.md)', 'actions.csv': 'Action items, for a spreadsheet (.csv)', 'decisions.csv': 'Decisions, for a spreadsheet (.csv)', 'meeting.json': 'Everything, for programs (.json)' } },
]

function DownloadMenu({ label, items }: { label: string; items: { name: string; label: string; url: string }[] }) {
  const [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const away = (event: MouseEvent) => { if (!box.current?.contains(event.target as Node)) setOpen(false) }
    // Escape closes the menu first, not the dialog around it.
    const escape = (event: KeyboardEvent) => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); setOpen(false) } }
    document.addEventListener('mousedown', away)
    window.addEventListener('keydown', escape, true)
    return () => { document.removeEventListener('mousedown', away); window.removeEventListener('keydown', escape, true) }
  }, [open])
  return <div className="download-menu" ref={box}>
    <button type="button" className="button button-secondary" aria-expanded={open} disabled={!items.length} onClick={() => setOpen(!open)}>
      <Download size={16} />{label}<ChevronDown size={16} aria-hidden="true" /></button>
    {open && <ul className="download-list" aria-label={label}>{items.map((item) => <li key={item.name}>
      <a href={item.url} download={item.name} onClick={() => setOpen(false)}>{item.label}</a></li>)}</ul>}
  </div>
}

type TranscriptSegment = { speaker: string; start: number | null; end: number | null; text: string }
type TranscriptEditRequest = { revision: number; segments: { index: number; speaker?: string; text?: string }[]; rename: Record<string, string> }

/** Fix a finished meeting's transcript: rename a speaker everywhere, or change one segment's speaker and words. */
function TranscriptEditor({ url, onSave, onClose }: { url: string; onSave: (edit: TranscriptEditRequest) => Promise<string>; onClose: (saved: boolean) => void }) {
  const [loaded, setLoaded] = useState<{ segments: TranscriptSegment[]; revision: number; guesses: Record<string, string> } | null>(null)
  const [loadError, setLoadError] = useState('')
  const [rename, setRename] = useState<Record<string, string>>({})
  const [speaker, setSpeaker] = useState<Record<number, string>>({})
  const [text, setText] = useState<Record<number, string>>({})
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const listId = useId()
  useEffect(() => {
    let cancelled = false
    fetch(url).then((response) => response.json()).then((record) => {
      if (!cancelled) setLoaded({ segments: record.segments ?? [], revision: record.revision ?? 1, guesses: record.speakers ?? {} })
    }).catch(() => { if (!cancelled) setLoadError('The transcript could not be loaded.') })
    return () => { cancelled = true }
  }, [url])
  if (loadError) return <small className="operation-error" role="alert">{loadError}</small>
  if (!loaded) return <small>Loading the transcript…</small>
  const { segments, revision, guesses } = loaded
  const original = segments.map((segment) => segment.speaker)
  const labels = [...new Set(original)]
  const effective = (index: number) => speaker[index] ?? ((rename[original[index]] ?? '').trim() || original[index])
  const words = (index: number) => text[index] ?? segments[index].text
  const changed = segments.map((_, index) => effective(index) !== original[index] || words(index).trim() !== segments[index].text)
  const count = changed.filter(Boolean).length
  const current = [...new Set(segments.map((_, index) => effective(index)))]
  const save = async () => {
    // A speaker renamed to a name nobody has yet, on all of their segments, is one rename; anything else is per segment.
    const whole: Record<string, string> = {}
    for (const label of labels) {
      const target = (rename[label] ?? '').trim()
      const mine = segments.map((_, index) => index).filter((index) => original[index] === label)
      if (target && target !== label && !labels.includes(target) && mine.every((index) => speaker[index] === undefined)) whole[label] = target
    }
    const edits = segments.flatMap((_, index) => {
      if (!changed[index]) return []
      const edit: { index: number; speaker?: string; text?: string } = { index }
      if (effective(index) !== original[index] && whole[original[index]] !== effective(index)) edit.speaker = effective(index)
      if (words(index).trim() !== segments[index].text) edit.text = words(index).trim()
      return edit.speaker === undefined && edit.text === undefined ? [] : [edit]
    })
    setSaving(true); setError('')
    const problem = await onSave({ revision, segments: edits, rename: whole })
    setSaving(false)
    if (problem) setError(problem); else onClose(true)
  }
  return <section className="job-section transcript-editor" aria-label="Edit transcript">
    <div className="transcript-editor-bar">
      <strong>Edit transcript</strong>
      <span className="transcript-editor-actions">
        {count > 0 && <small>{count} {count === 1 ? 'segment' : 'segments'} changed</small>}
        <button type="button" className="button button-primary" disabled={!count || saving} onClick={() => void save()}>{saving ? 'Saving…' : 'Save changes'}</button>
        <button type="button" className="button button-secondary" disabled={saving} onClick={() => onClose(false)}>Cancel</button>
      </span>
    </div>
    {error && <small className="operation-error" role="alert">{error}</small>}
    <fieldset className="transcript-speakers"><legend>Speakers: renaming one changes all of their segments</legend>
      {labels.map((label) => <label key={label} className="transcript-speaker">
        <span>{label}{guesses[label] ? ` (the notes guessed ${guesses[label]})` : ''} · {original.filter((other) => other === label).length}</span>
        <input type="text" maxLength={80} value={rename[label] ?? label} aria-label={`Name for ${label}`}
          onChange={(event) => setRename((previous) => ({ ...previous, [label]: event.target.value }))} /></label>)}
    </fieldset>
    <datalist id={listId}>{current.map((label) => <option key={label} value={label} />)}</datalist>
    <ol className="transcript-segments">{segments.map((segment, index) => <li key={index} className={changed[index] ? 'transcript-segment transcript-segment-changed' : 'transcript-segment'}>
      <span className="transcript-time">{segment.start == null ? index + 1 : formatClock(segment.start)}</span>
      <input type="text" list={listId} maxLength={80} className="transcript-speaker-input" value={effective(index)} aria-label={`Speaker of segment ${index + 1}`}
        onChange={(event) => setSpeaker((previous) => ({ ...previous, [index]: event.target.value }))} />
      <textarea rows={Math.max(2, Math.ceil(words(index).length / 90))} value={words(index)} aria-label={`Words of segment ${index + 1}`}
        onChange={(event) => setText((previous) => ({ ...previous, [index]: event.target.value }))} />
    </li>)}</ol>
  </section>
}

const formatClock = (seconds: number) => {
  const whole = Math.floor(seconds)
  return whole >= 3600 ? `${Math.floor(whole / 3600)}:${String(Math.floor(whole / 60) % 60).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`
    : `${String(Math.floor(whole / 60)).padStart(2, '0')}:${String(whole % 60).padStart(2, '0')}`
}

/** Name a voice and say what its sample says (the model needs the words to clone well). */
function SaveVoiceForm({ initialText, onSave, onCancel }: { initialText: string; onSave: (name: string, text: string) => Promise<string>; onCancel: () => void }) {
  const [name, setName] = useState('')
  const [text, setText] = useState(initialText)
  const [busy, setBusy] = useState(false)
  const [problem, setProblem] = useState('')
  const id = useId()
  return <form className="job-section save-voice" aria-label="Save as voice" onSubmit={async (event) => { event.preventDefault(); setBusy(true); setProblem(await onSave(name, text)); setBusy(false) }}>
    <h4>Save as voice</h4>
    <label htmlFor={`${id}-name`}>Name</label>
    <input id={`${id}-name`} className="text-input" value={name} maxLength={80} required onChange={(event) => setName(event.target.value)} />
    <label htmlFor={`${id}-text`}>What the sample says</label>
    <textarea id={`${id}-text`} className="text-input" rows={3} maxLength={1000} value={text} onChange={(event) => setText(event.target.value)} />
    <p className="field-help">Only keep voices you have permission to use.</p>
    {problem && <p className="form-error" role="alert">{problem}</p>}
    <div className="button-row"><button type="submit" className="button button-primary" disabled={busy || !name.trim()}>{busy ? <Loader2 size={16} className="spin" /> : null}Save voice</button>
      <button type="button" className="button button-secondary" onClick={onCancel}>Cancel</button></div>
  </form>
}

export function JobDetail({ job, runtime, generation, fileUrl, inputUrl, onReuse, onDelete, onCancel, onEditTranscript, onEditNotes, onMakeNotes, onSaveVoice, onUseSong, onUseFrame, onUseClip }: {
  job: Job; runtime: Runtime; generation: Generation; fileUrl: GenerateHandlers['fileUrl']; inputUrl: GenerateHandlers['inputUrl']
  onReuse: (job: Job) => void | Promise<void>; onDelete: (job: Job) => Promise<string>; onCancel: (job: Job) => Promise<string>
  /** Save corrections to a transcript; returns an error message or ''. Only meeting results offer it. */
  onEditTranscript?: (job: Job, edit: TranscriptEditRequest) => Promise<string>
  /** Save a person's version of the notes (summary, action items, decisions); returns an error message or ''. */
  onEditNotes?: (job: Job, edit: NotesEditRequest) => Promise<string>
  /** Write the notes of a finished meeting that has a transcript and no notes, with the text model chosen; returns an error message or ''. Only the Meeting notes page offers it. */
  onMakeNotes?: { models: Choice[]; make: (job: Job, textModel: string) => Promise<string> }
  /** Keep a finished clip's or recording's sound in the voice library under a name, with the words it says; returns an error message or ''. */
  onSaveVoice?: (job: Job, url: string, name: string, text: string) => Promise<string>
  /** Put a finished song on the form as the song to start from; returns an error message or ''. Only the Music page offers it. */
  onUseSong?: (job: Job, url: string) => Promise<string>
  /** Put a finished clip's last frame on the form as the first picture of the next clip, or the clip itself as the clip to continue; return an error message or ''. Only the Video page offers them. */
  onUseFrame?: (job: Job, url: string) => Promise<string>
  onUseClip?: (job: Job, url: string) => Promise<string>
}) {
  const [savingVoice, setSavingVoice] = useState(false)
  const [urls, setUrls] = useState<Record<string, string>>({})
  const [error, setError] = useState('')
  const [confirming, setConfirming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [editing, setEditing] = useState(false)
  const [editingNotes, setEditingNotes] = useState(false)
  const [revision, setRevision] = useState(0) // bumped after an edit is saved, so the files are read again
  const files = job.outputs.filter((output) => !isThumbnail(job, output))
  const media = files.filter((output) => /^(audio|image|video)\//.test(output.mime))
  // Past two pictures (a sprite sheet's frames), the first stays large and the rest are small tiles with their names.
  const pictures = media.filter((output) => output.mime.startsWith('image/'))
  const tiles = pictures.length > 2 ? pictures.slice(1) : []
  const others = files.filter((output) => !media.includes(output))
  // Documents shown on the page as well as offered for download: the notes open, the transcript folded away.
  const shown = ['notes.md', 'transcript.md', 'transcript.txt', 'result.md'].filter((name) => others.some((output) => output.name === name))
  const [docs, setDocs] = useState<Record<string, string>>({})
  useEffect(() => {
    setDocs({})
    let cancelled = false
    shown.forEach((name) => {
      const url = urls[name]
      if (url) fetch(url).then((response) => response.text()).then((text) => { if (!cancelled) setDocs((current) => ({ ...current, [name]: text })) }).catch(() => undefined)
    })
    return () => { cancelled = true }
    // Read each shown document once its file link is ready.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id, urls['notes.md'], urls['transcript.md'], urls['transcript.txt'], urls['result.md']])

  useEffect(() => { setEditing(false); setEditingNotes(false) }, [job.id])
  useEffect(() => {
    setConfirming(false); setError('')
    if (job.status !== 'done') return
    let cancelled = false
    const made: string[] = []
    void Promise.all(files.map(async (output) => {
      const url = await fileUrl(job, output)
      made.push(url)
      if (!cancelled) setUrls((current) => ({ ...current, [output.name]: url }))
    })).catch((reason) => { if (!cancelled) setError(reason instanceof Error ? reason.message : 'The file could not be loaded.') })
    return () => { cancelled = true; made.forEach((url) => URL.revokeObjectURL(url)); setUrls({}) }
    // Load each finished job's files once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id, job.status, revision])
  const groups = DOWNLOAD_GROUPS.map((group) => ({ label: group.label, items: Object.entries(group.files).filter(([name]) => others.some((output) => output.name === name) && urls[name]).map(([name, label]) => ({ name, label, url: urls[name] })) }))
    .filter((group) => group.items.length)
  const grouped = new Set(DOWNLOAD_GROUPS.flatMap((group) => Object.keys(group.files)))
  const title = jobTitle(job)
  const details = job.details ?? {}
  const seconds = jobSeconds(job)
  const prompt = typeof job.inputs.prompt === 'string' ? job.inputs.prompt : null
  const sentPrompt = typeof details.prompt === 'string' && details.prompt !== prompt ? details.prompt : null
  const jobFields = fieldsFor(generation, job.inputs.mode)
  const applies = (field: InputField) => Object.entries(field.show_when ?? {}).every(([key, value]) => job.inputs[key] === value)
  const fields = jobFields.filter((field) => field.key !== 'prompt' && field.kind !== 'files' && field.kind !== 'crop' && applies(field) && job.inputs[field.key] != null && job.inputs[field.key] !== '')
  const framed = jobFields.filter((field) => field.kind === 'crop' && typeof job.inputs[field.key] === 'string').map((field) => field.target).join(' and ')
  const fileFields = jobFields.filter((field) => field.kind === 'files' && Array.isArray(job.inputs[field.key]) && (job.inputs[field.key] as JobFile[]).length)
  const mode = (generation.modes ?? []).length > 1 ? generation.modes?.find((item) => item.key === job.inputs.mode) : undefined
  const launch = job.launch
  const preset = launch ? runtime.presets[launch.preset] : undefined
  const gpus = launch?.gpus.map((index) => preset?.allowed_gpus.find((gpu) => gpu.index === index)?.name ?? `GPU ${index}`).join(' and ')
  const startSettings = launch ? Object.entries(launch.settings).map(([key, value]) => {
    const setting = preset?.settings.find((item) => item.key === key)
    return [setting?.label ?? key, typeof value === 'boolean' ? (value ? 'on' : 'off') : value == null ? 'automatic' : String(value)]
  }) : []
  const size = typeof details.width === 'number' && typeof details.height === 'number' ? `${details.width} × ${details.height}` : null
  const remove = async () => {
    setDeleting(true)
    const problem = await onDelete(job)
    setDeleting(false)
    if (problem) { setError(problem); setConfirming(false) }
  }
  return <article className="job-detail" aria-label={`${nounOf(generation)}: ${title}`}>
    <div className="job-head"><span className="job-head-status">{job.status !== 'done' && <StatePill state={job.status}>{statusLabel(job)}</StatePill>}
      <small>{when(job.created_at)}{job.status === 'done' && seconds != null ? ` · took ${formatSeconds(seconds)}` : ''}</small></span>
      {!active(job)
        ? confirming ? <span className="job-confirm"><span>Delete this {nounOf(generation)} and its files?</span>
            <button type="button" className="button button-danger" disabled={deleting} onClick={() => void remove()}><Trash2 size={16} />{deleting ? 'Deleting…' : 'Delete'}</button>
            <button type="button" className="button button-secondary" disabled={deleting} onClick={() => setConfirming(false)}>Keep</button></span>
          : <button type="button" className="button button-secondary button-danger-outline" onClick={() => setConfirming(true)}><Trash2 size={16} />Delete</button>
        : null}
    </div>
    {job.status === 'failed' && job.error_message && <small className="operation-error">{job.error_message}</small>}
    {error && <small className="operation-error" role="alert">{error}</small>}
    {media.filter((output) => !tiles.includes(output)).map((output) => <div className="job-media" key={output.name}>
      {urls[output.name] ? (output.mime.startsWith('audio/') ? <audio controls src={urls[output.name]} aria-label={`Play ${title}`} />
        : output.mime.startsWith('image/') ? <img src={urls[output.name]} alt={title} onLoad={sharpWhenEnlarged} />
          : <video controls src={urls[output.name]} aria-label={`Play ${title}`} />) : <div className="job-media-loading"><small>Loading…</small></div>}
    </div>)}
    {tiles.length > 0 && <ul className="job-media-tiles" aria-label="The other pictures">{tiles.map((output) => <li key={output.name}>
      {urls[output.name] ? <img src={urls[output.name]} alt={output.name} onLoad={sharpWhenEnlarged} /> : <span className="job-media-loading" />}
      <small>{output.name}</small>
    </li>)}</ul>}
    {docs['result.md'] && <section className="job-section job-document" aria-label="Decision"><Markdown text={docs['result.md']} /></section>}
    {docs['notes.md'] && (editingNotes && urls['meeting.json'] && onEditNotes
      ? <NotesEditor url={urls['meeting.json']} onSave={(edit) => onEditNotes(job, edit)} onClose={(saved) => { setEditingNotes(false); if (saved) setRevision((count) => count + 1) }} />
      : <section className="job-section job-document" aria-label="Notes"><Markdown text={docs['notes.md']} /></section>)}
    {docs['transcript.md'] && (editing && urls['meeting.json'] && onEditTranscript
      ? <TranscriptEditor url={urls['meeting.json']} onSave={(edit) => onEditTranscript(job, edit)} onClose={(saved) => { setEditing(false); if (saved) setRevision((count) => count + 1) }} />
      : <details className="job-section job-document disclosure" open={!urls['meeting.json'] || undefined}><summary><ChevronDown size={16} aria-hidden="true" className="disclosure-chevron" />Transcript</summary><Markdown text={docs['transcript.md'].replace(/^# .*\n+/, '')} /></details>)}
    {onMakeNotes && job.status === 'done' && !job.outputs.some((output) => output.name === 'notes.md') && job.outputs.some((output) => output.name === 'transcript.vtt') &&
      <MakeNotes job={job} models={onMakeNotes.models} make={onMakeNotes.make} />}
    {urls['meeting.json'] && (onEditNotes || onEditTranscript) && job.status === 'done' && <MeetingHistory url={urls['meeting.json']} version={revision} />}
    <div className="job-actions">
      <button type="button" className="button button-secondary" onClick={() => void onReuse(job)}><RotateCcw size={16} />Use these settings</button>
      {onEditNotes && !editingNotes && job.status === 'done' && urls['meeting.json'] && docs['notes.md'] &&
        <button type="button" className="button button-secondary" onClick={() => { setEditing(false); setEditingNotes(true) }}><Pencil size={16} />Edit notes</button>}
      {onEditTranscript && !editing && job.status === 'done' && urls['meeting.json'] && docs['transcript.md'] &&
        <button type="button" className="button button-secondary" onClick={() => { setEditingNotes(false); setEditing(true) }}><Pencil size={16} />Edit transcript</button>}
      {job.status === 'done' && !urls['meeting.json'] && docs['transcript.txt'] &&
        <button type="button" className="button button-secondary" onClick={() => { void navigator.clipboard.writeText(docs['transcript.txt']).then(() => setError(''), () => setError('The transcript could not be copied.')) }}><Copy size={16} />Copy the text</button>}
      {job.status === 'done' && onSaveVoice && media.filter((output) => output.mime.startsWith('video/') || output.mime.startsWith('audio/')).slice(0, 1).map((output) =>
        <button key={output.name} type="button" className="button button-secondary" disabled={!urls[output.name]} aria-expanded={savingVoice}
          title="Keep the sound of this result as a voice that speech models can speak in" onClick={() => setSavingVoice((open) => !open)}><MessageCircleMore size={16} />Save as voice</button>)}
      {job.status === 'done' && onUseSong && media.filter((output) => output.mime.startsWith('audio/')).slice(0, 1).map((output) =>
        <button key={`use-${output.name}`} type="button" className="button button-secondary" disabled={!urls[output.name]}
          title="Start a new version of this song, or redo a part of it" onClick={async () => { setError(await onUseSong(job, urls[output.name])) }}><Music size={16} />Use as source song</button>)}
      {job.status === 'done' && onUseFrame && media.filter((output) => output.mime.startsWith('video/')).slice(0, 1).map((output) =>
        <button key={`frame-${output.name}`} type="button" className="button button-secondary" disabled={!urls[output.name]}
          title="Start the next clip from the last frame of this one" onClick={async () => { setError(await onUseFrame(job, urls[output.name])) }}><ImageIcon size={16} />Use last frame as first picture</button>)}
      {job.status === 'done' && onUseClip && media.filter((output) => output.mime.startsWith('video/')).slice(0, 1).map((output) =>
        <button key={`clip-${output.name}`} type="button" className="button button-secondary" disabled={!urls[output.name]}
          title="Continue this clip" onClick={async () => { setError(await onUseClip(job, urls[output.name])) }}><Film size={16} />Use as source clip</button>)}
      {groups.map((group) => <DownloadMenu key={group.label} label={group.label} items={group.items} />)}
      {[...media, ...others].filter((output) => !grouped.has(output.name)).map((output) => urls[output.name] && <a key={output.name} className="button button-secondary" href={urls[output.name]} download={output.name}><Download size={16} />{output.name}</a>)}
      {active(job) && <button type="button" className="button button-secondary job-delete" disabled={deleting || job.progress === 'Cancelling'}
        onClick={async () => { setDeleting(true); setError(await onCancel(job)); setDeleting(false) }}><X size={16} />{job.progress === 'Cancelling' ? 'Cancelling…' : 'Cancel'}</button>}
    </div>
    {savingVoice && onSaveVoice && <SaveVoiceForm initialText={spokenLine(job.inputs.prompt) || (typeof job.inputs.prompt === 'string' ? job.inputs.prompt.slice(0, 1000) : '')}
      onSave={async (name, text) => { const output = media.find((item) => item.mime.startsWith('video/') || item.mime.startsWith('audio/')); const problem = output && urls[output.name] ? await onSaveVoice(job, urls[output.name], name, text) : 'The sound is not loaded yet.'; if (!problem) setSavingVoice(false); return problem }}
      onCancel={() => setSavingVoice(false)} />}
    {fileFields.length > 0 && <section className="job-section"><h4>References</h4><div className="input-thumbs">
      {fileFields.map((field) => (job.inputs[field.key] as JobFile[]).map((file) => <div key={file.name} className="input-group"><span>{field.label}</span><InputThumb job={job} file={file} inputUrl={inputUrl} /></div>))}
    </div></section>}
    {prompt && <section className="job-section"><h4>{jobFields.find((field) => field.key === 'prompt')?.label ?? 'Description'}</h4><p className="job-prompt">{prompt}</p></section>}
    <details className="job-section disclosure job-how"><summary><ChevronDown size={16} aria-hidden="true" className="disclosure-chevron" />Settings and model</summary>
    <section className="job-subsection"><h4>Settings</h4><dl className="job-facts">
      {mode && <Row label="Made">{mode.label}</Row>}
      {framed && <Row label="Framing">chosen on the preview ({framed} frame)</Row>}
      {fields.map((field) => <Row key={field.key} label={field.label}>{field.kind === 'textarea' ? <span className="job-prompt">{String(job.inputs[field.key])}</span>
        : field.kind === 'choice' ? optionLabel(String(job.inputs[field.key]), field.option_labels) : String(job.inputs[field.key])}</Row>)}
      {typeof details.seed === 'number' && job.inputs.seed == null && <Row label="Seed used">{details.seed}</Row>}
      {typeof details.steps === 'number' && <Row label="Steps">{details.steps}</Row>}
      {size && <Row label="Size">{size}</Row>}
      {typeof details.clip_seconds === 'number' && <Row label="Length">{details.clip_seconds} s{typeof details.fps === 'number' ? ` at ${details.fps} fps` : ''}</Row>}
      {typeof details.audio_seconds === 'number' && <Row label="Length">{formatSeconds(details.audio_seconds)}</Row>}
      {seconds != null && job.status === 'done' && <Row label="Time to make">{formatSeconds(seconds)}</Row>}
    </dl></section>
    {launch && <section className="job-subsection"><h4>Model</h4><dl className="job-facts">
      <Row label="Model">{preset?.name ?? launch.preset}</Row>
      {gpus && <Row label="Card">{gpus}</Row>}
      {startSettings.map(([label, value]) => <Row key={label} label={label}>{value}</Row>)}
    </dl></section>}
    </details>
    {sentPrompt && <details className="job-section job-sent disclosure"><summary><ChevronDown size={16} aria-hidden="true" className="disclosure-chevron" />Full prompt sent to the model</summary><pre>{sentPrompt}</pre></details>}
  </article>
}

/** A picture shown at 1.5 times its size or more (pixel art at its true size) keeps hard pixel edges instead of being smoothed. */
function sharpWhenEnlarged(event: React.SyntheticEvent<HTMLImageElement>) {
  const image = event.currentTarget
  image.classList.toggle('enlarged', image.naturalWidth > 0 && image.clientWidth >= image.naturalWidth * 1.5)
}

/** A result in a modal dialog over the page: Escape, the close button or a click outside closes it. */
export function JobModal({ open, onClose, title, children }: { open: boolean; onClose: () => void; title: string; children: React.ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    if (!dialog) return
    if (open && !dialog.open) dialog.showModal()
    if (!open && dialog.open) dialog.close()
  }, [open])
  return <dialog ref={ref} className="job-modal" aria-label={title} onClose={onClose} onClick={(event) => { if (event.target === ref.current) onClose() }}>
    {open && <div className="job-modal-body">
      <div className="job-modal-head"><strong>{title}</strong><button type="button" className="icon-button" aria-label="Close" onClick={onClose}><X size={18} /></button></div>
      {children}
    </div>}
  </dialog>
}

export const LICENSE_WORD: Record<RuntimeLicense['use'], string> = { work: 'Work use', conditions: 'Check terms', personal: 'Personal use only' }
const LICENSE_MEANING: Record<RuntimeLicense['use'], string> = {
  work: 'Free for a company\'s own use as far as its licences say.',
  conditions: 'Free for company use with limits to check, listed below.',
  personal: 'Non-commercial or limited by territory: keep it to your own machine and your own use.',
}

/** The licence verdict as a small label on a model's card. A model with no licence recorded says so. */
export function LicenseBadge({ license }: { license?: RuntimeLicense | null }) {
  const use = license?.use ?? 'unreviewed'
  return <span className={`license-badge license-${use}`} title={license ? `${LICENSE_MEANING[license.use]} Weights: ${license.weights}.` : 'No licence has been recorded for this model.'}>{license ? LICENSE_WORD[license.use] : 'Licence not reviewed'}</span>
}

/** The licence in the model's details: weights, code, what it allows and where to read it. A reading, not legal advice. */
export function LicenseDetails({ license }: { license?: RuntimeLicense | null }) {
  if (!license) return <section className="runtime-license" aria-label="Licence"><h3>Licence</h3><p>No licence has been recorded for this model. Read its terms before anyone else uses it.</p></section>
  return <section className="runtime-license" aria-label="Licence">
    <h3>Licence <LicenseBadge license={license} /></h3>
    <dl>
      <dt>Weights</dt><dd>{license.weights}</dd>
      {license.code && <><dt>Code</dt><dd>{license.code}</dd></>}
    </dl>
    <p>{LICENSE_MEANING[license.use]}{license.note ? ` ${license.note}` : ''}</p>
    {license.url && <p><a href={license.url} target="_blank" rel="noreferrer noopener">Read the licence <ArrowUpRight size={14} aria-hidden="true" /></a></p>}
    <p className="runtime-license-caveat">This is a plain-words reading of the licences, not legal advice.</p>
  </section>
}

/** What a setting sized from free RAM comes to now: the automatic size, or how much fits beside a chosen number. */
export function roomText(room: RamRoom, value: SettingValue, unit: string | null): string {
  const u = unit ? ` ${unit}` : ''
  const most = room.most_useful
  if (room.fits_up_to == null) return 'The free RAM is not known right now.'
  if (value === null) {
    const auto = room.automatic ?? 0
    if (most != null && auto >= most) return `Automatic: ${auto}${u}, all the model can use.`
    return `Automatic: ${auto}${u}, what is free now${most != null ? ` (it can use up to ${most}${u}; the rest is read from the SSD, which is slower)` : ''}. Stop other models or programs to give it more, or set a number to leave room for them.`
  }
  const chosen = typeof value === 'number' ? value : 0
  const fits = `${room.fits_up_to}${u} fits now${most != null ? `; it can use up to ${most}${u}` : ''}.`
  return chosen > room.fits_up_to ? `${chosen}${u} is more than is free: ${fits}` : fits
}

export function RuntimeCard({ runtime, model, host, fresh, pending, refusal, message, onRun, openHref, aside, usage, color, estimate, onEstimate }: {
  runtime: Runtime; model?: Model; host?: Host; fresh: boolean; pending: boolean; refusal?: Refusal; message?: string
  onRun: (runtime: Runtime, action: 'start' | 'stop', launch?: Launch) => Promise<void>
  /** Link to this service's generation page, for services that make something. */
  openHref?: string
  /** Shown beside the controls, inside the card (the Models page puts start/stop history here). */
  aside?: React.ReactNode
  /** Measured RAM/VRAM of this model's processes, and its color in the memory bars. */
  usage?: ModelMemory; color?: string
  /** Ask the host what a start with the current choices would need; the card reports it through onEstimate. */
  estimate?: (runtime: Runtime, launch: Launch, signal: AbortSignal) => Promise<RuntimeEstimate>
  onEstimate?: (estimate: RuntimeEstimate | null) => void
}) {
  const initialPreset = runtime.last_launch?.preset && runtime.presets[runtime.last_launch.preset] ? runtime.last_launch.preset : runtime.default_preset
  const [launch, setLaunch] = useState<Launch>(() => defaultLaunch(runtime, initialPreset))
  const [advanced, setAdvanced] = useState(false)
  // Cards start folded to one row; a fresh refusal or message opens it so the reason is in view. An old error
  // state does not: its badge in the row already says so.
  const [open, setOpen] = useState(false)
  const needsAttention = !!refusal || !!message
  useEffect(() => { if (needsAttention) setOpen(true) }, [needsAttention])
  const preset = runtime.presets[launch.preset]
  const state = model?.state ?? 'unknown'
  const stopped = ['unloaded', 'error'].includes(state)
  const running = ['ready', 'cleanup_failed'].includes(state)
  const problems = Object.fromEntries((preset?.settings ?? []).map((setting) => [setting.key, settingProblem(setting, launch.settings[setting.key] ?? null)]))
  const valid = !!preset && launch.gpus.length > 0 && Object.values(problems).every((problem) => !problem)
  const canStart = fresh && host?.loading_enabled === true && stopped && valid && !pending
  const [need, setNeed] = useState<RuntimeEstimate | null>(null)
  const [needError, setNeedError] = useState('')
  const wantEstimate = !!estimate && stopped && valid && !pending
  const launchKey = JSON.stringify(launch)
  // Whole GiB, so the estimate is asked again when free RAM moves but not on every telemetry sample.
  const freeRamGib = Math.floor((host?.ram?.available_bytes ?? 0) / 2 ** 30)
  useEffect(() => {
    if (!wantEstimate || !estimate) { setNeed(null); setNeedError(''); onEstimate?.(null); return }
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      estimate(runtime, launch, controller.signal)
        .then((result) => { setNeed(result); setNeedError(''); onEstimate?.(result) })
        .catch((reason) => { if (!controller.signal.aborted) { setNeed(null); setNeedError(reason instanceof Error ? reason.message : 'The estimate is unavailable.'); onEstimate?.(null) } })
    }, 250)
    return () => { window.clearTimeout(timer); controller.abort() }
    // Re-ask when the choices change; the callbacks are recreated on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [wantEstimate, launchKey, runtime.id, freeRamGib])
  const fits = need ? estimateFit(host, need, fresh) : []
  const stateText = ({ unloaded: 'Stopped', loading: 'Loading', ready: 'Running', unloading: 'Stopping', error: 'Stopped after an error', cleanup_failed: 'Stop did not finish' } as Record<string, string>)[state] ?? state
  const setValue = (key: string, value: SettingValue) => setLaunch((current) => ({ ...current, settings: { ...current.settings, [key]: value } }))
  const choosePreset = (key: string) => setLaunch(defaultLaunch(runtime, key))
  const reset = () => setLaunch(defaultLaunch({ ...runtime, last_launch: null }, launch.preset))

  const cardNote = preset?.card_notes?.[[...launch.gpus].sort((a, b) => a - b).join(',')]
  // Settings marked advanced fold away; a plugin that marks none keeps all of them folded, as before.
  const anyAdvanced = !!preset?.settings.some((setting) => setting.advanced)
  const essentials = anyAdvanced ? preset!.settings.filter((setting) => !setting.advanced) : []
  const advancedSettings = anyAdvanced ? preset!.settings.filter((setting) => setting.advanced) : (preset?.settings ?? [])
  const settingField = (setting: RuntimeSetting) => {
          const value = launch.settings[setting.key] ?? null
          const id = `${runtime.id}-${setting.key}`
          const room = need?.ram_room?.[setting.key]
          return <div className="field" key={setting.key}>
            <FieldLabel htmlFor={id} label={setting.label} suffix={setting.unit ? ` (${setting.unit})` : ''} help={setting.help} />
            {setting.kind === 'bool' ? <input id={id} type="checkbox" disabled={!stopped || pending} checked={value === true} onChange={(event) => setValue(setting.key, event.target.checked)} />
              : setting.kind === 'choice' ? <select id={id} className="text-input" disabled={!stopped || pending} value={String(value ?? '')} onChange={(event) => setValue(setting.key, event.target.value)}>{(setting.options ?? []).map((option) => <option key={option} value={option}>{optionLabel(option, setting.option_labels)}</option>)}</select>
              : <input id={id} className="text-input" type="number" step={1} min={setting.minimum ?? undefined} max={setting.maximum ?? undefined} disabled={!stopped || pending}
                  placeholder={setting.kind === 'optional_int' ? (room?.automatic != null ? `Automatic (${room.automatic})` : 'Automatic') : undefined} value={value === null ? '' : String(value)}
                  onChange={(event) => setValue(setting.key, event.target.value === '' ? null : Number(event.target.value))} />}
            {room && stopped && <small className="field-note">{roomText(room, value, setting.unit)}</small>}
            {problems[setting.key] && <small className="field-problem"><AlertCircle size={16} aria-hidden="true" />{problems[setting.key]}</small>}
            {setting.key === 'ram_reserve_mib' && value === 0 && <small className="field-warning"><AlertTriangle size={16} aria-hidden="true" />The RAM guard is off. Fine when this model is the only thing running; risky when other models need RAM.</small>}
          </div>
  }
  const detailsId = `${runtime.id}-details`
  const shortName = (name: string) => name.replace(/^NVIDIA (GeForce )?/, '')
  const gpuLimit = preset?.max_gpus ?? runtime.max_gpus
  // The cards in the folded row: choosable while stopped, the ones in use while running.
  const shownGpus = running || !stopped ? (runtime.last_launch?.gpus ?? launch.gpus) : launch.gpus
  const shortFall = fits.find((fit) => fit.fits === false)
  const fitWord = !stopped ? null
    : launch.gpus.length === 0 ? { kind: 'no', text: 'Choose a card' }
      : !valid ? { kind: 'no', text: 'Check settings' }
        : needError ? null
          : !need ? { kind: 'wait', text: 'Checking…' }
            : shortFall ? { kind: 'no', text: `${shortFall.key === 'ram' ? shortFall.label : shortName(shortFall.label)}: ${formatBytes(shortFall.need - (shortFall.free ?? 0))} short` }
              : fits.every((fit) => fit.fits === true) ? { kind: 'yes', text: 'Fits' } : { kind: 'wait', text: 'Fit unknown' }
  const unified = isUnified(host) // one memory pool: no separate VRAM to show
  const usedVram = usage ? Object.values(usage.gpus).reduce((sum, bytes) => sum + bytes, 0) : 0
  const license = preset?.license ?? runtime.license
  const summary = preset && <div className="runtime-summary">
    <fieldset className="runtime-chips" disabled={!stopped || pending}>
      <legend className="sr-only">GPUs</legend>
      {preset.allowed_gpus.filter((gpu) => stopped || shownGpus.includes(gpu.index)).map((gpu) => {
        const on = shownGpus.includes(gpu.index)
        return <label key={gpu.index} title={gpu.name} className={`runtime-chip ${on ? 'runtime-chip-on' : ''}`}>
          {gpuLimit === 1
            ? <input type="radio" name={`${runtime.id}-gpu`} aria-label={gpu.name} checked={on} onChange={() => setLaunch((current) => ({ ...current, gpus: [gpu.index] }))} />
            : <input type="checkbox" aria-label={gpu.name} checked={on} onChange={(event) => setLaunch((current) => ({ ...current, gpus: event.target.checked ? [...current.gpus, gpu.index].sort() : current.gpus.filter((item) => item !== gpu.index) }))} />}
          <span>{shortName(gpu.name)}</span></label>
      })}
    </fieldset>
    {/* Under the card names, with its height always reserved, so the row above never moves as these come and go. */}
    <div className="runtime-status">
      {!stopped && <StatePill state={pending ? 'loading' : state}>{pending ? 'Working…' : stateText}</StatePill>}
      {fitWord && <span className={`runtime-fitword fitword-${fitWord.kind}`}>{fitWord.kind === 'yes' ? <Check size={14} aria-hidden="true" /> : fitWord.kind === 'no' ? <X size={14} aria-hidden="true" /> : null}{fitWord.text}</span>}
      {running && usage && <span className="runtime-fitword">{unified ? `${formatBytes(usage.ram_bytes)} memory` : `${formatBytes(usedVram)} VRAM · ${formatBytes(usage.ram_bytes)} RAM`}</span>}
    </div>
  </div>
  return <article className={`profile-card runtime-card ${open ? 'runtime-card-open' : ''}`}>
    <div className="profile-card-main"><div className="model-icon" style={color ? { color, background: `${color}1f` } : undefined}><WorkloadIcon workload={runtime.workload} size={20} /></div><div className="profile-card-title"><div><strong>{runtime.name}</strong><span className="profile-id">{runtime.workload}</span><LicenseBadge license={license} /></div>
      {summary}
      <div className="profile-actions runtime-head-actions">
        {stopped && <button className="button button-primary" disabled={!canStart} title={!fresh ? 'A fresh telemetry sample is required.' : !host?.loading_enabled ? host?.loading_reason : !valid ? 'Fix the highlighted settings first.' : undefined} onClick={() => void onRun(runtime, 'start', launch)}><ArrowUpRight size={16} />Start</button>}
        {running && <button className="button button-secondary" disabled={pending || !fresh} onClick={() => void onRun(runtime, 'stop')}><X size={16} />Stop</button>}
        <button type="button" className="icon-button runtime-toggle" aria-expanded={open} aria-controls={detailsId} aria-label={`${open ? 'Hide' : 'Show'} details for ${runtime.name}`} title={open ? 'Hide details' : 'Details and settings'} onClick={() => setOpen(!open)}><ChevronDown size={18} className={open ? 'chevron-open' : ''} /></button>
      </div></div></div>
    {open && <div className="runtime-details" id={detailsId}>
    {runtime.description && <p className="runtime-description">{runtime.description}</p>}

    <div className={`runtime-body ${aside ? 'runtime-body-split' : ''}`}><div className="runtime-controls">
    <LicenseDetails license={license} />
    {Object.keys(runtime.presets).length > 1 && <fieldset className="runtime-choice" disabled={!stopped || pending}>
      <legend>Model</legend>
      {Object.entries(runtime.presets).map(([key, item]) => <label key={key} title={item.name} className={`runtime-option ${launch.preset === key ? 'runtime-option-on' : ''}`}><input type="radio" name={`${runtime.id}-preset`} checked={launch.preset === key} onChange={() => choosePreset(key)} /><span>{item.name}</span></label>)}
      {preset?.description && <p className="runtime-preset-description">{preset.description}</p>}
    </fieldset>}

    {Object.keys(runtime.presets).length === 1 && preset?.description && <p className="runtime-preset-description">{preset.description}</p>}
    {cardNote && <p className="runtime-preset-description">{cardNote}</p>}

    {stopped && need && <div className="runtime-fit" aria-label={`${runtime.name} if started`} title="An estimate; checked again when you press Start.">
      {fits.map((fit) => <div className="runtime-fit-row" key={fit.key}>
        <strong>{fit.key === 'ram' ? fit.label : `${fit.label} VRAM`}</strong>
        <span title={`Available is the free memory now, less ${formatBytes(fit.headroom)} kept back for the system and anything other models have reserved.`}>{formatBytes(fit.need)} needed, {fit.free == null ? 'available amount unknown' : `${formatBytes(fit.free)} available`}</span>
        {fit.fits === true ? <span className="fit-yes"><Check size={16} />Fits</span>
          : fit.fits === false ? <span className="fit-no"><X size={16} />{formatBytes(fit.need - (fit.free ?? 0))} short</span>
            : <span className="fit-unknown"><HelpCircle size={16} />Unknown</span>}
      </div>)}
      {runtime.chat && !unified && <p className="runtime-fit-note">A text model then uses whatever VRAM is free beyond what you leave free.</p>}
      {(preset?.settings ?? []).filter((setting) => need.ram_room?.[setting.key]).map((setting) =>
        <p className="runtime-fit-note" key={setting.key}>{setting.label}: {roomText(need.ram_room![setting.key], launch.settings[setting.key] ?? null, setting.unit)} Change it under Advanced settings.</p>)}
    </div>}
    {stopped && needError && <p className="runtime-fit-error" role="status"><AlertCircle size={16} />{needError}</p>}

    {preset && essentials.length > 0 && <div className="runtime-settings runtime-settings-main">{essentials.map(settingField)}</div>}
    {preset && advancedSettings.length > 0 && <div className="runtime-advanced">
      <button type="button" className="text-button" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}><ChevronDown size={16} className={advanced ? 'chevron-open' : ''} /> Advanced settings</button>
      {advanced && <div className="runtime-settings">
        {advancedSettings.map(settingField)}
        <div className="runtime-settings-actions"><button type="button" className="button button-secondary" disabled={!stopped || pending} onClick={reset}>Reset to defaults</button></div>
      </div>}
    </div>}

    {usage && !stopped && <p className="runtime-usage" aria-label={`${runtime.name} memory use`}>
      <span className="usage-swatch" style={{ background: color }} />
      <span>Using {formatBytes(usage.ram_bytes)} of RAM{Object.entries(usage.gpus).filter(([, bytes]) => bytes > 0).map(([id, bytes]) => ` · ${formatBytes(bytes)} on the ${host?.gpus.find((gpu) => gpu.id === id)?.name ?? 'GPU'}`).join('')}</span>
      {usage.error && <small>{usage.error}</small>}
    </p>}
    {refusal && <RefusalDetails refusal={refusal} gpus={host?.gpus} />}
    {message && <p className="runtime-message" aria-live="polite">{message}</p>}
    </div>{aside && <div className="runtime-aside">{aside}</div>}</div>
    <div className="profile-card-footer"><span className="worker-caption">{running && model ? (unified ? 'Running. Stop it to free its memory.' : 'Running. Stop it to free its RAM and VRAM.') : stopped ? 'Stopped. Nothing is using memory.' : 'Working. This can take several minutes.'}</span><div className="profile-actions">
      {openHref && state === 'ready' && <a className="button button-secondary" href={openHref}>Open {runtime.name}</a>}
    </div></div>
    </div>}
  </article>
}

