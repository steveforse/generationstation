import type { SessionState } from './session'
import type { HostedProvider, Runtime } from './types'

/** Thinking levels the chat offers on a hosted model: a level is sent as the gateway's reasoning effort, off sends none. */
const THINKING = { levels: ['low', 'medium', 'high'], default: 'low', off: true }

/** The models of hosted providers that the chat offers, as chat runtimes with the id "<provider>:<model>". They are always ready:
 * nothing runs on the host for them. */
export function hostedRuntimes(providers: HostedProvider[] | undefined): Runtime[] {
  // A provider that cannot be reached (its last lookup failed) offers nothing until it answers again.
  return (providers ?? []).filter((provider) => !provider.error).flatMap((provider) => provider.models.filter((model) => model.enabled && (model.output ?? 'text') === 'text').map((model): Runtime => ({
    id: `${provider.id}:${model.id}`, kind: 'hosted', name: `${model.name} (${provider.name})`, description: `Hosted by ${provider.name}.`, workload: 'text',
    port: 0, default_preset: '', presets: {}, last_launch: null, chat: true, thinking: THINKING,
  })))
}

/** The models a page that makes things can use: the host's own and its hosted transcription and speech models (kind "hosted"). */
export const withHosted = (state: Pick<SessionState, 'runtimes' | 'hosted'>): Runtime[] => [...(state.runtimes ?? []), ...state.hosted]

/** A model's state for those pages: a hosted one is ready while it is offered (its provider answers), since nothing starts here. */
export const modelState = (state: Pick<SessionState, 'models' | 'hosted'>, id: string | undefined) =>
  state.hosted.some((runtime) => runtime.id === id) ? 'ready' : state.models?.find((model) => model.id === id)?.state

/** The hosted chat models meeting notes may use, for a text model menu: those of providers the person allowed to receive meetings. */
export const hostedMeetingChoices = (providers: HostedProvider[] | undefined) => (providers ?? []).filter((provider) => provider.meetings && !provider.error)
  .flatMap((provider) => provider.models.filter((model) => model.enabled && (model.output ?? 'text') === 'text')
    .map((model) => ({ value: `${provider.id}:${model.id}`, label: `${model.name} (hosted by ${provider.name})` })))
