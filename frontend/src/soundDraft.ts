import type { Kit } from './roleDraft'
import type { SoundInfo } from './types'

/** The sound model's capabilities as the page's role kit: one form, no files. */
export const soundKit = (sound: SoundInfo): Kit => ({
  roles: sound.roles, fileRoles: [], sources: { create: sound.create },
  droppable: { length: 'the length', loop: 'the loop', negative: 'the sounds to leave out', steps: 'the steps', guidance: 'how strictly it follows the description' },
})

/** Starting points for a description, which every sound model reads; a click puts one in the box to edit. */
export const SOUND_EXAMPLES: ReadonlyArray<readonly [string, string]> = [
  ['Ocean waves', 'Waves rolling onto a sandy beach and pulling back over pebbles, a light sea breeze, field recording, no music.'],
  ['Forest birds', 'Birds singing in a quiet forest in the morning, leaves rustling in a soft wind, a woodpecker far off, field recording, no music.'],
  ['Babbling brook', 'A shallow brook babbling over smooth stones, close by, with birds in the trees around it, field recording, no music.'],
  ['Waterfall', 'A large waterfall crashing into a pool, a steady deep roar with spray and splashing, heard from nearby, field recording.'],
  ['Distant seagulls', 'Seagulls calling in the distance over a harbour, gentle waves lapping against a wall, wind, field recording, no music.'],
  ['Rain on a roof', 'Steady rain falling on a tin roof, drips from the gutter, distant soft thunder, field recording, no music.'],
]
