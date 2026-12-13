/** Short synthesized sounds and haptic taps for Quick Play. No audio files are loaded. */

export interface FeedbackPrefs { sound: boolean; haptics: boolean }
export type FeedbackCue = 'deal' | 'correct' | 'wrong' | 'finish' | 'best';

export const FEEDBACK_KEY = 'counting-trainer:feedback:v1';
export const DEFAULT_FEEDBACK: FeedbackPrefs = { sound: true, haptics: true };

/** A correct answer climbs one semitone per combo step, up to an octave. */
export const COMBO_PITCH_STEPS = 12;
export function comboPitch(combo: number, base = 587.33): number {
  const step = Math.min(COMBO_PITCH_STEPS, Math.max(0, Math.floor(combo) - 1));
  return base * 2 ** (step / 12);
}

const HAPTIC_PATTERNS: Record<FeedbackCue, number[]> = {
  deal: [], correct: [12], wrong: [35, 60, 35], finish: [20], best: [20, 50, 20, 50, 40],
};

let prefs: FeedbackPrefs = DEFAULT_FEEDBACK;
let context: AudioContext | null = null;
let noise: AudioBuffer | null = null;

export function setFeedbackPrefs(next: FeedbackPrefs) { prefs = next; }

type AudioWindow = Window & { webkitAudioContext?: typeof AudioContext };

/** Browsers start audio only from a tap or key press, so call this from one. */
export function unlockAudio(): AudioContext | null {
  if (typeof window === 'undefined') return null;
  try {
    if (!context) {
      const Ctor = window.AudioContext ?? (window as AudioWindow).webkitAudioContext;
      if (!Ctor) return null;
      context = new Ctor();
    }
    if (context.state !== 'running') void context.resume().catch(() => {});
    return context;
  } catch { return null; }
}

interface Tone { from: number; to?: number; start?: number; length: number; gain: number; type?: OscillatorType }

function tone(ctx: AudioContext, { from, to = from, start = 0, length, gain, type = 'sine' }: Tone) {
  const at = ctx.currentTime + start;
  const oscillator = ctx.createOscillator();
  const amp = ctx.createGain();
  oscillator.type = type;
  oscillator.frequency.setValueAtTime(from, at);
  if (to !== from) oscillator.frequency.exponentialRampToValueAtTime(to, at + length);
  amp.gain.setValueAtTime(0.0001, at);
  amp.gain.exponentialRampToValueAtTime(gain, at + 0.008);
  amp.gain.exponentialRampToValueAtTime(0.0001, at + length);
  oscillator.connect(amp).connect(ctx.destination);
  oscillator.start(at);
  oscillator.stop(at + length + 0.02);
}

/** A card landing on felt: a few milliseconds of band-passed noise. */
function snap(ctx: AudioContext, start = 0) {
  if (!noise) {
    const length = Math.floor(ctx.sampleRate * 0.045);
    noise = ctx.createBuffer(1, length, ctx.sampleRate);
    const data = noise.getChannelData(0);
    for (let i = 0; i < length; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / length) ** 2;
  }
  const source = ctx.createBufferSource();
  const filter = ctx.createBiquadFilter();
  const amp = ctx.createGain();
  source.buffer = noise;
  filter.type = 'bandpass'; filter.frequency.value = 2400; filter.Q.value = 0.7;
  amp.gain.value = 0.2;
  source.connect(filter).connect(amp).connect(ctx.destination);
  source.start(ctx.currentTime + start);
}

function play(cue: FeedbackCue, combo: number) {
  const ctx = unlockAudio();
  if (!ctx) return;
  if (ctx.state === 'running') { emit(ctx, cue, combo); return; }
  // Safari unlocks a moment after the tap. A context that stays locked would
  // queue every cue and release them together, so late cues are dropped.
  const asked = performance.now();
  void ctx.resume().then(() => { if (performance.now() - asked < 250) emit(ctx, cue, combo); }).catch(() => {});
}

function emit(ctx: AudioContext, cue: FeedbackCue, combo: number) {
  if (cue === 'deal') { snap(ctx); snap(ctx, 0.07); }
  else if (cue === 'correct') {
    const pitch = comboPitch(combo);
    tone(ctx, { from: pitch, length: 0.1, gain: 0.1, type: 'triangle' });
    tone(ctx, { from: pitch * 1.5, start: 0.045, length: 0.09, gain: 0.05, type: 'triangle' });
  } else if (cue === 'wrong') tone(ctx, { from: 196, to: 104, length: 0.2, gain: 0.16 });
  else {
    const notes = cue === 'best' ? [523.25, 659.25, 783.99, 1046.5] : [523.25, 659.25];
    notes.forEach((from, index) => tone(ctx, { from, start: index * 0.09, length: 0.22, gain: 0.09, type: 'triangle' }));
  }
}

/** iOS has no Vibration API. Toggling a native switch control gives the system's light tick. */
function switchTick() {
  const label = document.createElement('label');
  const input = document.createElement('input');
  label.setAttribute('aria-hidden', 'true');
  label.style.display = 'none';
  input.type = 'checkbox';
  input.setAttribute('switch', '');
  label.appendChild(input);
  document.head.appendChild(label);
  label.click();
  document.head.removeChild(label);
}

function tap(pattern: number[]) {
  if (!pattern.length || typeof navigator === 'undefined') return;
  if (typeof navigator.vibrate === 'function') { navigator.vibrate(pattern); return; }
  const pulses = Math.ceil(pattern.length / 2);
  switchTick();
  for (let pulse = 1; pulse < pulses; pulse++) window.setTimeout(() => { try { switchTick(); } catch { /* optional */ } }, pulse * 110);
}

/** Sound and touch feedback are decoration: a failure here never interrupts a run. */
export function playCue(cue: FeedbackCue, combo = 0) {
  if (typeof window === 'undefined') return;
  if (prefs.sound) { try { play(cue, combo); } catch { /* optional */ } }
  if (prefs.haptics) { try { tap(HAPTIC_PATTERNS[cue]); } catch { /* optional */ } }
}
