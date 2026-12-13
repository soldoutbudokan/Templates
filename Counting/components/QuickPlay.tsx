'use client';

import { useEffect, useRef, useState } from 'react';
import { Action, formatAction } from '@/lib/basicStrategy';
import { parseCount, signed } from '@/lib/countPolicy';
import { getCardValue } from '@/lib/deck';
import PlayingCard from './PlayingCard';
import GameIcon from './GameIcon';
import { useProgress } from './ProgressProvider';
import { progressDateKey } from '@/lib/progressSync';
import { describeSituation, explainStrategyCase, STRATEGY_PROFILE } from '@/lib/strategyPractice';
import { DEFAULT_FEEDBACK, FEEDBACK_KEY, playCue, setFeedbackPrefs, unlockAudio } from '@/lib/feedback';
import { usePersistedState } from '@/lib/usePersistedState';
import InstallHint from './InstallHint';
import {
  createQuickQuestions, createQuickResult, lastQuickMode, quickLaunchMode, quickMisses,
  QUICK_ACTION_SLOTS, QUICK_CORRECT_BEAT_MS, QUICK_DURATION_MS, QUICK_MIN_ANSWER_MS, QUICK_MISS_BEAT_MS,
  quickHistoryStats, quickRunCreditsDay, recordQuickAnswer,
  summarizeQuickAnswers, QuickAnswer, QuickHistory, QuickMode, QuickQuestion, QuickSessionResult,
} from '@/lib/quickPlay';

type Phase = 'idle' | 'question' | 'feedback' | 'paused' | 'done';
type Destination = 'train' | 'table' | 'strategy';
interface Props {
  onActiveChange: (active: boolean) => void;
  onOpenTraining: (target: Destination) => void;
}
const LANES: { mode: QuickMode; title: string; description: string }[] = [
  { mode: 'counting', title: 'Count', description: 'Quick pairs. Keep the tally.' },
  { mode: 'strategy', title: 'Strategy', description: 'See a hand. Choose your play.' },
  { mode: 'mixed', title: 'Mixed', description: 'Switch between both skills.' },
];
const SHORTCUTS: Record<Action, string> = { hit: 'H', stand: 'S', double: 'D', split: 'P', surrender: 'R' };

export default function QuickPlay({ onActiveChange, onOpenTraining }: Props) {
  const { progress, loaded, today, saveQuick } = useProgress();
  const history = progress.quick;
  const [mode, setMode] = useState<QuickMode>('mixed');
  const [phase, setPhase] = useState<Phase>('idle');
  const [questions, setQuestions] = useState<QuickQuestion[]>([]);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<QuickAnswer[]>([]);
  const [remaining, setRemaining] = useState(QUICK_DURATION_MS);
  const [numericGuess, setNumericGuess] = useState('');
  const [held, setHeld] = useState(false);
  const [inputMessage, setInputMessage] = useState('');
  const [result, setResult] = useState<QuickSessionResult | null>(null);
  const [personalBest, setPersonalBest] = useState(false);
  const phaseRef = useRef<Phase>('idle');
  const pausedPhase = useRef<'question' | 'feedback'>('question');
  const questionsRef = useRef<QuickQuestion[]>([]);
  const indexRef = useRef(0);
  const answersRef = useRef<QuickAnswer[]>([]);
  const historyRef = useRef<QuickHistory>(history);
  historyRef.current = history;
  const seedRef = useRef(0);
  const runModeRef = useRef<QuickMode>('mixed');
  const startedAt = useRef('');
  const elapsed = useRef(0);
  const clockStarted = useRef<number | null>(null);
  const feedbackWait = useRef(QUICK_CORRECT_BEAT_MS);
  const feedbackDeadline = useRef<number | null>(null);
  const shownAt = useRef(0);
  const launched = useRef(false);
  const [feedback, setFeedback] = usePersistedState(FEEDBACK_KEY, DEFAULT_FEEDBACK);
  const feedbackHeld = useRef(false);
  const answered = useRef(false);
  const finished = useRef(false);
  const interrupted = useRef(false);
  const pauseHandler = useRef<() => void>(() => {});

  useEffect(() => { onActiveChange(['question', 'feedback', 'paused'].includes(phase)); }, [phase, onActiveChange]);
  useEffect(() => { setFeedbackPrefs(feedback); }, [feedback]);

  function changePhase(next: Phase) { phaseRef.current = next; setPhase(next); }
  function activeElapsed() {
    return Math.min(QUICK_DURATION_MS, elapsed.current + (clockStarted.current === null ? 0 : Math.max(0, performance.now() - clockStarted.current)));
  }
  function stopClock() {
    elapsed.current = activeElapsed(); clockStarted.current = null;
    setRemaining(QUICK_DURATION_MS - elapsed.current);
    return elapsed.current;
  }

  function finish(endReason: QuickSessionResult['endReason']) {
    if (finished.current || !['question', 'feedback', 'paused'].includes(phaseRef.current)) return;
    finished.current = true;
    const used = stopClock();
    const nextResult = createQuickResult({ seed: seedRef.current, mode: runModeRef.current,
      startedAt: startedAt.current, endedAt: new Date().toISOString(),
      elapsedMs: endReason === 'timer' ? QUICK_DURATION_MS : used, endReason,
      interrupted: interrupted.current, answers: answersRef.current });
    nextResult.localDate = progressDateKey(nextResult.endedAt, progress.timeZone);
    const best = summarizeQuickAnswers(nextResult.answers).xp > historyRef.current.bestXp;
    if (endReason === 'timer' || endReason === 'question-limit') playCue(best ? 'best' : 'finish');
    setPersonalBest(best);
    saveQuick(nextResult); setResult(nextResult);
    feedbackDeadline.current = null; changePhase('done');
  }

  function start(nextMode = mode) {
    if (!loaded || ['question', 'feedback', 'paused'].includes(phaseRef.current)) return;
    const seed = crypto.getRandomValues(new Uint32Array(1))[0];
    const nextQuestions = createQuickQuestions(seed, nextMode);
    seedRef.current = seed; runModeRef.current = nextMode; startedAt.current = new Date().toISOString();
    questionsRef.current = nextQuestions; indexRef.current = 0; answersRef.current = [];
    elapsed.current = 0; clockStarted.current = null; answered.current = false; finished.current = false;
    interrupted.current = false; feedbackDeadline.current = null; feedbackWait.current = QUICK_CORRECT_BEAT_MS; feedbackHeld.current = false;
    setMode(nextMode); setQuestions(nextQuestions); setIndex(0); setAnswers([]); setResult(null); setPersonalBest(false);
    setRemaining(QUICK_DURATION_MS); setNumericGuess(''); setInputMessage(''); setHeld(false); changePhase('question');
    shownAt.current = performance.now();
    // The run fills the screen on a phone, so it starts from the top of the page.
    window.scrollTo(0, 0);
    unlockAudio(); playCue('deal');
  }

  // The installed app opens on `?play=1` and deals the first hand without a tap.
  useEffect(() => {
    if (!loaded || launched.current) return;
    launched.current = true;
    const launchMode = quickLaunchMode(window.location.search, historyRef.current);
    if (launchMode) start(launchMode); else setMode(lastQuickMode(historyRef.current));
    // Runs once, when saved progress is first available.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loaded]);

  function nextQuestion() {
    if (phaseRef.current !== 'feedback') return;
    if (elapsed.current >= QUICK_DURATION_MS) { finish('timer'); return; }
    const next = indexRef.current + 1;
    if (next >= questionsRef.current.length) { finish('question-limit'); return; }
    indexRef.current = next; answered.current = false; feedbackDeadline.current = null;
    feedbackHeld.current = false;
    setIndex(next); setNumericGuess(''); setInputMessage(''); setHeld(false); changePhase('question');
    shownAt.current = performance.now();
    playCue('deal');
  }

  function submit(value: number | Action, renderedIndex: number) {
    if (phaseRef.current !== 'question' || renderedIndex !== indexRef.current || answered.current || finished.current) return;
    // The next hand appears where the last answer was tapped; a stray second tap must not answer it.
    if (performance.now() - shownAt.current < QUICK_MIN_ANSWER_MS) return;
    const used = activeElapsed();
    if (used >= QUICK_DURATION_MS) { finish('timer'); return; }
    let next: QuickAnswer[];
    try { next = recordQuickAnswer(questionsRef.current, answersRef.current, indexRef.current, value, used); }
    catch { setInputMessage('Choose one of the available answers, or enter a signed whole count.'); return; }
    answered.current = true;
    elapsed.current = used; clockStarted.current = null; setRemaining(QUICK_DURATION_MS - used);
    const graded = next[next.length - 1];
    playCue(graded.correct ? 'correct' : 'wrong', graded.combo);
    answersRef.current = next; setAnswers(next); setInputMessage(''); setHeld(false); feedbackHeld.current = false;
    feedbackWait.current = graded.correct ? QUICK_CORRECT_BEAT_MS : QUICK_MISS_BEAT_MS;
    feedbackDeadline.current = null; changePhase('feedback');
  }

  function pause() {
    const current = phaseRef.current;
    if (current !== 'question' && current !== 'feedback') return;
    pausedPhase.current = current; interrupted.current = true;
    if (current === 'question' && stopClock() >= QUICK_DURATION_MS) { finish('timer'); return; }
    if (current === 'feedback' && feedbackDeadline.current !== null) {
      feedbackWait.current = Math.max(0, feedbackDeadline.current - performance.now());
      feedbackDeadline.current = null;
    }
    changePhase('paused');
  }
  pauseHandler.current = pause;

  useEffect(() => {
    const onVisibility = () => { if (document.hidden) pauseHandler.current(); };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, []);

  useEffect(() => {
    if (phase !== 'question') return;
    if (document.hidden) { pauseHandler.current(); return; }
    clockStarted.current = performance.now();
    const timer = window.setInterval(() => {
      if (document.hidden) { pauseHandler.current(); return; }
      if (phaseRef.current !== 'question') return;
      const used = activeElapsed();
      setRemaining(QUICK_DURATION_MS - used);
      if (used >= QUICK_DURATION_MS) finish('timer');
    }, 100);
    return () => window.clearInterval(timer);
    // Clock and completion read synchronous refs so interval ticks cannot use stale answers.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, index]);

  useEffect(() => {
    if (phase !== 'feedback' || held) return;
    feedbackDeadline.current = performance.now() + feedbackWait.current;
    const timer = window.setTimeout(() => {
      if (document.hidden) { pauseHandler.current(); return; }
      if (phaseRef.current === 'feedback' && !feedbackHeld.current) nextQuestion();
    }, feedbackWait.current);
    return () => window.clearTimeout(timer);
    // The feedback timeout advances only the question whose feedback is currently visible.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, index, held]);

  const question = questions[index];
  useEffect(() => {
    if (phase !== 'question' || !question) return;
    const keydown = (event: KeyboardEvent) => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.repeat) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      if (question.kind === 'strategy') {
        const action = (Object.keys(SHORTCUTS) as Action[]).find(value => SHORTCUTS[value].toLowerCase() === event.key.toLowerCase());
        if (action && question.choices.includes(action)) { event.preventDefault(); submit(action, question.index); }
      } else if (/^[0-9+-]$/.test(event.key)) {
        event.preventDefault(); setNumericGuess(previous => (previous + event.key).slice(0, 5));
      } else if (event.key === 'Backspace') { event.preventDefault(); setNumericGuess(previous => previous.slice(0, -1)); }
      else if (event.key === 'Enter' && question.kind === 'counting') {
        const value = parseCount(numericGuess);
        if (value !== null) { event.preventDefault(); submit(value, question.index); }
      }
    };
    document.addEventListener('keydown', keydown);
    return () => document.removeEventListener('keydown', keydown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, question, numericGuess]);

  const stats = quickHistoryStats(history, today || progressDateKey(new Date(), progress.timeZone));
  const todayComplete = history.activityDays.includes(today);
  const score = summarizeQuickAnswers(answers);
  const lastAnswer = answers[answers.length - 1];
  const skillScores = (['counting', 'strategy'] as const).map(kind => {
    const entries = answers.filter(answer => questions[answer.index]?.kind === kind);
    return { kind, attempted: entries.length, correct: entries.filter(answer => answer.correct).length };
  });
  const weak = [...skillScores].filter(skill => skill.attempted > 0)
    .sort((a, b) => a.correct / a.attempted - b.correct / b.attempted)[0];
  const improvement: Destination = weak?.kind === 'counting' ? 'train' : weak?.kind === 'strategy' ? 'strategy' : 'table';
  const misses = phase === 'done' ? quickMisses(questions, answers) : [];
  const seconds = Math.ceil(remaining / 1000);
  const showing = phase === 'feedback' && lastAnswer ? lastAnswer : null;
  const toggles = <div className="quick-toggles" role="group" aria-label="Sound and touch feedback">
    <button className="quick-toggle" aria-pressed={feedback.sound} onClick={() => { if (!feedback.sound) unlockAudio(); setFeedback(value => ({ ...value, sound: !value.sound })); }}>Sound <strong>{feedback.sound ? 'on' : 'off'}</strong></button>
    <button className="quick-toggle haptics-toggle" aria-pressed={feedback.haptics} onClick={() => setFeedback(value => ({ ...value, haptics: !value.haptics }))}>Haptics <strong>{feedback.haptics ? 'on' : 'off'}</strong></button>
  </div>;

  return <section className={`quick-play quick-phase-${phase}`} aria-label="Quick practice">
    {phase === 'idle' ? <>
      <div className="quick-hero">
        <div className="quick-hero-copy"><span className="eyebrow"><span className="live-dot" /> The daily deal</span><h1>Make your next<br />minute <em>count.</em></h1>
          <p>A sharper mind. A steadier hand.<br />Your next little win starts here.</p>
          <button className="primary-button quick-start" disabled={!loaded} onClick={() => start()}><span>{loaded ? 'Play 60 seconds' : 'Loading…'}</span><GameIcon name="arrow" /></button>
          <span className="hero-session-note"><GameIcon name="clock" /> {LANES.find(lane => lane.mode === mode)?.title} · one minute of focus</span>
        </div>
        <div className="hero-card-scene" aria-hidden="true"><span className="hero-orbit orbit-one" /><span className="hero-orbit orbit-two" /><span className="hero-spark spark-one">✦</span><span className="hero-spark spark-two">✧</span>
          <div className="hero-fan-card fan-back"><PlayingCard card={null} size="lg" /></div>
          <div className="hero-fan-card fan-middle"><PlayingCard card={{value:'K',suit:'♥',id:'hero-king'}} size="lg" /></div>
          <div className="hero-fan-card fan-front"><PlayingCard card={{value:'A',suit:'♠',id:'hero-ace'}} size="lg" /></div>
          <div className="hero-chip"><span>HI</span><span>LO</span></div><span className="hero-table-label">A LITTLE PRACTICE. EVERY DAY.</span>
        </div>
      </div>
      <div className="quick-stats"><div><span className="stat-emblem amber"><GameIcon name="flame" /></span><div><strong>{stats.streak}<small> {stats.streak === 1 ? 'day' : 'days'}</small></strong><span>Practice streak</span></div></div>
        <div><span className="stat-emblem mint"><GameIcon name="trophy" /></span><div><strong>{stats.bestXp}<small> XP</small></strong><span>Personal best · all lanes</span></div></div>
        <div><span className="stat-emblem lilac"><GameIcon name={todayComplete ? 'check' : 'target'} /></span><div><strong>{todayComplete ? 'Complete' : 'Your turn'}</strong><span>Today’s practice</span></div></div></div>
      <div className="lane-heading"><span className="eyebrow">Find your flow</span><span>Choose a lane, then press play</span></div>
      <div className="quick-lanes" role="group" aria-label="Practice lane">{LANES.map(lane => <button key={lane.mode}
        className={`quick-lane lane-${lane.mode} ${mode === lane.mode ? 'active' : ''}`} aria-pressed={mode === lane.mode} onClick={() => setMode(lane.mode)}>
        <span className="lane-emblem"><GameIcon name={lane.mode === 'counting' ? 'cards' : lane.mode === 'strategy' ? 'target' : 'spark'} /></span><div><strong>{lane.title}</strong><span>{lane.description}</span></div><span className="lane-check"><GameIcon name="check" /></span></button>)}</div>
      <div className="quick-settings">{toggles}<InstallHint /></div>
      <details className="quick-how"><summary>How the round works</summary><p className="quick-help">60 seconds of answering time. Feedback and pauses don’t use your clock. Correct first answers earn XP. A miss shows the right answer for a moment, then the next hand is dealt; every miss is listed with its explanation when the round ends.</p>
        {mode === 'mixed' && <p className="quick-help">Mixed alternates separate drills. Only Count cards change your running count. The full table combines every exposed card with playing decisions.</p>}</details>
      <div className="quick-training-links"><span>Go deeper</span><button className="text-button" onClick={() => onOpenTraining('train')}>Guided counting</button>
        <button className="text-button" onClick={() => onOpenTraining('table')}>Full table</button><button className="text-button" onClick={() => onOpenTraining('strategy')}>Strategy practice</button></div>
    </> : phase === 'done' && result ? <div className="quick-results">
      <div className="result-medallion" aria-hidden="true"><GameIcon name={personalBest ? 'trophy' : 'spark'} /></div>
      <span className="eyebrow">{result.endReason === 'timer' ? 'Round complete' : result.endReason === 'question-limit' ? '200 decisions completed' : 'Round ended early'}</span>
      <h2>+{score.xp} <span>practice XP</span></h2>
      {personalBest && <p className="quick-personal-best">New best practice XP · all lanes</p>}
      <p>{score.correct} of {score.attempts} first answers correct · best combo {score.bestCombo}</p>
      <div className="quick-skill-scores">{skillScores.filter(skill => skill.attempted).map(skill => <div key={skill.kind}>
        <strong>{skill.correct}/{skill.attempted}</strong><span>{skill.kind === 'counting' ? 'Exact counts' : 'Correct strategy plays'}</span></div>)}</div>
      {quickRunCreditsDay(result) ? <p className="quick-daily-note">Daily practice logged · {stats.streak}-day streak</p>
        : <p className="quick-help">A full round with at least five answers counts toward your daily habit.</p>}
      {misses.length > 0 && <div className="quick-misses"><h3>{misses.length === 1 ? '1 miss to review' : `${misses.length} misses to review`}</h3>
        <ol>{misses.map(({ question: missed, answer }) => <li key={missed.id}>
          {missed.kind === 'counting' ? <>
            <div className="miss-cards">{missed.cards.map(card => <PlayingCard key={card.id} card={card} size="sm" />)}</div>
            <div className="miss-copy"><strong>Count was {signed(missed.target)}</strong><span>You answered {signed(answer.value as number)}</span>
              <p>{signed(missed.countBefore)} + ({signed(missed.target - missed.countBefore)}) = {signed(missed.target)}</p></div>
          </> : <>
            <div className="miss-cards"><PlayingCard card={missed.situation.dealer} size="sm" /><span className="miss-versus">vs</span>{missed.situation.player.map(card => <PlayingCard key={card.id} card={card} size="sm" />)}</div>
            <div className="miss-copy"><strong>{formatAction(missed.target)}</strong><span>You chose {formatAction(answer.value as Action)} · {describeSituation(missed.situation)}</span>
              <p>{explainStrategyCase(missed.situation)}</p></div>
          </>}
        </li>)}</ol></div>}
      <p className="coach-note">{score.attempts === 0 ? 'No answers yet. Take a fresh round when you have a minute.'
        : weak && weak.correct < weak.attempted ? weak.kind === 'counting'
          ? 'Next focus: count each pair carefully and carry your corrected total forward.'
          : 'Next focus: slow down on strategy. Use the hand category and dealer upcard.'
        : 'Your first answers were accurate. Try the full table to combine counting and decisions.'}</p>
      <button className="text-button" onClick={() => onOpenTraining(improvement)}>{improvement === 'train' ? 'Practice counting with a coach' : improvement === 'strategy' ? 'Review strategy' : 'Try a full table session'} →</button>
      <p className="fine-print">XP and streaks track practice, not mastery. This round gave feedback after each answer.</p>
      <div className="button-row quick-again"><button className="primary-button" onClick={() => start(runModeRef.current)}>Play again →</button>
        <button className="quiet-button" onClick={() => changePhase('idle')}>Change lane</button></div>
    </div> : <div className={`quick-session ${showing?.correct ? 'answer-success' : ''} ${showing && !showing.correct ? 'answer-miss' : ''} ${seconds <= 10 ? 'clock-low' : ''}`}>
      <div className="quick-hud">
        <div className="quick-clock"><span className="eyebrow">{LANES.find(lane => lane.mode === runModeRef.current)?.title} · quick practice</span>
          <h2 aria-label={`${seconds} seconds of answering time left`}><span className="quick-seconds">{seconds}</span><span className="meta"><span className="meta-unit">s</span><span className="meta-long"> seconds of answering time</span></span></h2></div>
        <div className="quick-live-stats"><span><GameIcon name="spark" /><strong key={`xp-${answers.length}`}>{score.xp}</strong><small>XP</small></span><span className={lastAnswer?.combo ? 'quick-combo' : ''}><GameIcon name="flame" /><strong key={`combo-${answers.length}`}>{lastAnswer?.combo ?? 0}</strong><small>combo</small></span>
          <span><GameIcon name="target" /><strong>{score.correct}<small>/{score.attempts}</small></strong><small>correct</small></span></div>
        <button className="quiet-button pause-button" disabled={phase === 'paused'} onClick={pause} aria-label="Pause round"><GameIcon name="pause" /><span>Pause</span></button>
      </div>
      <div className="quick-timer-track" role="progressbar" aria-label="Answering time remaining" aria-valuemin={0} aria-valuemax={60} aria-valuenow={seconds}>
        <div className="quick-timer-fill" style={{ width: `${remaining / QUICK_DURATION_MS * 100}%` }} /></div>
      {phase === 'paused' ? <div className="quick-pause"><span className="eyebrow">Cards covered · clock stopped</span><h2>Take your time.</h2>
        <p>Your place is held on this page. Resume when you’re ready.</p><button className="primary-button" onClick={() => { if (!document.hidden) changePhase(pausedPhase.current); }}>Resume round →</button>
        <button className="quiet-button" onClick={() => finish('interrupted')}>End this round</button>{toggles}</div>
        : question && <>
          <div className={`quick-question question-${question.kind}`} key={question.id}>
            {question.kind === 'counting' ? <><div className="quick-challenge-header"><span className="eyebrow">Count</span><h3>What’s the new running count?</h3>
              <p>{questions.slice(0, index).some(item => item.kind === 'counting') ? 'Carry your count forward from the last pair.' : <>Start from <strong>{signed(question.countBefore)}</strong></>}</p></div>
              <div className="quick-cards">{question.cards.map(card => <PlayingCard key={card.id} card={card} size="lg" dealt />)}</div></>
              : <><div className="quick-challenge-header"><span className="eyebrow">Basic strategy</span><h3>What’s your play?</h3></div>
                <div className="quick-table"><div><span className="meta">Dealer shows</span><div className="quick-cards"><PlayingCard card={question.situation.dealer} size="lg" dealt /></div></div>
                  <div><span className="meta">Your hand</span><div className="quick-cards">{question.situation.player.map(card => <PlayingCard key={card.id} card={card} size="lg" dealt />)}</div></div></div>
                <p className="quick-rule">6 decks · H17 · DAS · late surrender · dealer checked for blackjack</p>
                {runModeRef.current === 'mixed' && <p className="quick-help">These cards don’t change your count.</p>}</>}
          </div>
          <div className={`quick-feedback ${showing ? showing.correct ? 'is-correct' : 'is-wrong' : 'is-idle'} ${held ? 'is-held' : ''}`} role="status">
            {showing && <><div className="feedback-line"><span className="feedback-symbol" aria-hidden="true"><GameIcon name={showing.correct ? 'check' : 'target'} /></span>
              <strong>{showing.correct ? `+${showing.xp} XP` : question.kind === 'counting' ? `Count is ${signed(question.target)}` : `Play is ${formatAction(question.target)}`}</strong>
              <span className="feedback-detail">{showing.correct ? showing.combo >= 3 ? `combo ${showing.combo}` : ''
                : question.kind === 'counting' ? `${signed(question.countBefore)} + (${signed(question.cards.reduce((sum, card) => sum + getCardValue(card), 0))})` : describeSituation(question.situation)}</span>
              {!showing.correct && (held ? <button className="quiet-button" onClick={nextQuestion}>Next →</button>
                : <button className="quiet-button" onClick={() => { feedbackHeld.current = true; setHeld(true); feedbackDeadline.current = null; }}>Hold</button>)}</div>
              {held && <p>{question.kind === 'counting' ? `Carry ${signed(question.target)} forward.` : explainStrategyCase(question.situation)} Clock stopped.</p>}</>}
            {phase === 'question' && question.kind === 'counting' && numericGuess && <div className="feedback-line typed-count"><strong>{numericGuess}</strong><span className="feedback-detail">Enter ↵ to answer</span></div>}
          </div>
          <div className={`quick-options ${question.kind === 'strategy' ? 'strategy-options' : 'count-options'}`}>
            {question.kind === 'strategy' ? QUICK_ACTION_SLOTS.map(action => {
              const legal = question.choices.includes(action);
              return <button key={action} className={`quick-option slot-${action} ${!legal ? 'is-unavailable' : ''} ${phase === 'feedback' && action === question.target ? 'is-correct' : ''} ${phase === 'feedback' && lastAnswer?.value === action && !lastAnswer.correct ? 'is-wrong' : ''}`}
                disabled={phase !== 'question' || !legal} onClick={() => submit(action, question.index)}>{formatAction(action)} <kbd className="quick-key">{SHORTCUTS[action]}</kbd></button>;
            }) : question.choices.map(value => <button key={value} className={`quick-option ${phase === 'feedback' && value === question.target ? 'is-correct' : ''} ${phase === 'feedback' && lastAnswer?.value === value && !lastAnswer.correct ? 'is-wrong' : ''}`}
              disabled={phase !== 'question'} onClick={() => submit(value, question.index)}>{signed(value)}</button>)}
          </div>
          <div className="quick-input-slot">{phase === 'question' && question.kind === 'counting' && <form className="quick-count-form" onSubmit={event => {
            event.preventDefault(); const value = parseCount(numericGuess); if (value !== null) submit(value, question.index);
          }}><label htmlFor="quick-count-input">Or type a count</label><input id="quick-count-input" value={numericGuess} onChange={event => setNumericGuess(event.target.value)}
            inputMode="text" autoComplete="off" maxLength={5} placeholder="±0" aria-label="Type a signed running count" />
            <button type="submit" className="quiet-button" disabled={parseCount(numericGuess) === null}>Enter ↵</button></form>}</div>
          {inputMessage && <p role="status">{inputMessage}</p>}
        </>}
      {phase !== 'paused' && <div className="session-footer"><span>{phase === 'feedback' ? 'Clock paused for feedback' : 'Only your first answer scores'}</span><button className="text-button" onClick={() => finish('ended')}>End round</button></div>}
    </div>}
    {phase === 'idle' && <p className="fine-print" title={STRATEGY_PROFILE}>Strategy follows the six-deck H17, DAS, late-surrender profile. Count questions are pair practice.</p>}
  </section>;
}
