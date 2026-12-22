import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ArrowUp, ArrowUpRight, ChevronLeft, ChevronRight, LoaderCircle, RotateCcw, Shuffle } from "lucide-react";
import { runJob, type Intent, type MixStarters, type PlaylistResult, type Status, type Track } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { CompareMixes } from "./CompareMixes";
import { WelcomeMix } from "./WelcomeMix";
import { ErrorNote, Progress, SkeletonRows, pct, type JobProgress } from "./ui";

const IDEAS = [
  ["dusk", "Dreamy R&B for a sunset walk, Frank Ocean and SZA vibes"],
  ["dance", "Melodic house like jigitz, starting slow and building up"],
  ["jazz", "Instrumental jazz for cooking dinner on a rainy night"],
  ["soul", "Slow jams with warm bass, like Brent Faiyaz and Summer Walker"],
  ["indie", "Dream pop for a long train ride, like Beach House"],
];

// Each one shows something different Remi understands.
const ASKS = [
  "80s songs with a killer sax solo",
  "Songs about leaving a small town",
  "Like Phoebe Bridgers, but happier",
  "Two hours of gym rap, nothing explicit",
  "Something like the Guardians of the Galaxy soundtrack",
  "Jazz with no vocals that starts slow and builds up",
];

const MOODS = [
  ["drive", "After Hours", "Late night drive", "Don Toliver and Drake vibes, late night drive"],
  ["stage", "Live Wire", "Indie rock", "energetic indie rock, live show vibes"],
  ["haze", "Soft Focus", "Mellow R&B", "rainy sunday, mellow rnb"],
  ["run", "Full Pace", "Workout rap", "gym bangers, high energy rap"],
  ["summer", "Day Off", "Sunny indie pop", "summer indie pop, new artists like Dominic Fike"],
  ["club", "Back Room", "Deep house", "late night deep house and electronic dance"],
];

function MoodShelf({ generate }: { generate: (prompt: string) => void }) {
  const rail = useRef<HTMLDivElement>(null);
  const [ends, setEnds] = useState({ start: true, end: false });
  useEffect(() => {
    const el = rail.current!;
    const update = () => setEnds({ start: el.scrollLeft < 2, end: el.scrollLeft + el.clientWidth >= el.scrollWidth - 2 });
    const observer = new ResizeObserver(update);
    observer.observe(el);
    el.addEventListener("scroll", update);
    return () => { observer.disconnect(); el.removeEventListener("scroll", update); };
  }, []);
  function move(direction: number) {
    const el = rail.current!;
    el.scrollBy({ left: direction * el.clientWidth * 0.8 });
  }
  return <section aria-labelledby="moods-title" className="moods">
    <div className="moods__head">
      <h2 id="moods-title">Start with a mood</h2>
      <button aria-label="Previous moods" disabled={ends.start} onClick={() => move(-1)}><ChevronLeft size={18} /></button>
      <button aria-label="More moods" disabled={ends.end} onClick={() => move(1)}><ChevronRight size={18} /></button>
    </div>
    <div className="moods__rail" ref={rail}>
      {MOODS.map(([image, title, sub, prompt], i) => (
        <button className="mood" key={image} onClick={() => generate(prompt)}
          aria-label={`Create ${title}: ${prompt}`} title={prompt} data-testid={`chip-example-${i}`}>
          <span className="mood__art"><img alt="" src={`/art/${image}.webp`} />
            <span><ArrowUpRight size={18} /></span>
          </span>
          <strong>{title}</strong>
          <span>{sub}</span>
        </button>
      ))}
    </div>
  </section>;
}

export interface CreateState {
  starters?: MixStarters;
  mixStarters?: MixStarters;
  needsMatch?: boolean;
  job: JobProgress | null;
  error: string | null;
  playlistId?: string;
  prompt: string;
  length: number | null; // null = let the prompt decide
  discovery: number | null;
  intent: Intent | null;
  tracks: Track[] | null;
  title: string;
}

export const emptyCreate: CreateState = {
  job: null,
  error: null,
  prompt: "",
  length: null,
  discovery: null,
  intent: null,
  tracks: null,
  title: "",
};

function titleFor(prompt: string, intent: Intent): string {
  if (intent.title) return intent.title;
  const p = prompt.replace(/\s+/g, " ").trim();
  const t = p.length > 48 ? p.slice(0, 46).trimEnd() + "\u2026" : p;
  return t.charAt(0).toUpperCase() + t.slice(1);
}

export function discoveryWord(d: number) {
  if (d === 0) return "Familiar only";
  if (d === 1) return "New only";
  if (d <= 0.25) return "Mostly familiar";
  if (d < 0.45) return "Lean familiar";
  if (d <= 0.55) return "Balanced";
  if (d < 0.75) return "Lean new";
  return "Mostly new";
}

export function IntentChips({ intent, guest }: { intent: Intent; guest?: boolean }) {
  const chip = (label: string, value: string, kind: string) => (
    <span className={`ichip ichip--${kind}`} key={`${label}-${value}`}>
      <span className="ichip__k">{label}</span>
      <span>{value}</span>
    </span>
  );
  if (intent.heard) return (
    <div className="intent" data-testid="intent-chips" aria-label="How your prompt was understood">
      <span className="intent__label">Heard</span>
      {intent.heard.map(({ label, value, kind }) => chip(label, value, kind))}
      {chip("Length", `${intent.length} songs`, "meta")}
      {!guest && chip("Discovery", `${discoveryWord(intent.discovery)} \u00b7 ${pct(intent.discovery)}`, "meta")}
    </div>
  );
  return (
    <div className="intent" data-testid="intent-chips" aria-label="How your prompt was understood">
      <span className="intent__label">Heard</span>
      {intent.reference_tracks?.map(t => chip("Song", `${t.name} by ${t.artist}`, "seed"))}
      {intent.seed_artists.map((a) => chip("Seed", a, "seed"))}
      {intent.moods.map((m) => chip("Mood", m, "mood"))}
      {intent.genres.map((g) => chip("Genre", g, "genre"))}
      {intent.energy && chip("Energy", intent.energy, "energy")}
      {chip("Length", `${intent.length} songs`, "meta")}
      {!guest && chip("Discovery", `${discoveryWord(intent.discovery)} \u00b7 ${pct(intent.discovery)}`, "meta")}
      {intent.exclude_artists.map((a) => chip("Skip", a, "skip"))}
    </div>
  );
}

function useNarrow(query = "(max-width: 600px)") {
  const [narrow, setNarrow] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const mq = window.matchMedia(query);
    const on = () => setNarrow(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [query]);
  return narrow;
}

type SetCreate = (fn: (s: CreateState) => CreateState) => void;

export async function generateMix(draft: CreateState, setState: SetCreate, guest: boolean) {
  const { prompt, starters, length, discovery } = draft;
  if (!prompt.trim() || draft.job) return;
  // Keep the generated mix's picks and direction independent of later composer edits.
  setState(() => ({ ...draft, mixStarters: starters,
    intent: null, tracks: null, playlistId: undefined, error: null, needsMatch: false,
    job: { progress: 0, message: "Queued" } }));
  try {
    const res = await runJob<PlaylistResult>(
      "/api/playlist",
      { prompt, length, discovery: guest ? 1 : discovery, ...starters },
      ({ progress, message, meta }) =>
        setState(s => ({ ...s, job: { progress, message }, intent: s.intent ?? meta.intent ?? null,
          needsMatch: !!meta.needs_match })),
    );
    const intent = res.intent!;
    setState(s => ({ ...s, job: null, intent, playlistId: res.playlist_id, tracks: res.tracks, title: titleFor(prompt, intent) }));
  } catch (e) {
    setState(s => ({ ...s, job: null, error: s.prompt === prompt ? (e as Error).message : null }));
  }
}

export function Create({
  state,
  setState,
  onFind,
  status,
  onLogin,
  welcome, onDismiss, onFirstSync, cooldown, checking,
}: {
  state: CreateState;
  setState: SetCreate;
  onFind: (prompt: string) => void;
  status: Status | null;
  onLogin: () => void;
  welcome: boolean;
  onDismiss: () => void;
  onFirstSync: () => void;
  cooldown: string | null;
  checking: boolean;
}) {
  const { job, error } = state;
  const input = useRef<HTMLTextAreaElement>(null);

  const narrow = useNarrow();
  const [idea, setIdea] = useState(-1);
  const [draft, setDraft] = useState("");
  // Grow the prompt box with its content so long prompts never scroll inside it.
  useLayoutEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [state.prompt, narrow]);

  const set = (patch: Partial<CreateState>) => setState((s) => ({ ...s, ...patch }));

  function generate(prompt?: string, starters?: MixStarters) {
    const draft = prompt === undefined ? state : { ...state, prompt, starters };
    return generateMix(draft, setState, !!status?.guest);
  }

  const discovery = status?.guest ? 1 : state.discovery ?? state.intent?.discovery ?? 0.5;
  const length = state.length ?? state.intent?.length ?? 25;

  if (welcome && !job && !state.tracks) {
    return <WelcomeMix onSync={onFirstSync} onSkip={onDismiss} cooldown={cooldown} checking={checking}
      onMix={artists => {
        onDismiss();
        void generate(artists.join(" and ") + " vibes", { starter_artists: artists });
      }} />;
  }

  return (
    <div className={`view studio${job || state.tracks ? " studio--compact" : ""}`}>
      <section className="compose" aria-labelledby="compose-h">
        <h1 id="compose-h" className="view__title">
          What do you <br />want to hear?
        </h1>
        <button className="sleeve" type="button" aria-label="Suggest a playlist prompt"
          onClick={() => {
            const next = idea < 0 ? 0 : (idea + 1 + Math.floor(Math.random() * (IDEAS.length - 1))) % IDEAS.length;
            if (state.prompt !== IDEAS[idea]?.[1]) setDraft(state.prompt);
            setIdea(next);
            set({ prompt: IDEAS[next][1], starters: undefined, error: null });
            input.current?.focus();
          }}>
          <img key={idea} alt="" src={`/art/${IDEAS[Math.max(0, idea)][0]}.webp`} />
          <span><Shuffle size={16} /> Surprise me</span>
        </button>
        {draft && state.prompt === IDEAS[idea]?.[1] && <button className="restore-draft" type="button"
          onClick={() => { set({ prompt: draft, starters: undefined, error: null }); setDraft(""); input.current?.focus(); }}>
          <RotateCcw size={14} /> Restore my prompt
        </button>}
        <div className="composer">
        <form
          className="prompt"
          onSubmit={(e) => {
            e.preventDefault();
            generate();
          }}
        >
          <label htmlFor="prompt" className="sr-only">
            Describe a playlist
          </label>
          <textarea
            id="prompt"
            ref={input}
            rows={1}
            value={state.prompt}
            placeholder={narrow ? "Describe a playlist…" : "Describe a playlist, an artist, or a feeling…"}
            onChange={(e) => set({ prompt: e.target.value, starters: undefined, error: null })}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                generate();
              }
            }}
            maxLength={500}
            data-testid="input-prompt"
          />
          <button
            type="submit"
            className="prompt__go"
            disabled={!state.prompt.trim() || !!job}
            aria-label="Generate playlist"
            data-testid="button-generate"
          >
            {job ? <LoaderCircle size={20} className="spin" /> : <ArrowUp size={20} />}
          </button>
        </form>
        <div className="controls">
          {!status?.guest && <div className="control control--discovery">
            <div className="control__label">
              <label htmlFor="discovery">Discovery</label>
              <span className="control__value">
                {pct(discovery)} new
              </span>
            </div>
            <input
              id="discovery"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={discovery}
              onChange={(e) => set({ discovery: Number(e.target.value) })}
              className="range"
              style={{ ["--fill" as string]: `${discovery * 100}%` }}
              data-testid="slider-discovery"
            />
          </div>}
          <div className="control control--length">
            <div className="control__label">
              <label htmlFor="length">Songs</label>
            </div>
            <div className="stepper">
              <button
                type="button"
                className="icon-btn"
                onClick={() => set({ length: Math.max(5, length - 5) })}
                aria-label="Fewer songs"
                data-testid="button-length-down"
              >
                −
              </button>
              <input
                id="length"
                type="number"
                min={5}
                max={100}
                value={length}
                onChange={(e) => set({ length: Math.max(5, Math.min(100, Number(e.target.value) || 25)) })}
                className="mono"
                data-testid="input-length"
              />
              <button
                type="button"
                className="icon-btn"
                onClick={() => set({ length: Math.min(100, length + 5) })}
                aria-label="More songs"
                data-testid="button-length-up"
              >
                +
              </button>
            </div>
          </div>
          {(state.length !== null || state.discovery !== null) && (
            <button
              className="btn btn--ghost btn--sm controls__reset"
              onClick={() => set({ length: null, discovery: null })}
              data-testid="button-reset-controls"
            >
              <RotateCcw size={14} /> Auto
            </button>
          )}
        </div>
        </div>
        {!job && !state.tracks && !state.prompt && <div className="asks" role="group" aria-label="Things to ask for">
          <span>Try</span>
          {ASKS.map(ask => <button type="button" key={ask} onClick={() => generate(ask)}>{ask}</button>)}
        </div>}
        {!job && <CompareMixes prompt={state.prompt} length={state.length}
          discovery={status?.guest ? 1 : state.discovery} starters={state.starters} />}
      </section>

      {state.intent && <IntentChips intent={state.intent} guest={status?.guest} />}

      {job && (
        <div className="working">
          <Progress label="Creating playlist" value={job.progress} message={job.message} />
          <p className="working__hint">You can switch tabs while your playlist takes shape.</p>
          <SkeletonRows n={Math.min(length, 8)} />
        </div>
      )}
      {error && <ErrorNote message={error} onRetry={() => generate()}>
        {state.needsMatch && <button className="btn btn--primary btn--sm" data-testid="find-in-search"
          onClick={() => onFind(state.prompt)}>Find in Search</button>}
      </ErrorNote>}

      {state.tracks && !job && (
        <PlaylistEditor
          key={state.playlistId}
          playlistId={state.playlistId}
          starters={state.mixStarters}
          prompt={state.intent?.raw_prompt || state.prompt}
          discovery={discovery}
          tracks={state.tracks}
          setTracks={(tracks) => setState((s) => s.tracks === state.tracks ? { ...s, tracks } : s)}
          intent={state.intent ?? undefined}
          onChanged={({ prompt, intent }) => setState(s => s.playlistId !== state.playlistId ? s : {
            // The composer shows the whole request, unless something else was typed there since.
            ...s, intent: intent ?? s.intent, prompt: s.prompt === s.intent?.raw_prompt ? prompt : s.prompt })}
          paused={cooldown}
          title={state.title}
          setTitle={(title) => set({ title })}
          description={`Remi: ${state.intent?.raw_prompt || state.prompt}`}
          status={status}
          onLogin={onLogin}
          eyebrow="Playlist"
        />
      )}

      {!state.tracks && !job && <MoodShelf generate={generate} />}
    </div>
  );
}
