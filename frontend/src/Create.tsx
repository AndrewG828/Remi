import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ArrowUp, LoaderCircle, RotateCcw } from "lucide-react";
import { runJob, type Intent, type PlaylistResult, type Status, type Track } from "./api";
import { PlaylistEditor } from "./PlaylistEditor";
import { ErrorNote, Progress, SkeletonRows, pct } from "./ui";

const EXAMPLES = [
  "Don Toliver and Drake vibes",
  "late night drive",
  "gym bangers",
  "rainy sunday, mellow rnb",
  "new artists like Dominic Fike",
  "my favorites, summer",
];

export interface CreateState {
  playlistId?: string;
  prompt: string;
  length: number | null; // null = let the prompt decide
  discovery: number | null;
  intent: Intent | null;
  tracks: Track[] | null;
  title: string;
}

export const emptyCreate: CreateState = {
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

export function IntentChips({ intent }: { intent: Intent }) {
  const chip = (label: string, value: string, kind: string) => (
    <span className={`ichip ichip--${kind}`} key={`${kind}-${value}`}>
      <span className="ichip__k">{label}</span>
      {value}
    </span>
  );
  return (
    <div className="intent" data-testid="intent-chips" aria-label="How your prompt was understood">
      <span className="intent__label">Heard</span>
      {intent.seed_artists.map((a) => chip("Seed", a, "seed"))}
      {intent.moods.map((m) => chip("Mood", m, "mood"))}
      {intent.genres.map((g) => chip("Genre", g, "genre"))}
      {intent.energy && chip("Energy", intent.energy, "energy")}
      {chip("Length", `${intent.length} songs`, "meta")}
      {chip("Discovery", `${discoveryWord(intent.discovery)} \u00b7 ${pct(intent.discovery)}`, "meta")}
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

export function Create({
  state,
  setState,
  status,
  onLogin,
}: {
  state: CreateState;
  setState: (fn: (s: CreateState) => CreateState) => void;
  status: Status | null;
  onLogin: () => void;
}) {
  const [job, setJob] = useState<{ progress: number; message: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const cancel = useRef({ cancelled: false });
  const input = useRef<HTMLTextAreaElement>(null);

  useEffect(
    () => () => {
      cancel.current.cancelled = true;
    },
    [],
  );

  const narrow = useNarrow();
  // Grow the prompt box with its content so long prompts never scroll inside it.
  useLayoutEffect(() => {
    const el = input.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [state.prompt, narrow]);

  const set = (patch: Partial<CreateState>) => setState((s) => ({ ...s, ...patch }));

  async function generate(prompt = state.prompt) {
    if (!prompt.trim() || job) return;
    setError(null);
    set({ prompt, intent: null, tracks: null });
    setJob({ progress: 0, message: "Queued" });
    cancel.current = { cancelled: false };
    try {
      const res = await runJob<PlaylistResult>(
        "/api/playlist",
        { prompt, length: state.length, discovery: state.discovery },
        (j) => {
          setJob({ progress: j.progress, message: j.message });
          const parsed = j.meta.intent;
          if (parsed) setState((s) => (s.intent ? s : { ...s, intent: parsed }));
        },
        cancel.current,
      );
      const intent = res.intent!;
      set({ intent, playlistId: res.playlist_id, tracks: res.tracks, title: titleFor(prompt, intent) });
    } catch (e) {
      if ((e as Error).message !== "cancelled") setError((e as Error).message);
    } finally {
      setJob(null);
    }
  }

  const discovery = state.discovery ?? state.intent?.discovery ?? 0.5;
  const length = state.length ?? state.intent?.length ?? 25;

  return (
    <div className="view">
      <section className="compose" aria-labelledby="compose-h">
        <h1 id="compose-h" className="view__title">
          What do you want to hear?
        </h1>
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
            rows={2}
            value={state.prompt}
            placeholder={narrow ? "Artists, a mood, a moment" : "Artists, a mood, a moment. Try “Don Toliver and Drake vibes, late night”"}
            onChange={(e) => set({ prompt: e.target.value })}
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
        <div className="chips" aria-label="Example prompts">
          {EXAMPLES.map((ex, i) => (
            <button
              key={ex}
              className="chip"
              onClick={() => generate(ex)}
              disabled={!!job}
              data-testid={`chip-example-${i}`}
            >
              {ex}
            </button>
          ))}
        </div>
        <div className="controls">
          <div className="control control--discovery">
            <div className="control__label">
              <label htmlFor="discovery">Discovery</label>
              <span className="control__value">
                {state.discovery === null ? "Auto \u00b7 " : ""}
                {discoveryWord(discovery)} · {pct(discovery)} new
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
            <div className="control__ends">
              <span>Familiar only</span>
              <span>New only</span>
            </div>
          </div>
          <div className="control control--length">
            <div className="control__label">
              <label htmlFor="length">Length</label>
              <span className="control__value">{state.length === null ? "Auto" : "Custom"}</span>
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
              <span className="stepper__unit">songs</span>
            </div>
          </div>
          {(state.length !== null || state.discovery !== null) && (
            <button
              className="btn btn--ghost btn--sm controls__reset"
              onClick={() => set({ length: null, discovery: null })}
              data-testid="button-reset-controls"
            >
              <RotateCcw size={14} /> Let the prompt decide
            </button>
          )}
        </div>
      </section>

      {state.intent && <IntentChips intent={state.intent} />}

      {job && (
        <div className="working">
          <Progress value={job.progress} message={job.message} />
          <p className="working__hint">First runs for new artists take longer while the catalog cache fills.</p>
          <SkeletonRows n={7} />
        </div>
      )}
      {error && <ErrorNote message={error} onRetry={() => generate()} />}

      {state.tracks && !job && (
        <PlaylistEditor
          key={state.playlistId}
          playlistId={state.playlistId}
          tracks={state.tracks}
          setTracks={(tracks) => set({ tracks })}
          title={state.title}
          setTitle={(title) => set({ title })}
          description={`The Music: ${state.intent?.raw_prompt || state.prompt}`}
          status={status}
          onLogin={onLogin}
          eyebrow="Playlist"
        />
      )}

      {!state.tracks && !job && !error && (
        <div className="hint-empty">
          <p>
            Name a few artists for the core sound, add a mood or a moment for the vibe, and use Discovery to choose
            between songs you already love and ones you haven't heard yet.
          </p>
        </div>
      )}
    </div>
  );
}
