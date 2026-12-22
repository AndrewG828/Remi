import { createContext, useCallback, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown, ChevronUp, ListMusic, Pause, Play, RotateCcw, SkipForward, X } from "lucide-react";
import { previewSrc, type Track } from "./api";
import { Cover } from "./ui";

import "./player.css";

function clock(seconds: number) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

interface PlayerState {
  current: Track | null;
  playing: boolean;
  /** Toggle a track; `queue` lets playback continue through a list. */
  toggle: (t: Track, queue?: Track[]) => void;
  enqueue: (t: Track, next?: boolean) => void;
  isCurrent: (t: Track) => boolean;
}

const Ctx = createContext<PlayerState>({
  current: null,
  playing: false,
  toggle: () => {},
  enqueue: () => {},
  isCurrent: () => false,
});

export const usePlayer = () => useContext(Ctx);

function playable(t: Track) {
  return t.has_preview && !!previewSrc(t);
}

function Upcoming({ queue, jump, update }: {
  queue: Track[];
  jump: (index: number) => void;
  update: (queue: Track[]) => void;
}) {
  function move(index: number, to: number) {
    const result = [...queue];
    result.splice(to, 0, ...result.splice(index, 1));
    update(result);
  }

  if (!queue.length) return (
    <div className="preview-empty" role="status">
      <ListMusic size={32} />
      <strong>Nothing up next</strong>
      <span>Add a preview from a playlist or search.</span>
    </div>
  );

  return (
    <ol className="preview-list" aria-label="Upcoming previews">
      {queue.map((t, i) => (
        <li key={t.key}>
          <button className="preview-open" onClick={() => jump(i)} aria-label={`Play ${t.name} now`}>
            <Cover src={t.image_url} alt="" size={38} />
            <span className="preview-meta">
              <strong>{t.name}</strong>
              <span>{t.artist}</span>
            </span>
          </button>
          <button disabled={!i} aria-label={`Move ${t.name} up`} onClick={() => move(i, i - 1)}>
            <ChevronUp size={18} />
          </button>
          <button disabled={i === queue.length - 1} aria-label={`Move ${t.name} down`} onClick={() => move(i, i + 1)}>
            <ChevronDown size={18} />
          </button>
          <button aria-label={`Remove ${t.name} from queue`} onClick={() => update(queue.filter((_, j) => j !== i))}>
            <X size={16} />
          </button>
        </li>
      ))}
    </ol>
  );
}

export function PlayerProvider({ children }: { children: ReactNode }) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const [session, setSession] = useState<{ track: Track; src: string; id: number } | null>(null);
  const current = session?.track ?? null;
  const sourceKeys = useRef<string[]>([]);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(30);
  const [error, setError] = useState<string | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const [queue, setQueue] = useState<Track[]>([]);
  const [showQueue, setShowQueue] = useState(false);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(""), 2400);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const play = useCallback((el: HTMLAudioElement) => {
    el.play().catch((err) => {
      if (audio.current !== el || err.name === "AbortError") return;
      setPlaying(false);
      setError("Preview unavailable");
    });
  }, []);

  // Give every start (including retry) its own element so late media events
  // cannot update the next track. Start in the user gesture's commit.
  useLayoutEffect(() => {
    const el = audio.current;
    if (!el || !session) return;
    play(el);
    return () => el.pause();
  }, [session, play]);

  const start = useCallback((t: Track) => {
    const src = previewSrc(t);
    if (!src) return;
    setNotice("");
    setError(null);
    setPlaying(false);
    setSession((prev) => ({ track: t, src, id: (prev?.id ?? 0) + 1 }));
    setTime(0);
    setDuration(30);
  }, []);

  const enqueue = useCallback((t: Track, next = false) => {
    if (!playable(t)) return;
    if (!current) return start(t);
    setNotice(`${next ? "Up next" : "Added to end"} · ${t.name}`);
    setQueue((pending) => {
      const rest = pending.filter((track) => track.key !== t.key);
      return next ? [t, ...rest] : [...rest, t];
    });
  }, [current, start]);

  function jump(index: number) {
    if (!queue[index]) return setPlaying(false);
    setQueue(queue.slice(index + 1));
    start(queue[index]);
  }

  const toggle = useCallback(
    (t: Track, q?: Track[]) => {
      const el = audio.current;
      if (!playable(t)) return;
      const same = current?.key === t.key;
      if (same && !error && el && !el.paused) return el.pause();
      if (q) {
        const keys = q.map((track) => track.key);
        const previous = sourceKeys.current;
        if (!same || keys.length !== previous.length || keys.some((key, i) => key !== previous[i])) {
          sourceKeys.current = keys;
          const remaining = q.slice(keys.indexOf(t.key) + 1).filter((track) => track.key !== t.key && playable(track));
          setQueue([...new Map(remaining.map((track) => [track.key, track])).values()]);
        }
      }
      if (same && !error && el) return play(el);
      start(t);
    },
    [current, error, start, play],
  );

  const isCurrent = useCallback((t: Track) => current?.key === t.key, [current]);
  const pct = duration ? Math.min(100, (time / duration) * 100) : 0;

  function controls(view: "bar" | "queue" | "full") {
    const expanded = view === "full";
    const Icon = playing ? Pause : Play;
    return (
      <>
        <button className="preview-toggle" onClick={() => current && toggle(current)}
          aria-label={playing ? "Pause preview" : error ? "Retry preview" : "Play preview"}
          data-testid={view === "bar" ? "button-player-toggle" : undefined}>
          <Icon size={expanded ? 34 : 22} fill="currentColor" />
        </button>
        <button onClick={() => jump(0)} disabled={!queue.length} aria-label="Next preview"
          data-testid={view === "bar" ? "button-player-next" : undefined}>
          <SkipForward size={expanded ? 28 : 22} fill="currentColor" />
        </button>
      </>
    );
  }

  return (
    <Ctx.Provider value={{ current, playing, toggle, enqueue, isCurrent }}>
      {children}
      {session && <audio key={session.id} ref={audio} src={session.src} preload="none"
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onTimeUpdate={(event) => setTime(event.currentTarget.currentTime)}
        onLoadedMetadata={(event) => setDuration(event.currentTarget.duration || 30)}
        onError={() => {
          setPlaying(false);
          setError("Preview unavailable");
        }}
        onEnded={(event) => {
          if (event.currentTarget === audio.current) jump(0);
        }}
      />}
      <div data-testid="player">
        {current && (
          <>
            <section className="preview-bar" aria-label="Preview player">
              <button className="preview-open" aria-haspopup="dialog" onClick={() => {
                setShowQueue(false);
                dialog.current?.showModal();
              }}>
                <Cover src={current.image_url} alt="" size={46} />
                <span className="preview-meta" aria-live="polite">
                  <strong>{current.name}</strong>
                  <span>{error || notice || current.artist}</span>
                </span>
                <span className="preview-time">Preview · {clock(time)}</span>
              </button>
              {controls("bar")}
              <button className="preview-queue-button" aria-label={`Up Next, ${queue.length} queued`}
                aria-haspopup="dialog" onClick={() => {
                  setShowQueue(true);
                  dialog.current?.showModal();
                }}>
                <ListMusic size={21} />
                {queue.length > 0 && <span>{queue.length}</span>}
              </button>
              <span className="preview-progress" style={{ width: `${pct}%` }} />
            </section>
            <dialog ref={dialog} className="preview-full" data-queue={showQueue} aria-labelledby="preview-heading"
              onClose={() => setShowQueue(false)}>
              <div className="preview-header">
                <button aria-label="Close Now Playing" onClick={() => dialog.current?.close()}>
                  <ChevronDown size={26} />
                </button>
                <h2 id="preview-heading">{showQueue ? "Up Next" : "Now Playing"}</h2>
                <button aria-label="Up Next" aria-pressed={showQueue} onClick={() => setShowQueue(!showQueue)}>
                  <ListMusic size={21} />
                </button>
              </div>
              <div className="preview-current">
                <Cover src={current.image_url} alt="" />
                <div className="preview-meta" aria-live="polite">
                  <strong>{current.name}</strong>
                  <span>{error || current.artist}</span>
                </div>
                {showQueue && controls("queue")}
              </div>
              {showQueue ? <Upcoming queue={queue} jump={jump} update={setQueue} /> : <>
              <input type="range" aria-label="Seek preview" min={0} max={duration} step={0.1}
                value={time} aria-valuetext={clock(time)} disabled={!!error}
                onChange={(event) => {
                  if (audio.current) audio.current.currentTime = event.currentTarget.valueAsNumber;
                }} />
              <div className="preview-scale">
                <span>{clock(time)}</span>Preview<span>{clock(duration)}</span>
              </div>
              <div className="preview-controls">
                <button aria-label="Restart preview" disabled={!!error} onClick={() => {
                  if (audio.current) audio.current.currentTime = 0;
                }}>
                  <RotateCcw size={25} />
                </button>
                {controls("full")}
              </div>
              </>}
            </dialog>
          </>
        )}
      </div>
    </Ctx.Provider>
  );
}
