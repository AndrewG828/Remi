import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { Pause, Play, SkipForward, Volume2 } from "lucide-react";
import { previewSrc, type Track } from "./api";
import { Cover } from "./ui";

interface PlayerState {
  current: Track | null;
  playing: boolean;
  /** Toggle a track; `queue` lets playback continue through a list. */
  toggle: (t: Track, queue?: Track[]) => void;
  isCurrent: (t: Track) => boolean;
}

const Ctx = createContext<PlayerState>({
  current: null,
  playing: false,
  toggle: () => {},
  isCurrent: () => false,
});

export const usePlayer = () => useContext(Ctx);

export function PlayerProvider({ children }: { children: ReactNode }) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const [current, setCurrent] = useState<Track | null>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(30);
  const [error, setError] = useState<string | null>(null);
  const queue = useRef<Track[]>([]);

  const start = useCallback((t: Track) => {
    const el = audio.current;
    const src = previewSrc(t);
    if (!el || !src) return;
    setError(null);
    setCurrent(t);
    setTime(0);
    el.src = src;
    el.play().catch(() => setError("Preview unavailable"));
  }, []);

  const next = useCallback(() => {
    const q = queue.current;
    if (!current) return;
    const i = q.findIndex((x) => x.key === current.key);
    const nxt = q.slice(i + 1).find((x) => x.has_preview);
    if (nxt) start(nxt);
    else setPlaying(false);
  }, [current, start]);

  const toggle = useCallback(
    (t: Track, q?: Track[]) => {
      const el = audio.current;
      if (!el) return;
      if (q) queue.current = q;
      if (current?.key === t.key) {
        if (el.paused) el.play().catch(() => setError("Preview unavailable"));
        else el.pause();
        return;
      }
      start(t);
    },
    [current, start],
  );

  useEffect(() => {
    const el = audio.current;
    if (!el) return;
    const onPlay = () => setPlaying(true);
    const onPause = () => setPlaying(false);
    const onTime = () => setTime(el.currentTime);
    const onMeta = () => setDuration(el.duration || 30);
    const onErr = () => {
      setPlaying(false);
      setError("Preview unavailable");
    };
    el.addEventListener("play", onPlay);
    el.addEventListener("pause", onPause);
    el.addEventListener("timeupdate", onTime);
    el.addEventListener("loadedmetadata", onMeta);
    el.addEventListener("error", onErr);
    return () => {
      el.removeEventListener("play", onPlay);
      el.removeEventListener("pause", onPause);
      el.removeEventListener("timeupdate", onTime);
      el.removeEventListener("loadedmetadata", onMeta);
      el.removeEventListener("error", onErr);
    };
  }, []);

  const isCurrent = useCallback((t: Track) => current?.key === t.key, [current]);
  const pct = duration ? Math.min(100, (time / duration) * 100) : 0;

  return (
    <Ctx.Provider value={{ current, playing, toggle, isCurrent }}>
      {children}
      <audio ref={audio} preload="none" onEnded={next} />
      <div className={`player ${current ? "player--on" : ""}`} aria-live="polite" data-testid="player">
        {current && (
          <>
            <div className="player__progress" style={{ width: `${pct}%` }} />
            <Cover src={current.image_url} alt="" size={44} />
            <div className="player__meta">
              <div className="player__title">{current.name}</div>
              <div className="player__artist">
                {error ? <span className="player__error">{error}</span> : current.artist}
              </div>
            </div>
            <span className="player__tag">
              <Volume2 size={14} aria-hidden /> 30s preview
            </span>
            <span className="player__time mono">
              0:{String(Math.floor(time)).padStart(2, "0")}
            </span>
            <button
              className="icon-btn icon-btn--solid"
              onClick={() => toggle(current)}
              aria-label={playing ? "Pause preview" : "Play preview"}
              data-testid="button-player-toggle"
            >
              {playing ? <Pause size={18} /> : <Play size={18} />}
            </button>
            <button className="icon-btn" onClick={next} aria-label="Next preview" data-testid="button-player-next">
              <SkipForward size={18} />
            </button>
          </>
        )}
      </div>
    </Ctx.Provider>
  );
}
