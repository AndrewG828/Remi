import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ChevronDown, Pause, Play, RotateCcw, SkipForward } from "lucide-react";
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
  const dialog = useRef<HTMLDialogElement>(null);
  const [queue, setQueue] = useState<Track[]>([]);

  function play(el: HTMLAudioElement) {
    el.play().catch((err) => {
      if (err.name !== "AbortError") setError("Preview unavailable");
    });
  }

  const start = useCallback((t: Track) => {
    const el = audio.current;
    const src = previewSrc(t);
    if (!el || !src) return;
    setError(null);
    setCurrent(t);
    setTime(0);
    setDuration(30);
    el.src = src;
    play(el);
  }, []);

  const following = useMemo(() => {
    const index = queue.findIndex((track) => track.key === current?.key);
    return queue.find((track, i) => i > index && track.has_preview);
  }, [current, queue]);

  function next() {
    if (following) start(following);
    else setPlaying(false);
  }

  const toggle = useCallback(
    (t: Track, q?: Track[]) => {
      const el = audio.current;
      if (!el) return;
      if (q) setQueue(q);
      if (current?.key === t.key && !error) {
        if (el.paused) play(el);
        else el.pause();
        return;
      }
      start(t);
    },
    [current, error, start],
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

  function controls(expanded: boolean) {
    const Icon = playing ? Pause : Play;
    return (
      <>
        <button className="preview-toggle" onClick={() => current && toggle(current)}
          aria-label={playing ? "Pause preview" : error ? "Retry preview" : "Play preview"}
          data-testid={expanded ? undefined : "button-player-toggle"}>
          <Icon size={expanded ? 34 : 22} fill="currentColor" />
        </button>
        <button onClick={next} disabled={!following} aria-label="Next preview"
          data-testid={expanded ? undefined : "button-player-next"}>
          <SkipForward size={expanded ? 28 : 22} fill="currentColor" />
        </button>
      </>
    );
  }

  return (
    <Ctx.Provider value={{ current, playing, toggle, isCurrent }}>
      {children}
      <audio ref={audio} preload="none" onEnded={next} />
      <div data-testid="player">
        {current && (
          <>
            <section className="preview-bar" aria-label="Preview player">
              <button className="preview-open" aria-haspopup="dialog" onClick={() => dialog.current?.showModal()}>
                <Cover src={current.image_url} alt="" size={46} />
                <span className="preview-meta" aria-live="polite">
                  <strong>{current.name}</strong>
                  <span>{error || current.artist}</span>
                </span>
                <span className="preview-time">Preview · {clock(time)}</span>
              </button>
              {controls(false)}
              <span className="preview-progress" style={{ width: `${pct}%` }} />
            </section>
            <dialog ref={dialog} className="preview-full" aria-labelledby="preview-heading">
              <div className="preview-header">
                <button aria-label="Close Now Playing" onClick={() => dialog.current?.close()}>
                  <ChevronDown size={26} />
                </button>
                <h2 id="preview-heading">Now Playing</h2>
              </div>
              <Cover src={current.image_url} alt="" />
              <div className="preview-meta" aria-live="polite">
                <strong>{current.name}</strong>
                <span>{error || current.artist}</span>
              </div>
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
                {controls(true)}
              </div>
            </dialog>
          </>
        )}
      </div>
    </Ctx.Provider>
  );
}
