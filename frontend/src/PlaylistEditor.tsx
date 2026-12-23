import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  Check,
  Copy,
  ChevronDown,
  ChevronUp,
  Ellipsis,
  Pin,
  GripVertical,
  Info,
  LayoutGrid,
  List,
  ListEnd,
  ListPlus,
  ListStart,
  RefreshCw,
  Undo2,
  Pause,
  Play,
  X,
} from "lucide-react";
import {
  api, mixContext, runJob, spotifyLink,
  type ChangedMix, type Intent, type LocalPlaylist, type MixStarters, type Status, type Track,
} from "./api";
import { ChangeMix } from "./ChangeMix";
import { SpotifyControls } from "./SpotifyControls";
import { SongOptions } from "./Feedback";
import { useArtwork } from "./useArtwork";
import "./mix.css";
import { usePlayer } from "./player";
import { Cover, ErrorNote, Progress } from "./ui";

// `less` is what a part is called where it counts against a song.
export const FEATURES: { key: string; label: string; color: string; less?: string }[] = [
  { key: "set", label: "From what you named", color: "var(--f-seed)" },
  { key: "genre", label: "Genre", color: "var(--f-tag)" },
  { key: "artist", label: "Close to your artists", color: "var(--f-seed)" },
  { key: "sound", label: "Energy and tone", color: "var(--f-vibe)" },
  { key: "mood", label: "Mood", color: "var(--f-vibe)" },
  { key: "picked", label: "An expert’s pick for this", color: "var(--f-tag)" },
  { key: "moment", label: "Suits the moment", color: "var(--f-vibe)" },
  { key: "beside", label: "Goes well with your song", color: "var(--f-seed)" },
  {
    key: "together",
    label: "Goes with the rest of the mix",
    less: "Stands out from the rest of the mix",
    color: "var(--f-emb)",
  },
  { key: "stay", label: "Already in the mix", color: "var(--f-known)" },
  { key: "theme", label: "What it’s about", color: "var(--f-emb)" },
  { key: "popularity", label: "Popularity", color: "var(--f-pop)" },
  { key: "unwanted", label: "Close to what you’re avoiding", color: "var(--text-faint)" },
  { key: "certainty", label: "Remi only knows its artist", color: "var(--text-faint)" },
  { key: "version", label: "Alternate version", color: "var(--text-faint)" },
  { key: "language", label: "Unexpected language", color: "var(--text-faint)" },
  // Mixes ranked from live lookups, and saved mixes from before.
  { key: "vibe", label: "Vibe match", color: "var(--f-vibe)" },
  { key: "reference", label: "Matches your songs", color: "var(--f-seed)" },
  { key: "seed", label: "Close to your seeds", color: "var(--f-seed)" },
  { key: "emb", label: "Learned vibe (model)", color: "var(--f-emb)" },
  { key: "taste", label: "Your taste", color: "var(--f-taste)" },
  { key: "tag_hit", label: "Mood playlists", color: "var(--f-tag)" },
  { key: "pop", label: "Popularity", color: "var(--f-pop)" },
  { key: "known", label: "Familiarity", less: "Already in your library", color: "var(--f-known)" },
];

function sourceLabel(s: string): string {
  if (s === "reference") return "playlists featuring your picks";
  if (s === "artist") return "artist top tracks";
  if (s === "history") return "your history";
  if (s === "atlas") return "Remi’s song facts";
  if (s === "catalog") return "the Deezer catalog";
  if (s === "editor") return "your language model’s final pick";
  if (s.startsWith("tag:")) return `\u201c${s.slice(4)}\u201d playlists`;
  return s;
}

function isPick(t: Track) {
  return t.sources?.includes("search");
}

function Why({ t }: { t: Track }) {
  if (isPick(t)) return (
    <div className="why" data-testid={`panel-why-${t.key}`}>
      You chose this song in Search, so Remi included it without ranking it.
    </div>
  );
  const c = t.contributions || {};
  const pos = FEATURES.map((f) => ({ ...f, v: c[f.key] ?? 0 })).filter(
    (f) => f.v > 0.005,
  );
  const neg = FEATURES.map((f) => ({ ...f, v: c[f.key] ?? 0 })).filter(
    (f) => f.v < -0.005,
  );
  const adjust = c.adjust ?? 0;
  const total = pos.reduce((a, f) => a + f.v, 0) || 1;
  return (
    <div className="why" data-testid={`panel-why-${t.key}`}>
      {!!t.fits?.length && <p className="why__fits">{t.fits.join(" · ")}</p>}
      <div className="why__bar" aria-hidden>
        {pos.map((f) => (
          <span
            key={f.key}
            style={{ width: `${(f.v / total) * 100}%`, background: f.color }}
          />
        ))}
      </div>
      <dl className="why__list">
        {pos.map((f) => (
          <div key={f.key} className="why__item">
            <dt>
              <i style={{ background: f.color }} aria-hidden />
              {f.label}
            </dt>
            <dd className="mono">+{f.v.toFixed(2)}</dd>
          </div>
        ))}
        {neg.map((f) => (
          <div key={f.key} className="why__item why__item--neg">
            <dt>
              <i style={{ background: f.color }} aria-hidden />
              {f.less ?? f.label}
            </dt>
            <dd className="mono">{f.v.toFixed(2)}</dd>
          </div>
        ))}
        {Math.abs(adjust) > 0.005 && (
          <div className="why__item why__item--neg">
            <dt>
              <i style={{ background: "var(--text-faint)" }} aria-hidden />
              Outside the requested neighborhood
            </dt>
            <dd className="mono">{adjust.toFixed(2)}</dd>
          </div>
        )}
        <div className="why__item why__item--total">
          <dt>Score</dt>
          <dd className="mono">{(t.score ?? 0).toFixed(2)}</dd>
        </div>
      </dl>
      {t.sources && t.sources.length > 0 && (
        <p className="why__sources">
          Found via {t.sources.map(sourceLabel).join(", ")}
        </p>
      )}
    </div>
  );
}

function PlayButton({
  t,
  queue,
  className = "",
}: {
  t: Track;
  queue: Track[];
  className?: string;
}) {
  const { toggle, isCurrent, playing } = usePlayer();
  const active = isCurrent(t) && playing;
  if (!t.has_preview) return null;
  return (
    <button
      className={`play-overlay ${active ? "play-overlay--on" : ""} ${className}`}
      onClick={(e) => {
        e.stopPropagation();
        toggle(t, queue);
      }}
      aria-label={active ? `Pause ${t.name}` : `Play preview of ${t.name}`}
      data-testid={`button-play-${t.key}`}
    >
      {active ? <Pause size={18} /> : <Play size={18} />}
    </button>
  );
}

/** Playlist name: wraps instead of clipping, grows with its content, Enter commits. */
function TitleInput({
  value,
  onChange,
}: {
  value: string;
  onChange: (s: string) => void;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const fit = () => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  };
  useLayoutEffect(fit, [value]);
  useLayoutEffect(() => {
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, []);
  return (
    <textarea
      id="playlist-title"
      ref={ref}
      rows={1}
      className="editor__title"
      value={value}
      onChange={(e) => onChange(e.target.value.replace(/\n/g, " "))}
      onKeyDown={(e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          e.currentTarget.blur();
        }
      }}
      maxLength={100}
      spellCheck={false}
      data-testid="input-playlist-title"
    />
  );
}

interface Props {
  /** The mix was changed in words, or the change was undone. */
  onChanged?: (now: { prompt: string; intent?: Intent }) => void;
  intent?: Intent;
  /** Why Spotify requests are on hold, if they are. */
  paused?: string | null;
  hideRefresh?: boolean;
  discovery?: number;
  prompt?: string;
  starters?: MixStarters;
  playlistId?: string;
  original?: LocalPlaylist;
  onStored?: (row: LocalPlaylist) => void;
  tracks: Track[];
  setTracks: (t: Track[]) => void;
  title: string;
  setTitle: (s: string) => void;
  description: string;
  status: Status | null;
  onLogin: () => void;
  eyebrow: string;
}

export function PlaylistEditor({
  onChanged,
  intent,
  paused,
  hideRefresh = false,
  discovery = 0.5,
  prompt,
  starters,
  playlistId,
  original,
  onStored,
  tracks: input,
  setTracks,
  title,
  setTitle,
  description,
  status,
  onLogin,
  eyebrow,
}: Props) {
  const [view, setView] = useState<"list" | "grid">("list");
  const [open, setOpen] = useState<string | null>(null);
  const [dragKey, setDragKey] = useState<string | null>(null);
  const [overKey, setOverKey] = useState<string | null>(null);
  const [undo, setUndo] = useState<{ tracks: Track[]; prompt?: string; intent?: Intent } | null>(null);
  const [refreshing, setRefreshing] = useState<{ progress: number; message: string; change?: boolean } | null>(null);
  const [changed, setChanged] = useState("");
  const [copied, setCopied] = useState("");
  const [refreshError, setRefreshError] = useState("");
  const [mixRatio, setMixRatio] = useState(discovery);
  const ratio = status?.guest ? 1 : original ? mixRatio : discovery;
  const context = mixContext(original ?? starters);
  const { tracks, pending } = useArtwork(input, playlistId);
  const [local, setLocal] = useState<LocalPlaylist | undefined>(original);
  const [writing, setWriting] = useState(false);
  const [localError, setLocalError] = useState("");
  useEffect(() => {
    if (!playlistId || original) return;
    let live = true;
    api.get<LocalPlaylist[]>(`/api/playlists?playlist_id=${encodeURIComponent(playlistId)}`).then(rows => {
      if (live) setLocal(prev => prev || rows.find(r => r.id === playlistId));
    }).catch(() => { if (live) setLocalError("Could not check local saves."); });
    return () => { live = false; };
  }, [playlistId, original]);
  const same = local && local.title === (title.trim() || "Untitled playlist") && tracks.length === local.tracks.length &&
    tracks.every((t, i) => t.key === local.tracks[i].key && !!t.pinned === !!local.tracks[i].pinned);
  async function saveLocal() {
    setWriting(true);
    setLocalError("");
    try {
      const row = await api.post<LocalPlaylist>("/api/playlists", {
        id: local?.id || playlistId, title: title.trim() || "Untitled playlist",
        description, tracks, saved: true, discovery: ratio, ...context,
      });
      setLocal(row);
      onStored?.(row);
      return row.id;
    } catch (e) {
      setLocalError((e as Error).message);
    } finally {
      setWriting(false);
    }
  }
  const { toggle, current, playing, enqueue } = usePlayer();
  const queueDialog = useRef<HTMLDialogElement>(null);
  const [queueTrack, setQueueTrack] = useState<Track | null>(null);
  const [selected, setSelected] = useState<Track | null>(null);

  const songOptions = (t: Track, i: number) => (
    <button type="button" className={view === "grid" ? "card__remove icon-btn" : "icon-btn"}
      aria-haspopup="dialog" aria-label={`Song options for ${t.name}`}
      title="Remove from mix or play less like this" data-testid={`button-song-options-${i}`}
      onClick={() => setSelected(t)}>
      <Ellipsis size={18} />
    </button>
  );

  const queueButton = (t: Track) => current && t.has_preview && t.deezer_id ? (
    <button type="button" className="icon-btn queue-add" aria-haspopup="dialog"
      aria-label={`Queue options for ${t.name}`} title="Play next or add to end"
      onClick={() => {
        setQueueTrack(t);
        queueDialog.current?.showModal();
      }}>
      <ListPlus size={18} />
    </button>
  ) : null;

  function queuePreview(next: boolean) {
    if (queueTrack) enqueue(queueTrack, next);
    queueDialog.current?.close();
  }

  const stats = useMemo(() => {
    const fresh = tracks.filter((t) => !t.known).length;
    const artists = new Set(tracks.map((t) => t.artist.toLowerCase())).size;
    return { fresh, artists };
  }, [tracks]);
  const maxScore = Math.max(...tracks.map((t) => t.score ?? 0), 0.01);
  const covers = tracks.filter((t) => t.image_url).slice(0, 4);

  const move = (from: number, to: number) => {
    if (to < 0 || to >= tracks.length || from === to) return;
    const next = tracks.slice();
    const [x] = next.splice(from, 1);
    next.splice(to, 0, x);
    setTracks(next);
    setUndo(null);
  };
  const remove = (key: string) => {
    setTracks(tracks.filter((t) => t.key !== key));
    setUndo(null);
  };

  const pinned = tracks.filter(t => t.pinned).length;
  const latest = useRef(input);
  latest.current = input;
  /** Swap the unpinned songs, or change the mix as described and keep what still fits. */
  async function refresh(change?: string) {
    setRefreshing({ progress: 0, message: change ? "Changing your mix" : "Finding replacements", change: !!change });
    setRefreshError("");
    setChanged("");
    const before = input;
    try {
      const result = await runJob<{ tracks: Track[] } & Partial<ChangedMix>>("/api/refresh", {
        tracks, discovery: ratio, prompt, change, ...context,
      }, j => setRefreshing({ progress: j.progress, message: j.message, change: !!change }));
      if (latest.current !== before) {
        setRefreshError(`Your edits were kept. ${change ? "Ask for the change" : "Refresh"} again to use the new selection.`);
        return false;
      }
      setUndo({ tracks, prompt, intent });
      setTracks(result.tracks);
      setOpen(null);
      if (change && result.prompt) {
        const had = new Set(tracks.map(t => t.key));
        const kept = result.tracks.filter(t => had.has(t.key)).length;
        setChanged(kept < Math.max(tracks.length, result.tracks.length) ? `${result.tracks.length - kept} new, ${kept} kept.`
          : "Every song here already fits. New ones will too.");
        onChanged?.({ prompt: result.prompt, intent: result.intent });
      }
      return true;
    } catch (e) {
      setRefreshError((e as Error).message);
      return false;
    } finally {
      setRefreshing(null);
    }
  }
  function undoRefresh() {
    if (!undo) return;
    setTracks(undo.tracks);
    if (undo.prompt && undo.prompt !== prompt) onChanged?.({ prompt: undo.prompt, intent: undo.intent });
    setUndo(null);
    setChanged("");
    setRefreshError("");
  }
  async function copyList() {
    const linked = tracks.every(t => t.spotify_uri);
    try {
      await navigator.clipboard.writeText(tracks.map(t => linked ? spotifyLink(t) : `${t.name} - ${t.artist}`).join("\n"));
      setCopied(linked ? "Copied. Paste into a playlist in the Spotify desktop app to add every song."
        : "Copied song names and artists.");
    } catch {
      setCopied("This browser didn’t allow copying.");
    }
  }
  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(""), 6000);
    return () => window.clearTimeout(timer);
  }, [copied]);
  const pin = (t: Track) => (
    <button type="button" className="icon-btn mix-pin" disabled={!!refreshing}
      aria-pressed={!!t.pinned} aria-label={`${t.pinned ? "Unpin" : "Pin"} ${t.name}`}
      title={t.pinned ? "Unpin song" : "Keep this song when refreshing"}
      onClick={() => {
        setUndo(null);
        setTracks(tracks.map(x => x.key === t.key ? { ...x, pinned: !x.pinned } : x));
      }}>
      <Pin size={16} fill={t.pinned ? "currentColor" : "none"} />
    </button>
  );

  const listPlaying = playing && tracks.some((t) => t.key === current?.key);
  const firstPlayable = tracks.find((t) => t.has_preview);

  return (
    <section className="editor" aria-label="Playlist">
      {selected && <SongOptions track={selected} guest={status?.guest} onClose={() => setSelected(null)}
        onRemove={() => remove(selected.key)} />}
      <dialog className="preview-full queue-options" ref={queueDialog} aria-label="Queue options">
        <div className="preview-current">
          <Cover src={queueTrack?.image_url} alt="" size={44} />
          <div className="preview-meta">
            <strong>{queueTrack?.name}</strong>
            <span>{queueTrack?.artist}</span>
          </div>
          <button type="button" aria-label="Close queue options" onClick={() => queueDialog.current?.close()}>
            <X size={20} />
          </button>
        </div>
        <button type="button" onClick={() => queuePreview(true)}><ListStart size={19} /> Play next</button>
        <button type="button" onClick={() => queuePreview(false)}><ListEnd size={19} /> Add to end</button>
      </dialog>
      <header className="editor__head">
        <div
          className={`mosaic mosaic--${Math.min(covers.length, 4)}`}
          aria-hidden
        >
          {covers.map((t) => (
            <Cover key={t.key} src={t.image_url} alt="" />
          ))}
        </div>
        <div className="editor__info">
          <span className="eyebrow">{eyebrow}</span>
          <label className="sr-only" htmlFor="playlist-title">
            Playlist name
          </label>
          <TitleInput value={title} onChange={setTitle} />
          <p className="editor__meta" data-testid="text-playlist-meta">
            {tracks.length} songs · {!status?.guest && <>{tracks.length - stats.fresh} familiar · {stats.fresh} new · </>}{stats.artists}{" "}
            artists
          </p>
          <div className="editor__actions">
            <button
              className="btn btn--round"
              disabled={!firstPlayable}
              onClick={() => {
                if (listPlaying && current) toggle(current);
                else if (firstPlayable) toggle(firstPlayable, tracks);
              }}
              aria-label={listPlaying ? "Pause previews" : "Play previews"}
              data-testid="button-play-all"
            >
              {listPlaying ? <Pause size={20} /> : <Play size={20} />}
            </button>
            <button type="button" className="btn btn--ghost local-save" data-testid="save-local"
              disabled={writing || !tracks.length || !!(local?.saved && same)} onClick={saveLocal}>
              {local?.saved && same ? <Check size={16} /> : <Bookmark size={16} />}
              {writing ? "Saving…" : local?.saved ? same ? "Saved" : "Save changes" : "Save playlist"}
            </button>
            {status?.guest ? null : status?.logged_in ? (
              <SpotifyControls tracks={tracks} title={title} description={description} paused={paused}
                ensureLocal={saveLocal} writing={writing}
                playlistId={local?.id || playlistId} onLogin={status.multi_user ? undefined : onLogin}
                onPlayback={() => { if (playing && current) toggle(current); }}
                onLinked={() => {
                  if (latest.current === input) void saveLocal();
                }} />
            ) : (
              <button
                className="btn btn--primary"
                onClick={onLogin}
                data-testid="button-connect-to-save"
              >
                Connect Spotify
              </button>
            )}
            <button type="button" className="icon-btn" onClick={copyList} disabled={!tracks.length}
              aria-label="Copy song list" title="Copy song list" data-testid="button-copy-list">
              {copied.startsWith("Copied") ? <Check size={17} /> : <Copy size={17} />}
            </button>
            <div className="seg" role="group" aria-label="View">
              <button
                className={view === "list" ? "on" : ""}
                onClick={() => {
                  setView("list");
                  setOpen(null);
                }}
                aria-label="List view"
                aria-pressed={view === "list"}
                data-testid="button-view-list"
              >
                <List size={16} />
              </button>
              <button
                className={view === "grid" ? "on" : ""}
                onClick={() => {
                  setView("grid");
                  setOpen(null);
                }}
                aria-label="Grid view"
                aria-pressed={view === "grid"}
                data-testid="button-view-grid"
              >
                <LayoutGrid size={16} />
              </button>
            </div>
          </div>
        </div>
      </header>

      {copied && <p className="local-note" role="status">{copied}</p>}
      {localError && <p className="note" role="alert">{localError}</p>}
      {local?.saved && same && <p className="local-note" role="status">{status?.guest
        ? "Saved in Playlists. Your guest mixes are available only in this browser."
        : "Saved in Playlists → Saved."}</p>}
      {!hideRefresh && !!tracks.length && prompt && onChanged && <ChangeMix busy={!!refreshing?.change}
        disabled={!!refreshing || pinned === tracks.length} onChange={refresh} />}
      {!hideRefresh && !!tracks.length && <div className="mix-tools">
        <button type="button" className="btn btn--ghost btn--sm" onClick={() => refresh()}
          disabled={!!refreshing || pinned === tracks.length} data-testid="refresh-mix">
          <RefreshCw size={15} className={refreshing && !refreshing.change ? "spin" : ""} /> Refresh mix
        </button>
        {undo && <button type="button" className="btn btn--ghost btn--sm" disabled={!!refreshing}
          onClick={undoRefresh} data-testid="button-undo">
          <Undo2 size={15} /> Undo
        </button>}
        <span role="status">{changed}</span>
        <span>{pinned ? `${pinned} pinned · ${tracks.length - pinned} to refresh` :
          "Pin songs to keep them when you refresh."}</span>
        {!status?.guest && original && prompt && <label>Discovery
          <input type="range" min={0} max={100} step={5} value={Math.round(100 * mixRatio)}
            onChange={e => setMixRatio(Number(e.target.value) / 100)} />
          {Math.round(100 * mixRatio)}% new
        </label>}
      </div>}
      {refreshing && <Progress value={refreshing.progress} message={refreshing.message} />}
      {refreshError && <ErrorNote message={refreshError} />}

      {tracks.length === 0 ? (
        <div className="empty">
          <h3>You removed every song</h3>
          <p>Generate again to get a fresh set.</p>
        </div>
      ) : view === "list" ? (
        <ol className="tracks" data-testid="list-tracks">
          {tracks.map((t, i) => (
            <li
              key={t.key}
              className={`track ${dragKey === t.key ? "track--drag" : ""} ${overKey === t.key ? "track--over" : ""} ${
                current?.key === t.key ? "track--current" : ""
              }`}
              draggable
              onDragStart={(e) => {
                setDragKey(t.key);
                e.dataTransfer.effectAllowed = "move";
              }}
              onDragOver={(e) => {
                e.preventDefault();
                setOverKey(t.key);
              }}
              onDragLeave={() => setOverKey((k) => (k === t.key ? null : k))}
              onDrop={(e) => {
                e.preventDefault();
                const from = tracks.findIndex((x) => x.key === dragKey);
                move(from, i);
                setDragKey(null);
                setOverKey(null);
              }}
              onDragEnd={() => {
                setDragKey(null);
                setOverKey(null);
              }}
              data-testid={`row-track-${i}`}
            >
              <div className="track__main">
                <span className="track__grip" aria-hidden>
                  <GripVertical size={16} />
                </span>
                <span className="track__num mono">{i + 1}</span>
                <div className="track__art">
                  <Cover src={t.image_url} alt="" size={48} pending={pending(t)} />
                  <PlayButton t={t} queue={tracks} />
                </div>
                <div className="track__text">
                  <div className="track__name">{t.name}</div>
                  <div className="track__artist">
                    {isPick(t) ? <span className="badge">Your pick</span> : status?.guest ? null : t.known ? (
                      <span className="badge badge--known">
                        Familiar
                      </span>
                    ) : (
                      <span className="badge">New</span>
                    )}
                    <span>{t.artist}</span>
                  </div>
                </div>
                <div className="track__tags">
                  {(t.fits?.length ? t.fits : t.tags || []).slice(0, 2).map((g) => (
                    <span key={g} className="tag">
                      {g}
                    </span>
                  ))}
                </div>
                {isPick(t) ? <div className="track__score" /> : <div
                  className="track__score"
                  title={`Score ${(t.score ?? 0).toFixed(2)}`}
                >
                  <span className="mono">{(t.score ?? 0).toFixed(2)}</span>
                  <span className="meter" aria-hidden>
                    <span
                      style={{
                        width: `${Math.max(4, ((t.score ?? 0) / maxScore) * 100)}%`,
                      }}
                    />
                  </span>
                </div>}
                <div className="track__actions">
                  {queueButton(t)}
                  {pin(t)}
                  <button
                    className="icon-btn track__move"
                    onClick={() => move(i, i - 1)}
                    disabled={i === 0}
                    aria-label={`Move ${t.name} up`}
                    title="Move up"
                    data-testid={`button-up-${i}`}
                  >
                    <ChevronUp size={16} />
                  </button>
                  <button
                    className="icon-btn track__move"
                    onClick={() => move(i, i + 1)}
                    disabled={i === tracks.length - 1}
                    aria-label={`Move ${t.name} down`}
                    title="Move down"
                    data-testid={`button-down-${i}`}
                  >
                    <ChevronDown size={16} />
                  </button>
                  <button
                    className={`icon-btn ${open === t.key ? "icon-btn--on" : ""}`}
                    onClick={() => setOpen(open === t.key ? null : t.key)}
                    aria-expanded={open === t.key}
                    aria-label={`Why ${t.name}?`}
                    title="Why this song?"
                    data-testid={`button-why-${i}`}
                  >
                    <Info size={16} />
                  </button>
                  {songOptions(t, i)}
                </div>
              </div>
              {open === t.key && (
                <>
                  <Why t={t} />
                  <div className="track__touch-actions">
                    <button
                      className="btn btn--ghost btn--sm"
                      onClick={() => move(i, i - 1)}
                      disabled={i === 0}
                      data-testid={`button-touch-up-${i}`}
                    >
                      <ChevronUp size={14} /> Move up
                    </button>
                    <button
                      className="btn btn--ghost btn--sm"
                      onClick={() => move(i, i + 1)}
                      disabled={i === tracks.length - 1}
                      data-testid={`button-touch-down-${i}`}
                    >
                      <ChevronDown size={14} /> Move down
                    </button>
                  </div>
                </>
              )}
            </li>
          ))}
        </ol>
      ) : (
        <ul className="grid" data-testid="grid-tracks">
          {tracks.map((t, i) => (
            <li
              key={t.key}
              className={`card ${current?.key === t.key ? "card--current" : ""}`}
              data-testid={`card-track-${i}`}
            >
              <div className="card__art">
                <Cover src={t.image_url} alt="" pending={pending(t)} />
                {pin(t)}
                {queueButton(t)}
                <PlayButton t={t} queue={tracks} className="play-overlay--lg" />
                {songOptions(t, i)}
                {!isPick(t) && !status?.guest && !t.known && <span className="card__new">New</span>}
              </div>
              <div className="card__name">{t.name}</div>
              <div className="card__artist">{t.artist}</div>
              <button
                className="card__why"
                onClick={() => setOpen(open === t.key ? null : t.key)}
                aria-expanded={open === t.key}
                data-testid={`button-card-why-${i}`}
              >
                {isPick(t) ? "Your pick" : <><span className="mono">{(t.score ?? 0).toFixed(2)}</span> why?</>}
              </button>
              {open === t.key && <Why t={t} />}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
