import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  Bookmark,
  Check,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  GripVertical,
  Info,
  LayoutGrid,
  List,
  LoaderCircle,
  Pause,
  Play,
  X,
} from "lucide-react";
import { api, runJob, type LocalPlaylist, type SaveResult, type Status, type Track } from "./api";
import { usePlayer } from "./player";
import { Cover, ErrorNote, Progress } from "./ui";

export const FEATURES: { key: string; label: string; color: string }[] = [
  { key: "vibe", label: "Vibe match", color: "var(--f-vibe)" },
  { key: "seed", label: "Close to your seeds", color: "var(--f-seed)" },
  { key: "emb", label: "Learned vibe (model)", color: "var(--f-emb)" },
  { key: "taste", label: "Your taste", color: "var(--f-taste)" },
  { key: "tag_hit", label: "Mood playlists", color: "var(--f-tag)" },
  { key: "pop", label: "Popularity", color: "var(--f-pop)" },
  { key: "known", label: "Familiarity", color: "var(--f-known)" },
];

function sourceLabel(s: string): string {
  if (s === "artist") return "artist top tracks";
  if (s === "history") return "your history";
  if (s.startsWith("tag:")) return `\u201c${s.slice(4)}\u201d playlists`;
  return s;
}

function Why({ t }: { t: Track }) {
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
              {f.label === "Familiarity" ? "Already in your library" : f.label}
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
  playlistId,
  original,
  onStored,
  tracks,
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
  const [isPublic, setPublic] = useState(false);
  const [saving, setSaving] = useState<{
    progress: number;
    message: string;
  } | null>(null);
  const [saved, setSaved] = useState<SaveResult | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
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
    tracks.every((t, i) => t.key === local.tracks[i].key);
  async function saveLocal() {
    setWriting(true);
    setLocalError("");
    try {
      const row = await api.post<LocalPlaylist>("/api/playlists", {
        id: local?.id || playlistId, title: title.trim() || "Untitled playlist",
        description, tracks, saved: true,
      });
      setLocal(row);
      onStored?.(row);
    } catch (e) {
      setLocalError((e as Error).message);
    } finally {
      setWriting(false);
    }
  }
  const { toggle, current, playing } = usePlayer();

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
    setSaved(null);
  };
  const remove = (key: string) => {
    setTracks(tracks.filter((t) => t.key !== key));
    setSaved(null);
  };

  async function save() {
    setSaveError(null);
    setSaved(null);
    setSaving({ progress: 0, message: "Starting" });
    try {
      const res = await runJob<SaveResult>(
        "/api/save",
        {
          name: title.trim() || "The Music",
          description: description.slice(0, 300),
          public: isPublic,
          tracks: tracks.map(({ name, artist, spotify_uri }) => ({
            name,
            artist,
            spotify_uri,
          })),
        },
        (j) => setSaving({ progress: j.progress, message: j.message }),
      );
      setSaved(res);
    } catch (e) {
      setSaveError((e as Error).message);
    } finally {
      setSaving(null);
    }
  }

  const listPlaying = playing && tracks.some((t) => t.key === current?.key);
  const firstPlayable = tracks.find((t) => t.has_preview);

  return (
    <section className="editor" aria-label="Playlist">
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
            {tracks.length} songs · {tracks.length - stats.fresh} familiar · {stats.fresh} new · {stats.artists}{" "}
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
            {status?.logged_in ? (
              <>
                <button
                  className="btn btn--primary"
                  onClick={save}
                  disabled={!!saving || tracks.length === 0}
                  data-testid="button-save-spotify"
                >
                  {saving ? <LoaderCircle size={16} className="spin" /> : null}
                  {saving ? "Saving" : "Save to Spotify"}
                </button>
                <label className="switch" data-testid="toggle-public">
                  <input
                    type="checkbox"
                    checked={isPublic}
                    onChange={(e) => setPublic(e.target.checked)}
                  />
                  <span className="switch__track" aria-hidden />
                  <span>Public</span>
                </label>
              </>
            ) : (
              <button
                className="btn btn--primary"
                onClick={onLogin}
                data-testid="button-connect-to-save"
              >
                Connect Spotify
              </button>
            )}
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

      {localError && <p className="note" role="alert">{localError}</p>}
      {local?.saved && same && <p className="local-note" role="status">Saved on this Mac in Playlists → Saved.</p>}
      {saving && <Progress value={saving.progress} message={saving.message} />}
      {saveError && <ErrorNote message={saveError} onRetry={save} />}
      {saved && (
        <div className="saved" role="status" data-testid="status-saved">
          <div>
            <strong>Saved {saved.saved} songs to Spotify.</strong>
            {saved.missing.length > 0 && (
              <span className="saved__missing">
                {" "}
                {saved.missing.length} couldn't be matched:{" "}
                {saved.missing.join("; ")}
              </span>
            )}
          </div>
          <a
            className="btn btn--ghost btn--sm"
            href={saved.url}
            target="_blank"
            rel="noreferrer"
            data-testid="link-spotify-playlist"
          >
            Open in Spotify <ExternalLink size={14} />
          </a>
        </div>
      )}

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
                  <Cover src={t.image_url} alt="" size={48} />
                  <PlayButton t={t} queue={tracks} />
                </div>
                <div className="track__text">
                  <div className="track__name">{t.name}</div>
                  <div className="track__artist">
                    {t.known ? (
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
                  {(t.tags || []).slice(0, 2).map((g) => (
                    <span key={g} className="tag">
                      {g}
                    </span>
                  ))}
                </div>
                <div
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
                </div>
                <div className="track__actions">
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
                  <button
                    className="icon-btn"
                    onClick={() => remove(t.key)}
                    aria-label={`Remove ${t.name}`}
                    title="Remove"
                    data-testid={`button-remove-${i}`}
                  >
                    <X size={16} />
                  </button>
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
                <Cover src={t.image_url} alt="" />
                <PlayButton t={t} queue={tracks} className="play-overlay--lg" />
                <button
                  className="card__remove icon-btn"
                  onClick={() => remove(t.key)}
                  aria-label={`Remove ${t.name}`}
                  data-testid={`button-card-remove-${i}`}
                >
                  <X size={14} />
                </button>
                {!t.known && <span className="card__new">New</span>}
              </div>
              <div className="card__name">{t.name}</div>
              <div className="card__artist">{t.artist}</div>
              <button
                className="card__why"
                onClick={() => setOpen(open === t.key ? null : t.key)}
                aria-expanded={open === t.key}
                data-testid={`button-card-why-${i}`}
              >
                <span className="mono">{(t.score ?? 0).toFixed(2)}</span> why?
              </button>
              {open === t.key && <Why t={t} />}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
