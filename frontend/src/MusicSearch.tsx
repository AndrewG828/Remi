import { useEffect, useRef, useState } from "react";
import { ArrowUpRight, Check, ChevronRight, Clock3, ListEnd, Pause, Play, Plus, Search, Sparkles, X } from "lucide-react";
import { api, type MixStarters, type StarterTrack, type Track } from "./api";
import { usePlayer } from "./player";
import { Cover } from "./ui";

type Scope = "library" | "catalog";
type Results = {
  artists: { name: string; image_url: string | null }[];
  tracks: Track[];
  playlists: { id: string; title: string; image_url: string | null; count: number; saved: boolean }[];
};
type Props = {
  request?: { prompt: string };
  guest: boolean;
  active: boolean;
  paused: boolean;
  busy: boolean;
  onMix: (prompt: string, starters?: MixStarters) => void;
  onOpen: (id: string) => void;
};

const genres = [
  ["rap", "Hip-Hop", "hip-hop and melodic rap"],
  ["soul", "R&B", "smooth R&B and soul"],
  ["dance", "Dance", "electronic dance and house"],
  ["indie", "Indie Pop", "sunny indie pop"],
  ["jazz", "Jazz", "late night jazz"],
  ["rock", "Rock", "energetic alternative rock"],
];
const filters = { all: "Top", tracks: "Songs", artists: "Artists", playlists: "Playlists" };
type Filter = keyof typeof filters;

type Seed = { id: string; label: string; artist: string; track?: StarterTrack };
const maxSeeds = 5;
const artistKey = (name: string) => name.trim().normalize("NFC").toLowerCase();
const artistSeed = (artist: string): Seed => ({ id: "artist:" + artistKey(artist), label: artist, artist });

function songSeed({ key, name, artist, deezer_id, spotify_uri, image_url }: Track): Seed {
  return {
    id: "track:" + key,
    label: `${name} by ${artist}`, artist,
    track: { name, artist, deezer_id, spotify_uri, image_url },
  };
}

function seedPrompt(seeds: Seed[]) {
  // Bound each label separately so even a long first title leaves room for every pick.
  const labels = seeds.map(({ label }) => label.length > 94 ? label.slice(0, 93).trimEnd() + "…" : label);
  return seeds.some(s => s.track) ? "Mix inspired by " + labels.join(", ") : labels.join(" and ") + " vibes";
}

export function MusicSearch({ active, guest, paused, busy, onMix, onOpen, request }: Props) {
  const [text, setText] = useState("");
  const [scope, setScope] = useState<Scope>(guest ? "catalog" : "library");
  const [filter, setFilter] = useState<Filter>("all");
  const [results, setResults] = useState<Results>();
  const [failed, setFailed] = useState(false);
  const [retry, setRetry] = useState(0);
  const [history, setHistory] = useState<{ q: string; scope: Scope }[]>([]);
  const [seeds, setSeeds] = useState<Seed[]>([]);
  const [direction, setDirection] = useState("");
  const [notice, setNotice] = useState("");
  const field = useRef<HTMLInputElement>(null);
  const player = usePlayer();
  const query = text.trim();
  const canSearch = query.length > 0;

  // Each explicit handoff starts a fresh blend, even if the query is unchanged.
  useEffect(() => {
    if (!request) return;
    setText(request.prompt.trim().slice(0, 200));
    setScope("catalog");
    setFilter("all");
    setSeeds([]);
    setDirection("");
    setNotice("");
  }, [request]);

  useEffect(() => {
    if (active && window.matchMedia("(pointer:fine)").matches) field.current?.focus();
  }, [active]);
  useEffect(() => {
    setResults(undefined);
    setFailed(false);
    if (!active || !canSearch) return;
    const abort = new AbortController();
    const timer = setTimeout(async () => {
      try {
        const params = new URLSearchParams({ q: query, scope });
        const data = await api.get<Results>(`/api/search?${params}`, abort.signal);
        if (!abort.signal.aborted) setResults(data);
      } catch {
        if (!abort.signal.aborted) setFailed(true);
      }
    }, scope === "catalog" ? 350 : 90);
    return () => { clearTimeout(timer); abort.abort(); };
  }, [active, query, scope, canSearch, retry, paused]);
  useEffect(() => {
    const id = setTimeout(() => setNotice(""), 2400);
    return () => clearTimeout(id);
  }, [notice]);
  if (!active) return null;

  function remember() {
    if (!canSearch) return;
    setHistory(h => [{ q: query, scope }, ...h.filter(s => s.q !== query || s.scope !== scope)].slice(0, 6));
  }
  function enter(q: string, target = scope) {
    setScope(target);
    setFilter("all");
    setText(q);
  }
  function toggleSeed(seed: Seed) {
    remember();
    if (seeds.length === 1 && seeds[0].id === seed.id) setDirection("");
    setSeeds(prev => prev.some(s => s.id === seed.id) ? prev.filter(s => s.id !== seed.id)
      : prev.length < maxSeeds ? [...prev, seed] : prev);
  }
  function seedButton(seed: Seed) {
    const picked = seeds.some(s => s.id === seed.id);
    const label = picked ? `Remove ${seed.label} from mix` : `Add ${seed.label} to mix`;
    return <button className="find-action" aria-label={label} title={label} aria-pressed={picked}
      disabled={!picked && seeds.length >= maxSeeds} onClick={() => toggleSeed(seed)}>
      {picked ? <Check size={19} /> : <Plus size={20} />}
    </button>;
  }
  const types: (keyof Results)[] = scope === "library" ? ["artists", "tracks", "playlists"] : ["artists", "tracks"];
  const shown = types.filter(k => (filter === "all" || k === filter) && results?.[k].length);
  function mix(picks: Seed[], guidance = "") {
    remember();
    const artists = new Map<string, string>();
    for (const { artist } of picks) {
      const key = artistKey(artist);
      if (key && !artists.has(key)) artists.set(key, artist.trim());
    }
    onMix(guidance || seedPrompt(picks), {
      has_direction: !!guidance,
      starter_artists: [...artists.values()],
      starter_tracks: picks.flatMap(s => s.track ? [s.track] : []),
    });
  }
  return <div className="view find-view">
    <div className="view__head">
      <h1 className="view__title">Search</h1>
      <div className="seg" role="group" aria-label="Search in">
        {(["library", "catalog"] as const).map(k => <button key={k} aria-pressed={scope === k}
          className={scope === k ? "on" : ""} onClick={() => enter(text, k)}>
          {k === "library" ? "Your Library" : "Deezer"}
        </button>)}
      </div>
    </div>
    <div className="find-group">
      <form role="search" className="find-box" onSubmit={e => { e.preventDefault(); remember(); field.current?.blur(); }}>
        <Search size={22} />
        <input ref={field} id="music-query" type="search" aria-label="Search music" maxLength={200}
          value={text} autoComplete="off" enterKeyHint="search" spellCheck={false}
          placeholder={scope === "library" ? "Songs, artists, and playlists" : "Search the Deezer catalog"}
          onChange={e => { setText(e.target.value); if (!e.target.value.trim()) setFilter("all"); }}
          onKeyDown={e => {
            if (e.key === "Escape") { e.preventDefault(); enter(""); }
            if (e.key === "ArrowDown" && results) {
              e.preventDefault();
              document.querySelector<HTMLButtonElement>(".find-result button:not(:disabled)")?.focus();
            }
          }} />
        {text && <button aria-label="Clear search" onClick={() => { enter(""); field.current?.focus(); }} type="button"><X size={19} /></button>}
      </form>
      {scope === "library" && paused && <p className="find-note">Spotify is paused. You can still search your local library.</p>}
    </div>
    {!!seeds.length && <form className="blend" aria-label="Create a mix"
      onSubmit={e => { e.preventDefault(); if (!busy) mix(seeds, direction.trim()); }}>
      <div>{seeds.map(s => <button type="button" key={s.id} onClick={() => toggleSeed(s)}
        title={s.label} aria-label={`Remove ${s.label}`}><span>{s.label}</span><X size={14} /></button>)}</div>
      <label>
        <span>Mix direction (optional)</span>
        <input type="text" value={direction} onChange={e => setDirection(e.target.value)}
          maxLength={500} placeholder="More mellow, late-night R&B" autoComplete="off" enterKeyHint="go" />
      </label>
      <button className="btn btn--primary" disabled={busy} type="submit">
        <Sparkles size={16} /> Create mix
      </button>
    </form>}
    {!query && <>
      {!!history.length && <section>
        <div className="find-heading"><h2>Recent searches</h2><button onClick={() => setHistory([])}>Clear</button></div>
        <div className="recent-queries">{history.map(s =>
          <button key={s.scope + s.q} onClick={() => enter(s.q, s.scope)}><Clock3 size={15} />{s.q}</button>)}</div>
      </section>}
      <section>
        <div className="find-heading"><h2>Explore genres</h2></div>
        <div className="genre-grid">{genres.map(([id, name, prompt]) =>
          <button key={id} disabled={busy} onClick={() => onMix(prompt)} aria-label={`Start a ${name} mix`}>
            <img alt="" src={`/art/${id}.webp`} /><strong>{name}</strong><ArrowUpRight size={20} />
          </button>)}</div>
      </section>
    </>}
    {canSearch && <div className="find-filters" role="group" aria-label="Filter results">
      {(["all", ...types] as Filter[]).map(k =>
        <button key={k} aria-pressed={filter === k} onClick={() => setFilter(k)}>{filters[k]}</button>)}
    </div>}
    {canSearch && !results && (failed
      ? <div className="error-note" role="alert">Search is unavailable. <button onClick={() => setRetry(n => n + 1)}>Retry</button></div>
      : <div className="find-loading" role="status" aria-label="Searching"><span /><span /><span /></div>)}
    {results && <>
      {!shown.length && <div className="find-none" role="status">
        <h2>No {filter === "all" ? "matches" : filters[filter].toLowerCase()} for “{query}”</h2>
        {scope === "library" && <button className="btn btn--ghost" onClick={() => enter(text, "catalog")}>Search Deezer <ChevronRight size={16} /></button>}
        <button className="btn btn--primary" disabled={busy} onClick={() => { remember(); onMix(query); }}>Use as a playlist prompt</button>
      </div>}
      {shown.map(k => {
        const count = filter === "all" ? (k === "artists" ? 3 : 5) : 20;
        return <section key={k} className="find-section">
          <div className="find-heading"><h2>{filters[k]}</h2>
            {results[k].length > count && <button onClick={() => setFilter(k)}>See all</button>}
          </div>
          {k === "artists" && results.artists.slice(0, count).map(a =>
            <div key={a.name} className="find-result">
              <button className="find-item" onClick={() => { remember(); enter(a.name); setFilter("tracks"); }}>
                <Cover round size={50} src={a.image_url} alt="" /><strong>{a.name}</strong>
              </button>
              <button className="artist-mix" disabled={busy} onClick={() => mix([artistSeed(a.name)])}><Sparkles size={15} /> Mix</button>
              {seedButton(artistSeed(a.name))}
            </div>)}
          {k === "tracks" && results.tracks.slice(0, count).map(t =>
            <div className="find-result" key={t.key}>
              <button className="find-item" disabled={!t.has_preview && scope === "catalog"} onClick={() => {
                remember();
                if (t.has_preview) player.toggle(t, results.tracks);
                else enter(`${t.name} ${t.artist}`.slice(0, 200), "catalog");
              }} aria-label={t.has_preview ? `Toggle preview of ${t.name}` : scope === "library" ? `Find ${t.name} on Deezer` : `No preview for ${t.name}`}>
                <span className="find-art"><Cover size={50} src={t.image_url} alt="" />
                  {t.has_preview && (player.isCurrent(t) && player.playing ? <Pause size={17} /> : <Play size={17} />)}</span>
                <span><strong>{t.name}</strong><small>{t.artist}</small></span>
                {!t.has_preview && <small>{scope === "library" ? "Find on Deezer" : "No preview"}</small>}
              </button>
              {t.has_preview && player.current && <button className="find-action" title="Add to queue"
                aria-label={`Add ${t.name} to queue`} onClick={() => { player.enqueue(t); setNotice(`${t.name} added to queue`); }}><ListEnd size={18} /></button>}
              {seedButton(songSeed(t))}
            </div>)}
          {k === "playlists" && results.playlists.slice(0, count).map(p =>
            <div className="find-result" key={p.id}>
              <button className="find-item" onClick={() => { remember(); onOpen(p.id); }}>
                <Cover size={50} src={p.image_url} alt="" />
                <span><strong>{p.title}</strong><small>{p.saved ? "Saved" : "Recent"} · {p.count} songs</small></span>
                <ChevronRight size={18} />
              </button>
            </div>)}
        </section>;
      })}
    </>}
    {notice && <div className="find-toast" role="status">{notice}</div>}
  </div>;
}
