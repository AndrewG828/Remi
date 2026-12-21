import { useEffect, useState } from "react";
import { ArrowUpRight, Search } from "lucide-react";
import { api } from "./api";

type Row = { uri: string; title: string; subtitle: string; kind: string; ranks: Record<string, number> };
type Snapshot = { date: string; rows: Row[] };
const lists = [
  ["track", "All tracks"], ["saved", "Saved songs"], ["recent", "Recent plays"],
  ["tracks-short_term", "Top tracks · short term"], ["tracks-medium_term", "Top tracks · medium term"],
  ["tracks-long_term", "Top tracks · long term"], ["artist", "All artists"],
  ["artists-short_term", "Top artists · short term"], ["artists-medium_term", "Top artists · medium term"],
  ["artists-long_term", "Top artists · long term"],
];

export function Library() {
  const [data, setData] = useState<Snapshot | null>(null);
  const [list, setList] = useState("track");
  const [q, setQ] = useState("");
  const [limit, setLimit] = useState(12);
  useEffect(() => {
    let active = true;
    api.get<Snapshot | null>("/api/library").then(d => { if (active) setData(d); }).catch(() => setData(null));
    return () => { active = false; };
  }, []);
  if (!data?.rows.length) return null;
  const rows = data.rows.filter(r => (r.kind === list || r.ranks[list]) &&
    (r.title + " " + r.subtitle).toLowerCase().includes(q.trim().toLowerCase()));
  if (list !== "track" && list !== "artist") rows.sort((a, b) => a.ranks[list] - b.ranks[list]);
  return (
    <details className="library">
      <summary>Spotify snapshot <span>{data.rows.filter(r => r.kind === "track").length.toLocaleString()} track IDs · {data.rows.filter(r => r.kind === "artist").length} top artists</span></summary>
      <p>Local snapshot · {data.date} · Create counts tracks here and in your latest sync as familiar.</p>
      <div className="library-tools">
        <label><Search size={17} /><input type="search" aria-label="Search Spotify library"
          placeholder="Search tracks, artists or albums" value={q}
          onChange={e => { setQ(e.target.value); setLimit(12); }} /></label>
        <select aria-label="Library list" value={list} onChange={e => { setList(e.target.value); setLimit(12); }}>
          {lists.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
        </select>
      </div>
      <p role="status">{rows.length ? rows.length.toLocaleString() + " results · Open in Spotify" : "No matches. Try another name or list."}</p>
      {rows.slice(0, limit).map(r => (
        <a key={r.uri} href={"https://open.spotify.com/" + r.uri.slice(8).replace(":", "/")}
          target="_blank" rel="noopener noreferrer">
          <div className="track__text"><div className="track__name">{r.title}</div>
            <div className="track__artist">{r.subtitle}</div></div>
          <ArrowUpRight size={17} />
        </a>
      ))}
      {limit < rows.length && <button className="btn btn--ghost" onClick={() => setLimit(limit + 24)}>Show more</button>}
    </details>
  );
}
