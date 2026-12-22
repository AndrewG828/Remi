import { useEffect, useRef, useState } from "react";
import { api, type Track } from "./api";

export type Results = {
  artists: { name: string; image_url: string | null }[];
  tracks: Track[];
  playlists: { id: string; title: string; image_url: string | null; count: number; saved: boolean }[];
};
type Kind = "library" | "tracks" | "artists";
type Entry = { key: string; data?: Results; failed?: boolean };

// Each half can finish, fail or be retried without interrupting the other.
function useLookup(query: string, kind: Kind) {
  const catalog = kind !== "library";
  const key = query.normalize("NFC").toLowerCase();
  const [entry, setEntry] = useState<Entry>();
  const [attempt, setAttempt] = useState(0);
  const flush = useRef<(() => void) | undefined>();
  // Per mounted account, memory only. Never cache mutable private library results.
  const cache = useRef(new Map<string, { data: Results; expires: number }>());

  useEffect(() => {
    if (!key) { setEntry(undefined); return; }
    const recent = cache.current.get(key);
    if (recent && recent.expires > Date.now()) {
      setEntry({ key, data: recent.data });
      return;
    }
    setEntry({ key });
    const abort = new AbortController();
    const timer = window.setTimeout(load, catalog ? (query.length < 3 ? 260 : 145) : 45);
    async function load() {
      window.clearTimeout(timer);
      flush.current = undefined;
      const params = new URLSearchParams({ q: query, scope: catalog ? "catalog" : "library" });
      if (catalog) params.set("kind", kind);
      try {
        const data = await api.get<Results>(`/api/search?${params}`, abort.signal);
        if (abort.signal.aborted) return;
        if (catalog) {
          const items = cache.current;
          items.delete(key);
          if (items.size >= 32) items.delete(items.keys().next().value!);
          items.set(key, { data, expires: Date.now() + 120_000 });
        }
        setEntry({ key, data });
      } catch {
        if (!abort.signal.aborted) setEntry({ key, failed: true });
      }
    }
    flush.current = load;
    return () => {
      window.clearTimeout(timer);
      abort.abort();
      flush.current = undefined;
    };
  }, [query, key, kind, catalog, attempt]);

  const current = key && entry?.key === key ? entry : undefined;
  return {
    data: current?.data,
    pending: !!key && !current?.failed && !current?.data,
    failed: current?.failed,
    submit: () => flush.current?.(),
    retry: () => { if (current?.failed) setAttempt(n => n + 1); },
  };
}

export function useMusicSearch(text: string, scope: "library" | "catalog",
                               filter: "all" | "tracks" | "artists" | "playlists") {
  const query = text.replace(/\s+/g, " ");
  const library = useLookup(scope === "library" ? query : "", "library");
  const songs = useLookup(scope === "catalog" && filter !== "artists" ? query : "", "tracks");
  const artists = useLookup(scope === "catalog" && filter !== "tracks" ? query : "", "artists");
  const lookups = [library, songs, artists];
  const results = library.data ?? (songs.data || artists.data ? {
    tracks: songs.data?.tracks ?? [], artists: artists.data?.artists ?? [], playlists: [],
  } : undefined);
  const failed = library.failed || (artists.failed && songs.failed) ? "Search is unavailable."
    : songs.failed ? "Songs are unavailable." : artists.failed ? "Artists are unavailable." : null;
  return {
    results, failed, pending: lookups.some(l => l.pending),
    retry: () => lookups.forEach(l => l.retry()),
    submit: () => lookups.forEach(l => l.submit()),
  };
}
