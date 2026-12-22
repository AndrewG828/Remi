import { useEffect, useMemo, useState } from "react";
import { api, type Track } from "./api";

type Details = Record<string, Partial<Pick<Track, "image_url" | "deezer_id" | "has_preview">>>;

/** Fetch the first covers first. Keep display updates independent from draft edits. */
export function useArtwork(input: Track[], id?: string) {
  const [extra, setExtra] = useState<Details>({});
  useEffect(() => {
    const missing = input.filter(t => (!t.image_url || !t.deezer_id) && !extra[t.key]);
    if (!missing.length) return;
    let live = true;
    const timer = window.setTimeout(async () => {
      const batch = missing.slice(0, 3);
      const result = await api.post<Details>("/api/artwork", { id, tracks: batch }).catch((): Details => ({}));
      if (!live) return;
      setExtra(old => {
        const next = { ...old };
        for (const t of batch) next[t.key] = result[t.key] ?? {};
        return next;
      });
    }, 0);
    return () => { live = false; window.clearTimeout(timer); };
  }, [input, id, extra]);
  const tracks = useMemo(() => input.map(t => {
    const update = extra[t.key];
    if (!update) return t;
    return { ...t, image_url: t.image_url || update.image_url || null,
      deezer_id: t.deezer_id || update.deezer_id || null,
      has_preview: t.has_preview || !!update.has_preview };
  }), [input, extra]);
  return { tracks, pending: (t: Track) => !t.image_url && !extra[t.key] };
}
