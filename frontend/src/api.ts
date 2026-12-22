export type Contributions = Record<string, number>;

export interface Track {
  pinned?: boolean;
  feedback_key?: string;
  key: string;
  name: string;
  artist: string;
  image_url: string | null;
  deezer_id: number | null;
  spotify_uri: string | null;
  has_preview: boolean;
  score?: number;
  features?: Record<string, number>;
  contributions?: Contributions;
  sources?: string[];
  tags?: string[];
  fits?: string[]; // what about it answers the request, in plain words
  known?: boolean;
  weight?: number;
}

export type StarterTrack = Pick<Track, "name" | "artist" | "deezer_id" | "spotify_uri" | "image_url">;

export interface MixStarters {
  starter_artists: string[];
  starter_tracks?: StarterTrack[];
  has_direction?: boolean;
}

export function mixContext({ starter_artists, starter_tracks, has_direction }: Partial<MixStarters> = {}) {
  return { starter_artists, starter_tracks, has_direction };
}

/** One thing Remi understood from a request, such as "Skip: Drake". */
export interface Heard {
  kind: "seed" | "mood" | "genre" | "energy" | "meta" | "skip";
  label: string;
  value: string;
}

export interface Intent {
  heard?: Heard[];
  reference_tracks?: { name: string; artist: string }[];
  seed_artists: string[];
  moods: string[];
  genres: string[];
  energy: string | null;
  length: number;
  discovery: number;
  exclude_artists: string[];
  title: string;
  raw_prompt: string;
}

export interface Job<R = unknown> {
  id: string;
  kind: string;
  status: "queued" | "running" | "done" | "error";
  progress: number;
  message: string;
  result: R | null;
  error: string | null;
  meta: { intent?: Intent; needs_match?: boolean };
}

export interface Status {
  guest?: boolean;
  multi_user?: boolean;
  session_tag?: string;
  engine: string;
  catalog: string;
  llm_parser: boolean;
  spotify_configured: boolean;
  logged_in: boolean;
  user: { id: string; name: string; image: string | null } | null;
  user_error: string | null;
  login: { status: "idle" | "waiting" | "done" | "error"; error: string | null; url: string | null };
  profile: { tracks: number; artists: number; synced_at: number | null };
}

export interface Taste {
  artists: { name: string; weight: number; image_url: string | null }[];
  tracks: Track[];
  genres: { genre: string; share: number }[];
  stats: { tracks: number; artists: number; synced_at: number | null };
}

export interface PlaylistResult {
  playlist_id?: string;
  intent?: Intent;
  tracks: Track[];
}

export interface ChangedMix {
  tracks: Track[];
  prompt: string;
  intent: Intent;
}

export interface LocalPlaylist extends Partial<MixStarters> {
  discovery?: number;
  spotify_id?: string;
  url?: string;
  id: string;
  title: string;
  description: string;
  tracks: Track[];
  saved: boolean;
  updated: number;
}

export interface SaveResult {
  url: string;
  id: string;
  saved: number;
  missing: string[];
}

// Bind writes to the session that mounted this document, never a later status refresh.
let sessionTag: string | undefined;
export function bindSession(tag: string) {
  sessionTag = tag;
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    if (r.status === 401 && sessionTag) window.location.reload();
    let msg = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* keep the status text */
    }
    throw new Error(msg);
  }
  return r.status === 204 ? undefined as T : r.json() as Promise<T>;
}

/** Browsers describe a lost connection as "Failed to fetch" or "Load failed". */
const send = (path: string, init: RequestInit) => fetch(path, init).catch((e: Error) => {
  throw e.name === "AbortError" ? e : new Error("Can’t reach Remi. Check that it’s running, then try again.");
});

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => send(path, {
    signal, headers: sessionTag ? { "X-Music-Session": sessionTag } : {},
  }).then((r) => handle<T>(r)),
  post: <T>(path: string, body: unknown = {}) =>
    send(path, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(sessionTag && path !== "/api/login" ? { "X-Music-Session": sessionTag } : {}),
      },
      body: JSON.stringify(body),
    }).then((r) => handle<T>(r)),
};

/** Start a background job and poll it until it finishes. */
export async function runJob<R>(
  path: string,
  body: unknown,
  onUpdate: (job: Job<R>) => void,
  signal?: { cancelled: boolean },
): Promise<R> {
  const { job_id } = await api.post<{ job_id: string }>(path, body);
  return pollJob(job_id, onUpdate, signal);
}

/** Resume an existing job without submitting another one. */
export async function pollJob<R>(
  jobId: string,
  onUpdate: (job: Job<R>) => void,
  signal?: { cancelled: boolean },
): Promise<R> {
  for (let attempt = 0; ; attempt++) {
    const job = await api.get<Job<R>>(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (signal?.cancelled) throw new Error("cancelled");
    onUpdate(job);
    if (job.status === "done") return job.result as R;
    if (job.status === "error") throw new Error(job.error || "Something went wrong");
    await new Promise((res) => setTimeout(res, attempt < 4 ? 180 : 400));
  }
}

/** Opens a song in Spotify without using the app's API requests. */
export function spotifyLink({ name, artist, spotify_uri }: Pick<Track, "name" | "artist" | "spotify_uri">) {
  const id = spotify_uri?.match(/^spotify:track:(\w+)$/)?.[1];
  return id ? `https://open.spotify.com/track/${id}`
    : `https://open.spotify.com/search/${encodeURIComponent(`${name} ${artist}`)}/tracks`;
}

export const previewSrc = (t: Track) => (t.deezer_id ? `/api/preview/${t.deezer_id}` : null);

export function timeAgo(ts: number | null): string {
  if (!ts) return "never";
  const s = Date.now() / 1000 - ts;
  if (s < 90) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}
