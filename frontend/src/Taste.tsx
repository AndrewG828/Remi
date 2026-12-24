import { useEffect, useLayoutEffect, useState } from "react";
import { Pause, Play, Plus, RefreshCw } from "lucide-react";
import { api, timeAgo, type Status, type Taste as TasteData } from "./api";
import { usePlayer } from "./player";
import { Library } from "./Library";
import { FeedbackList } from "./Feedback";
import { SpotifyUsage, type SyncMode, type useSpotifyUsage } from "./SpotifyUsage";
import { Cover, ErrorNote, pct } from "./ui";

const ARTIST_ROWS = 4;
const MAX_ARTISTS = ARTIST_ROWS * 7;

export function Taste({
  status,
  syncing,
  spotify,
  onSync,
  creating,
  loggingIn,
  onStartFrom,
  onLogin,
}: {
  status: Status | null;
  syncing?: SyncMode;
  spotify: ReturnType<typeof useSpotifyUsage>;
  onSync: (mode: SyncMode) => void;
  creating: boolean;
  loggingIn: boolean;
  onStartFrom: (prompt: string) => void;
  onLogin: () => void;
}) {
  const [data, setData] = useState<TasteData | null>(null);
  const [grid, setGrid] = useState<HTMLElement | null>(null);
  const [columns, setColumns] = useState(3);
  useLayoutEffect(() => {
    if (!grid) return;
    const measure = () => {
      setColumns(getComputedStyle(grid).gridTemplateColumns.split(" ").length);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(grid);
    return () => observer.disconnect();
  }, [grid]);
  const artistCount = columns * ARTIST_ROWS;
  const [error, setError] = useState<string | null>(null);
  const [filling, setFilling] = useState(false);
  const { toggle, isCurrent, playing } = usePlayer();

  const load = () => {
    setError(null);
    const url = `/api/taste?artists=${MAX_ARTISTS}`;
    api
      .get<TasteData>(`${url}&ready=true`)
      .then((ready) => {
        setData(ready);
        if (ready.complete) return;
        setFilling(true);
        void api.get<TasteData>(url).then(setData, () => {}).finally(() => setFilling(false));
      })
      .catch((e) => setError(e.message));
  };
  useEffect(load, []);

  const empty = data && data.stats.artists === 0;
  const firstSync = !(data?.stats ?? status?.profile)?.tracks;
  const busy = !!syncing || loggingIn || !!spotify.cooldown || (!spotify.usage && !spotify.failed);
  const maxShare = Math.max(...(data?.genres.map((g) => g.share) ?? [0]), 0.01);

  const actions = (
    <div className="view__tools taste-actions">
      {status?.logged_in ? (
        <>
          {!firstSync && (
            <button className="btn btn--primary" onClick={() => onSync("quick")} disabled={busy} data-testid="button-sync">
              <RefreshCw size={16} className={syncing === "quick" ? "spin" : ""} />
              {syncing === "quick" ? "Syncing" : "Quick sync"}
            </button>
          )}
          <button className={firstSync ? "btn btn--primary" : "btn btn--ghost"} onClick={() => onSync("full")}
            disabled={busy} data-testid="button-sync-full">
            {(firstSync || syncing === "full") && <RefreshCw size={16} className={syncing === "full" ? "spin" : ""} />}
            {syncing === "full" ? "Syncing" : "Full sync"}
          </button>
          {!status.multi_user && <button className="btn btn--ghost" onClick={onLogin} disabled={busy || !status.spotify_configured}
            data-testid="button-reconnect">
            {loggingIn ? "Waiting for Spotify" : "Reconnect Spotify"}
          </button>}
        </>
      ) : (
        <button className="btn btn--primary" onClick={onLogin} disabled={busy || !status?.spotify_configured}
          data-testid="button-taste-login">
          {loggingIn ? "Waiting for Spotify" : "Connect Spotify"}
        </button>
      )}
    </div>
  );

  const showIntro = empty && !error;
  const showUsageFirst = spotify.failed || spotify.cooldown || syncing;
  const preferences = (
    <section aria-labelledby="preferences-h" className="panel taste-preferences">
      <div className="section-head">
        <h2 id="preferences-h">Preferences</h2>
      </div>
      <FeedbackList key={status?.user?.id} />
    </section>
  );
  return (
    <div className="view taste-view">
      <div className="view__head">
        <div>
          <h1 className="view__title">Your taste</h1>
          {data && !empty && (
            <p className="view__sub">
              {data.stats.tracks.toLocaleString()} tracks · {data.stats.artists.toLocaleString()} artists · synced {timeAgo(data.stats.synced_at)}
            </p>
          )}
        </div>
        {!showIntro && actions}
      </div>
      {showUsageFirst && <SpotifyUsage {...spotify} />}
      {error && <ErrorNote message={error} onRetry={load} />}

      {!data && !error && (
        <div className="artists" aria-hidden ref={setGrid}>
          {Array.from({ length: artistCount }, (_, i) => (
            <div key={i} className="artist">
              <div className="skeleton skeleton--circle" />
              <div className="skeleton skeleton--line" style={{ width: "70%", margin: "10px auto 0" }} />
            </div>
          ))}
        </div>
      )}

      {showIntro && (
        <div className="listening-empty">
          <div className="record-art" aria-hidden="true">
            <svg viewBox="0 0 120 120" stroke="#172d39" strokeLinecap="round" strokeWidth="3"
              style={{ backgroundColor: "#9adcd2" }}>
              {[8, 14, 24, 19, 33, 41, 25, 17, 26, 38, 49, 40, 27, 20, 14, 20, 28, 17, 9].map((height, i) => (
                <path key={i} d={`M${6 + i * 6} ${60 - height}v${2 * height}`} />
              ))}
            </svg>
          </div>
          <h2>{syncing ? "Syncing your music" : "What’s on repeat?"}</h2>
          <p>{status && !status.spotify_configured
            ? "Set up Spotify to connect your account and see your top artists, genres and songs."
            : status?.logged_in
              ? "A full sync brings your top artists, genres and most-played songs here. After that, use Quick sync to update them."
              : "Connect Spotify and sync your music to see your top artists, genres and most-played songs."}</p>
          {actions}
        </div>
      )}

      {data && !empty && (
        <>
          <section aria-labelledby="top-artists-h">
            <div className="section-head">
              <h2 id="top-artists-h">Top artists</h2>
              <span className="section-head__hint">{creating ? "A playlist is already being created" : "Choose an artist to start a playlist"}</span>
            </div>
            <ol className="artists" ref={setGrid}>
              {data.artists.slice(0, artistCount).map((a, i) => (
                <li key={a.name} className="artist">
                  <button className="artist__btn" disabled={creating} onClick={() => onStartFrom(`${a.name} vibes`)} data-testid={`button-artist-${i}`}>
                    <div className="artist__img">
                      <Cover src={a.image_url} alt="" round pending={filling} />
                      <span className="artist__rank mono">{i + 1}</span>
                      <span className="artist__go" aria-hidden>
                        <Plus size={18} />
                      </span>
                    </div>
                    <span className="artist__name">{a.name}</span>
                    <span className="meter meter--center" aria-label={`Affinity ${pct(a.weight)}`}>
                      <span style={{ width: `${Math.max(4, a.weight * 100)}%` }} />
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          </section>

          <div className="taste-split">
            <section aria-labelledby="top-tracks-h" className="panel">
              <div className="section-head">
                <h2 id="top-tracks-h">Most played</h2>
              </div>
              <ol className="mini-tracks">
                {data.tracks.map((t, i) => {
                  const on = isCurrent(t) && playing;
                  return (
                    <li key={t.key} className={`mini ${isCurrent(t) ? "mini--current" : ""}`}>
                      <span className="mini__n mono">{i + 1}</span>
                      <div className="track__art">
                        <Cover src={t.image_url} alt="" size={40} pending={filling} />
                        {t.has_preview && (
                          <button
                            className={`play-overlay ${on ? "play-overlay--on" : ""}`}
                            onClick={() => toggle(t, data.tracks)}
                            aria-label={on ? `Pause ${t.name}` : `Play preview of ${t.name}`}
                            data-testid={`button-taste-play-${i}`}
                          >
                            {on ? <Pause size={16} /> : <Play size={16} />}
                          </button>
                        )}
                      </div>
                      <div className="track__text">
                        <div className="track__name">{t.name}</div>
                        <div className="track__artist">
                          <span>{t.artist}</span>
                        </div>
                      </div>
                    </li>
                  );
                })}
              </ol>
            </section>
            {preferences}
            <section aria-labelledby="genres-h" className="panel taste-genres">
              <div className="section-head">
                <h2 id="genres-h">Genre mix</h2>
              </div>
              <ul className="genres" aria-busy={filling}>
                {filling && !data.genres.length && Array.from({ length: 6 }, (_, i) => (
                  <li key={i} className="skeleton skeleton--line" aria-hidden />
                ))}
                {data.genres.map((g) => (
                  <li key={g.genre} className="genre">
                    <div className="genre__row">
                      <span className="genre__name">{g.genre}</span>
                      <span className="mono genre__pct">{pct(g.share)}</span>
                    </div>
                    <span className="meter meter--thick" aria-hidden>
                      <span style={{ width: `${(g.share / maxShare) * 100}%` }} />
                    </span>
                  </li>
                ))}
              </ul>
              <p className="panel__foot">From the album genres of your top artists, weighted by how much you play them.</p>
            </section>
          </div>
        </>
      )}
      {(showIntro || error) && preferences}
      {status?.user && <Library key={`library:${status.user.id}`} />}
      <div className="taste-sync">
        {status?.logged_in && !firstSync && (
          <p>Quick sync checks your last 50 plays and new saves once a day while Remi is open, or when you return. Full sync also updates rankings and reflects removals.</p>
        )}
        {!showUsageFirst && <SpotifyUsage {...spotify} />}
      </div>
    </div>
  );
}
