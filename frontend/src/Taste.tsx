import { useEffect, useState } from "react";
import { Pause, Play, RefreshCw, Sparkles } from "lucide-react";
import { api, timeAgo, type Status, type Taste as TasteData } from "./api";
import { usePlayer } from "./player";
import { Library } from "./Library";
import { SpotifyUsage, type SyncMode, type useSpotifyUsage } from "./SpotifyUsage";
import { Cover, ErrorNote, pct } from "./ui";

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
  const [error, setError] = useState<string | null>(null);
  const { toggle, isCurrent, playing } = usePlayer();

  const load = () => {
    setError(null);
    api
      .get<TasteData>("/api/taste")
      .then(setData)
      .catch((e) => setError(e.message));
  };
  useEffect(load, []);

  const empty = data && data.stats.artists === 0;
  const firstSync = !(data?.stats ?? status?.profile)?.tracks;
  const busy = !!syncing || loggingIn || !!spotify.cooldown || (!spotify.usage && !spotify.failed);
  const maxShare = Math.max(...(data?.genres.map((g) => g.share) ?? [0]), 0.01);

  return (
    <div className="view">
      <div className="view__head">
        <div>
          <h1 className="view__title">Your taste</h1>
          <p className="view__sub">
            {data ? (
              <>
                <span className="mono">{data.stats.tracks.toLocaleString()}</span> tracks · <span className="mono">{data.stats.artists.toLocaleString()}</span>{" "}
                artists · synced {timeAgo(data.stats.synced_at)}
              </>
            ) : (
              "Built from your Spotify top tracks, recent plays and saved songs."
            )}
          </p>
        </div>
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
              <button className="btn btn--ghost" onClick={onLogin} disabled={busy || !status.spotify_configured}
                data-testid="button-reconnect">
                {loggingIn ? "Waiting for Spotify" : "Reconnect Spotify"}
              </button>
            </>
          ) : (
            <button className="btn btn--primary hide-narrow" onClick={onLogin} disabled={busy || !status?.spotify_configured}
              data-testid="button-taste-login">
              Connect Spotify
            </button>
          )}
        </div>
      </div>

      <div className="taste-sync">
        {status?.logged_in && <p>{firstSync
          ? "Start with a Full sync to build your taste profile. Quick sync will be available afterward."
          : "Quick sync checks your last 50 plays and new saves every 6 hours while the app is open, or when you return if overdue. Full sync also updates rankings and reflects removals."}</p>}
        <SpotifyUsage {...spotify} />
      </div>
      {status?.user && <Library key={status.user.id} />}
      {error && <ErrorNote message={error} onRetry={load} />}

      {!data && !error && (
        <div className="artists" aria-hidden>
          {Array.from({ length: 12 }, (_, i) => (
            <div key={i} className="artist">
              <div className="skeleton skeleton--circle" />
              <div className="skeleton skeleton--line" style={{ width: "70%", margin: "10px auto 0" }} />
            </div>
          ))}
        </div>
      )}

      {empty && !syncing && (
        <div className="empty">
          <h3>Nothing synced yet</h3>
          <p>Run a Full sync to see your top artists, genres and most-played songs here.</p>
        </div>
      )}

      {data && !empty && (
        <>
          <section aria-labelledby="top-artists-h">
            <div className="section-head">
              <h2 id="top-artists-h">Top artists</h2>
              <span className="section-head__hint">{creating ? "A playlist is already being created" : "Tap one to start a playlist from it"}</span>
            </div>
            <ol className="artists">
              {data.artists.map((a, i) => (
                <li key={a.name} className="artist">
                  <button className="artist__btn" disabled={creating} onClick={() => onStartFrom(`${a.name} vibes`)} data-testid={`button-artist-${i}`}>
                    <div className="artist__img">
                      <Cover src={a.image_url} alt="" round />
                      <span className="artist__rank mono">{i + 1}</span>
                      <span className="artist__go" aria-hidden>
                        <Sparkles size={16} />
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
                        <Cover src={t.image_url} alt="" size={40} />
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
            <section aria-labelledby="genres-h" className="panel">
              <div className="section-head">
                <h2 id="genres-h">Genre mix</h2>
              </div>
              <ul className="genres">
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
    </div>
  );
}
