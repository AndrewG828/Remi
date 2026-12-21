import { useState } from "react";
import { Disc3 } from "lucide-react";

/** Album art with a designed fallback when there's no image or it fails to load. */
export function Cover({
  src,
  alt,
  size,
  round = false,
  className = "",
}: {
  src: string | null | undefined;
  alt: string;
  size?: number;
  round?: boolean;
  className?: string;
}) {
  const [failed, setFailed] = useState(false);
  const style = size ? { width: size, height: size } : undefined;
  const cls = `cover ${round ? "cover--round" : ""} ${className}`;
  if (!src || failed) {
    return (
      <div className={`${cls} cover--empty`} style={style} role="img" aria-label={alt || "No artwork"}>
        <Disc3 size={size ? Math.max(14, size * 0.4) : 28} aria-hidden />
      </div>
    );
  }
  return (
    <img
      className={cls}
      style={style}
      src={src}
      alt={alt}
      loading="lazy"
      decoding="async"
      onError={() => setFailed(true)}
    />
  );
}

export function Progress({ value, message }: { value: number; message: string }) {
  return (
    <div className="progress" role="status" data-testid="status-progress">
      <div className="progress__row">
        <span className="progress__msg">{message}</span>
        <span className="mono progress__pct">{Math.round(value * 100)}%</span>
      </div>
      <div className="progress__track">
        <div className="progress__fill" style={{ width: `${Math.max(3, value * 100)}%` }} />
      </div>
    </div>
  );
}

export function SkeletonRows({ n = 8 }: { n?: number }) {
  return (
    <div className="skeleton-list" aria-hidden>
      {Array.from({ length: n }, (_, i) => (
        <div className="skeleton-row" key={i}>
          <div className="skeleton skeleton--art" />
          <div className="skeleton-row__text">
            <div className="skeleton skeleton--line" style={{ width: `${40 + ((i * 17) % 35)}%` }} />
            <div className="skeleton skeleton--line skeleton--short" style={{ width: `${20 + ((i * 11) % 20)}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function ErrorNote({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="error-note" role="alert" data-testid="status-error">
      <span>{message}</span>
      {onRetry && (
        <button className="btn btn--ghost btn--sm" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

export const pct = (x: number) => `${Math.round(x * 100)}%`;
