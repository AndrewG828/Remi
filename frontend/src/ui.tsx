import { useState } from "react";
import { Disc3 } from "lucide-react";
import type { Job } from "./api";

export type JobProgress = Pick<Job, "progress" | "message">;

/** Album art with a designed fallback when there's no image or it fails to load. */
export function Cover({
  src,
  alt,
  size,
  round = false,
  pending = false,
  className = "",
}: {
  src: string | null | undefined;
  alt: string;
  size?: number;
  round?: boolean;
  pending?: boolean;
  className?: string;
}) {
  const [settled, setSettled] = useState<{ src: string; failed: boolean } | null>(null);
  const style = size ? { width: size, height: size } : undefined;
  const cls = `cover ${round ? "cover--round" : ""} ${className}`;
  if (!src && pending) {
    return <div className={`${cls} cover--loading`} style={style} aria-hidden />;
  }
  if (!src || (settled?.src === src && settled.failed)) {
    return (
      <div className={`${cls} cover--empty`} style={style} role="img" aria-label={alt || "No artwork"}>
        <Disc3 size={size ? Math.max(14, size * 0.4) : 28} aria-hidden />
      </div>
    );
  }
  return (
    <img
      key={src}
      className={`${cls} ${settled?.src === src ? "" : "cover--loading"}`}
      style={style}
      src={src}
      alt={alt}
      loading="lazy"
      decoding="async"
      onLoad={() => setSettled({ src, failed: false })}
      onError={() => setSettled({ src, failed: true })}
    />
  );
}

export function Progress({ value, message, label }: { value: number; message: string; label?: string }) {
  const percent = Math.round(value * 100);
  return (
    <div className="progress" data-testid="status-progress">
      <div className="progress__row">
        <span className="progress__msg" role="status">
          {label && <strong>{label}</strong>}
          <span>{message}</span>
        </span>
        <span className="mono progress__pct" aria-hidden>{percent}%</span>
      </div>
      <div className="progress__track" role="progressbar" aria-label={label ?? message} aria-valuenow={percent}>
        <div className="progress__fill" style={{ width: `${Math.max(3, value * 100)}%` }} />
      </div>
    </div>
  );
}

export function SkeletonRows({ n = 8 }: { n?: number }) {
  return (
    <div className="skeleton-list" aria-hidden>
      {Array.from({ length: n }, (_, i) => (
        <div className="skeleton-row" key={i} style={{ ["--delay" as string]: `${i * 55}ms` }}>
          <span className="skeleton skeleton--index" />
          <div className="skeleton skeleton--art" />
          <div className="skeleton-row__text">
            <div className="skeleton skeleton--line" style={{ width: `${40 + ((i * 17) % 35)}%` }} />
            <div className="skeleton skeleton--line skeleton--short" style={{ width: `${20 + ((i * 11) % 20)}%` }} />
          </div>
          <span className="skeleton skeleton--meta" />
          <span className="skeleton skeleton--action" />
        </div>
      ))}
    </div>
  );
}

export function ErrorNote({ message, onRetry, children }: {
  message: string;
  onRetry?: () => void;
  children?: React.ReactNode;
}) {
  return (
    <div className={children ? "error-note error-note--actions" : "error-note"} role="alert" data-testid="status-error">
      <span>{message}</span>
      {onRetry && (
        <button className="btn btn--ghost btn--sm" onClick={onRetry}>
          Try again
        </button>
      )}
      {children}
    </div>
  );
}

export const pct = (x: number) => `${Math.round(x * 100)}%`;
