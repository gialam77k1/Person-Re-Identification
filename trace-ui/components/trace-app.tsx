"use client";

import { FormEvent, useCallback, useEffect, useRef, useState } from "react";

type SystemStatus = {
  status: string;
  synchronized: boolean;
  runtime_is_champion: boolean;
  runtime_release: string | null;
  registry_release: string | null;
  registry_version: string | null;
  gallery_release: string | null;
  gallery_state: string;
  gallery_error: string | null;
  progress: number;
  processed: number;
  total: number;
  gallery: { images: number; identities: number; cameras: number };
  message: string;
  warnings: string[];
};

type Appearance = {
  matched: true;
  id: string;
  identity_id: string;
  display_name: string;
  camera_id: number;
  captured_at: string;
  similarity: number;
};

type EmptyCameraResult = {
  camera_id: number;
  matched: false;
};

type CameraResult = Appearance | EmptyCameraResult;

type Candidate = {
  identity_id: string;
  display_name: string;
  similarity: number;
  evidence_occurrence_id: string;
};

type SearchResult = {
  matched: boolean;
  threshold: number;
  query_model_release: string;
  gallery_model_release: string;
  version_synchronized: boolean;
  compatibility_mode: boolean;
  warning: string | null;
  best_match: Candidate | null;
  candidates: Candidate[];
  appearances: Appearance[];
  camera_results: CameraResult[];
};

function today() {
  return new Date().toISOString().slice(0, 10);
}

function percent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatTime(value: string) {
  return new Intl.DateTimeFormat("vi-VN", {
    weekday: "short",
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(value));
}

async function errorMessage(response: Response) {
  try {
    const payload = await response.json();
    return typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
  } catch {
    return `HTTP ${response.status}`;
  }
}

export function TraceApp() {
  const [view, setView] = useState<"search" | "gallery">("search");
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [statusError, setStatusError] = useState("");
  const [query, setQuery] = useState<File | null>(null);
  const [queryPreview, setQueryPreview] = useState("");
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [result, setResult] = useState<SearchResult | null>(null);
  const [galleryFiles, setGalleryFiles] = useState<File[]>([]);
  const [weekStart, setWeekStart] = useState(today());
  const [identityLimit, setIdentityLimit] = useState(50);
  const [seed, setSeed] = useState(42);
  const [importing, setImporting] = useState(false);
  const [importMessage, setImportMessage] = useState("");
  const [importError, setImportError] = useState("");
  const folderInput = useRef<HTMLInputElement>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const response = await fetch("/backend/status", { cache: "no-store" });
      if (!response.ok) throw new Error(await errorMessage(response));
      setStatus(await response.json());
      setStatusError("");
    } catch (error) {
      setStatusError(error instanceof Error ? error.message : "Không đọc được trạng thái hệ thống");
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const timer = window.setInterval(() => void refreshStatus(), 5000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  useEffect(() => {
    if (!query) {
      setQueryPreview("");
      return;
    }
    const url = URL.createObjectURL(query);
    setQueryPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [query]);

  useEffect(() => {
    folderInput.current?.setAttribute("webkitdirectory", "");
    folderInput.current?.setAttribute("directory", "");
  }, [view]);

  async function submitSearch(event: FormEvent) {
    event.preventDefault();
    if (!query) return;
    setSearching(true);
    setSearchError("");
    setResult(null);
    const form = new FormData();
    form.append("image", query, query.name);
    try {
      const response = await fetch("/backend/search", { method: "POST", body: form });
      if (!response.ok) throw new Error(await errorMessage(response));
      setResult(await response.json());
    } catch (error) {
      setSearchError(error instanceof Error ? error.message : "Tìm kiếm thất bại");
    } finally {
      setSearching(false);
    }
  }

  async function importGallery(event: FormEvent) {
    event.preventDefault();
    if (!galleryFiles.length) return;
    setImporting(true);
    setImportError("");
    setImportMessage("");
    const form = new FormData();
    for (const file of galleryFiles) {
      const relative = file.webkitRelativePath || file.name;
      form.append("files", file, relative);
    }
    const queryString = new URLSearchParams({
      week_start: weekStart,
      identity_limit: String(identityLimit),
      min_images: "4",
      max_images: "8",
      seed: String(seed),
    });
    try {
      const response = await fetch(`/backend/gallery/import?${queryString}`, {
        method: "POST",
        body: form,
      });
      if (!response.ok) throw new Error(await errorMessage(response));
      const payload = await response.json();
      setImportMessage(
        `Đã nhận ${payload.images} ảnh của ${payload.identities} identity. Gallery đang được embedding bằng champion.`,
      );
      await refreshStatus();
    } catch (error) {
      setImportError(error instanceof Error ? error.message : "Không thể nhập gallery");
    } finally {
      setImporting(false);
    }
  }

  const statusTone = status?.synchronized
    ? "ok"
    : status?.gallery_state === "RUNNING" || status?.gallery_state === "PENDING"
      ? "working"
      : "warning";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <div className="brand-mark">R</div>
          <div>
            <p className="brand-name">ReID Trace</p>
            <p className="brand-subtitle">Cross-Camera Person Search</p>
          </div>
        </div>
        <div className={`champion-state champion-state--${statusTone}`}>
          <span className="status-dot" />
          <div>
            <strong>
              {status?.synchronized
                ? "Champion synchronized"
                : status?.gallery_state === "RUNNING"
                  ? "Gallery is updating"
                  : "Compatibility mode"}
            </strong>
            <span>{status?.runtime_release ?? "Runtime unavailable"}</span>
          </div>
        </div>
      </header>

      <nav className="view-tabs" aria-label="Chức năng ReID Trace">
        <button className={view === "search" ? "active" : ""} onClick={() => setView("search")}>
          Tìm người
        </button>
        <button className={view === "gallery" ? "active" : ""} onClick={() => setView("gallery")}>
          Gallery mô phỏng
        </button>
      </nav>

      {statusError && <div className="alert alert--error">Không kết nối được Trace API: {statusError}</div>}
      {status && !status.synchronized && (
        <div className="alert alert--warning">
          <div>
            <strong>{status.message}</strong>
            <p>
              Runtime: {status.runtime_release ?? "—"} · Gallery: {status.gallery_release ?? "—"}
            </p>
          </div>
          {status.total > 0 && (
            <div className="progress-copy">
              <span>{Math.round(status.progress * 100)}%</span>
              <small>{status.processed}/{status.total} ảnh</small>
            </div>
          )}
        </div>
      )}
      {status?.gallery_state === "FAILED" && status.gallery_error && (
        <div className="alert alert--error">Gallery re-index thất bại: {status.gallery_error}</div>
      )}

      <main>
        {view === "search" ? (
          <div className="search-layout">
            <section className="surface query-panel">
              <div className="section-heading">
                <p className="eyebrow">Person query</p>
                <h1>Tìm lịch sử xuất hiện</h1>
                <p>Chọn một ảnh rõ người cần tìm. Model champion sẽ đối chiếu với gallery của tuần mô phỏng.</p>
              </div>
              <form onSubmit={submitSearch}>
                <label className={`query-dropzone ${queryPreview ? "has-image" : ""}`}>
                  <input
                    type="file"
                    accept="image/jpeg,image/png"
                    onChange={(event) => setQuery(event.target.files?.[0] ?? null)}
                  />
                  {queryPreview ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={queryPreview} alt="Ảnh query đã chọn" />
                  ) : (
                    <div className="dropzone-copy">
                      <span className="dropzone-icon">+</span>
                      <strong>Chọn ảnh JPG hoặc PNG</strong>
                      <span>Ảnh chỉ được dùng cho truy vấn hiện tại</span>
                    </div>
                  )}
                </label>
                {query && <p className="file-name">{query.name}</p>}
                <button className="primary-button" type="submit" disabled={!query || searching}>
                  {searching ? "Đang trích xuất embedding…" : "Tìm kiếm trong gallery"}
                </button>
              </form>
              {searchError && <div className="inline-error">{searchError}</div>}
            </section>

            <section className="surface result-panel" aria-live="polite">
              {!result ? (
                <div className="empty-result">
                  <div className="scan-orbit"><span /></div>
                  <h2>Chưa có truy vấn</h2>
                  <p>Kết quả identity, camera và timeline trong một tuần sẽ hiển thị tại đây.</p>
                </div>
              ) : (
                <>
                  {result.compatibility_mode && (
                    <div className="compatibility-notice">
                      Kết quả tạm thời: query {result.query_model_release} đang tìm trên gallery {result.gallery_model_release}.
                    </div>
                  )}
                  <div className="match-summary">
                    <div>
                      <p className="eyebrow">Search outcome</p>
                      <h2>{result.matched ? result.best_match?.display_name : "Không tìm thấy người phù hợp"}</h2>
                      <p>
                        {result.matched
                          ? `Ảnh giống nhất theo từng camera; ${result.appearances.length}/6 camera có kết quả đạt ngưỡng.`
                          : `Không candidate nào vượt ngưỡng ${percent(result.threshold)}.`}
                      </p>
                    </div>
                    {result.best_match && (
                      <div className="score-ring">
                        <strong>{percent(result.best_match.similarity)}</strong>
                        <span>similarity</span>
                      </div>
                    )}
                  </div>

                  <div className="camera-results" aria-label="Kết quả theo 6 camera">
                      {result.camera_results.map((item) => (
                        item.matched ? (
                          <article className="appearance" key={item.camera_id}>
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={`/backend/gallery/images/${item.id}`} alt={`${item.display_name} tại camera ${item.camera_id}`} />
                            <div>
                              <span className="camera-badge">Camera {item.camera_id}</span>
                              <strong className="camera-score">{percent(item.similarity)}</strong>
                              <time>{formatTime(item.captured_at)}</time>
                            </div>
                          </article>
                        ) : (
                          <article className="appearance appearance--empty" key={item.camera_id}>
                            <div className="camera-empty-frame" aria-label={`Camera ${item.camera_id} không có kết quả`}>
                              <span>Không có ảnh đạt ngưỡng</span>
                            </div>
                            <div>
                              <span className="camera-badge">Camera {item.camera_id}</span>
                              <time>Không ghi nhận</time>
                            </div>
                          </article>
                        )
                      ))}
                  </div>

                  {result.candidates.length > 0 && (
                    <div className="candidate-row">
                      <span>Top candidates</span>
                      {result.candidates.map((candidate, index) => (
                        <div key={candidate.identity_id}>
                          <b>#{index + 1} {candidate.display_name}</b>
                          <em>{percent(candidate.similarity)}</em>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </section>
          </div>
        ) : (
          <div className="gallery-layout">
            <section className="surface gallery-import">
              <div className="section-heading">
                <p className="eyebrow">Gallery simulator</p>
                <h1>Tạo tuần camera giả lập</h1>
                <p>Chọn thư mục ảnh có manifest. Hệ thống lấy mẫu identity đa camera, chuẩn hóa camera 1–6 và sinh timeline hợp lý.</p>
              </div>
              <form onSubmit={importGallery} className="gallery-form">
                <label className="folder-picker">
                  <input
                    ref={folderInput}
                    type="file"
                    multiple
                    onChange={(event) => setGalleryFiles(Array.from(event.target.files ?? []))}
                  />
                  <span className="folder-icon">▤</span>
                  <strong>{galleryFiles.length ? `${galleryFiles.length} tệp đã chọn` : "Chọn thư mục gallery nguồn"}</strong>
                  <small>Thư mục nên có manifest.json và ảnh JPG/PNG</small>
                </label>
                <div className="form-grid">
                  <label>
                    <span>Tuần bắt đầu</span>
                    <input type="date" value={weekStart} onChange={(event) => setWeekStart(event.target.value)} required />
                  </label>
                  <label>
                    <span>Số identity tối đa</span>
                    <input type="number" min="1" max="500" value={identityLimit} onChange={(event) => setIdentityLimit(Number(event.target.value))} />
                  </label>
                  <label>
                    <span>Random seed</span>
                    <input type="number" min="0" value={seed} onChange={(event) => setSeed(Number(event.target.value))} />
                  </label>
                </div>
                <button className="primary-button" type="submit" disabled={!galleryFiles.length || importing}>
                  {importing ? "Đang tải gallery…" : "Tạo gallery mô phỏng"}
                </button>
              </form>
              {importMessage && <div className="inline-success">{importMessage}</div>}
              {importError && <div className="inline-error">{importError}</div>}
            </section>

            <aside className="surface gallery-status">
              <p className="eyebrow">Active gallery</p>
              <h2>{status?.gallery_state ?? "EMPTY"}</h2>
              <div className="gallery-metrics">
                <div><strong>{status?.gallery.identities ?? 0}</strong><span>Identity</span></div>
                <div><strong>{status?.gallery.images ?? 0}</strong><span>Ảnh</span></div>
                <div><strong>{status?.gallery.cameras ?? 0}/6</strong><span>Camera</span></div>
              </div>
              <dl className="lineage-list">
                <div><dt>MLflow champion</dt><dd>{status?.registry_release ?? "—"}</dd></div>
                <div><dt>Inference runtime</dt><dd>{status?.runtime_release ?? "—"}</dd></div>
                <div><dt>Gallery embeddings</dt><dd>{status?.gallery_release ?? "—"}</dd></div>
              </dl>
              {status?.gallery_state === "RUNNING" && (
                <div className="index-progress">
                  <div><span>Re-indexing</span><b>{Math.round(status.progress * 100)}%</b></div>
                  <div className="progress-track"><span style={{ width: `${status.progress * 100}%` }} /></div>
                </div>
              )}
              <p className="retention-note">Ảnh gốc được giữ trong MinIO. Khi champion thay đổi, gallery tự tạo embedding mới; người dùng không cần upload lại.</p>
            </aside>
          </div>
        )}
      </main>
    </div>
  );
}
