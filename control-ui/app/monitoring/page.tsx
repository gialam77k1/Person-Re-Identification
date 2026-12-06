import { MetricCard } from "@/components/metric-card";
import { PageHeader } from "@/components/page-header";
import { getOverview, getServices } from "@/lib/api";

export const dynamic = "force-dynamic";

export default async function MonitoringPage() {
  const [overview, services] = await Promise.all([getOverview(), getServices()]);
  const grafana = services.find((service) => service.name === "Grafana");
  const servingRelease = overview.alignment?.serving_release ?? overview.model?.release_id ?? "UNKNOWN";
  const alignmentStatus = overview.alignment?.status ?? "UNKNOWN";
  const driftStatus = overview.drift?.status ?? "NO_DATA";
  const driftRelease = overview.drift?.release_id;
  const driftMatchesServing = overview.drift?.matches_serving_release === true;
  const waitingForSamples = driftStatus === "INSUFFICIENT_DATA";
  const driftValue = driftStatus === "NO_DATA"
    ? "CHƯA ĐO"
    : waitingForSamples
      ? "ĐANG THU MẪU"
      : driftRelease && !driftMatchesServing
        ? `${driftStatus} · STALE`
        : driftStatus;
  const currentSamples = overview.drift?.current_samples ?? 0;
  const minimumSamples = overview.drift?.minimum_samples ?? 100;
  const driftDetail = waitingForSamples
    ? `${currentSamples}/${minimumSamples} embedding · ${driftRelease ?? "version chưa xác định"}`
    : driftStatus === "NO_DATA"
      ? "Chưa có lần kiểm tra drift nào"
      : !driftRelease
        ? "Metric cũ không có release label; không thể gắn với champion"
        : driftMatchesServing
          ? `Đúng release đang phục vụ: ${driftRelease}`
          : `Metric thuộc ${driftRelease}, không phải ${servingRelease}`;
  const alignmentDetail = alignmentStatus === "ALIGNED"
    ? "Runtime, MLflow champion và Qdrant alias đồng bộ"
    : alignmentStatus === "MISMATCH"
      ? "Có thành phần đang trỏ sang release/collection khác"
      : "Chưa đủ dữ liệu để xác nhận toàn bộ version";
  const rows = [
    ["Runtime / model-info", servingRelease],
    ["MLflow champion", overview.alignment?.registry_champion ?? "UNKNOWN"],
    ["Triton model", `${overview.alignment?.triton_model ?? "UNKNOWN"} · model version ${overview.alignment?.triton_model_version ?? "—"}`],
    ["Runtime Qdrant collection", overview.alignment?.runtime_collection ?? "UNKNOWN"],
    ["Qdrant serving alias", `${overview.alignment?.qdrant_alias ?? "UNKNOWN"} → ${overview.alignment?.qdrant_alias_target ?? "UNKNOWN"}`],
    ["Reference points", String(overview.collection?.points_count ?? 0)],
  ];
  return (
    <div className="mx-auto max-w-7xl">
      <PageHeader eyebrow="Observability" title="Monitoring" description="Trạng thái live được gắn với release đang phục vụ; metric khác version được đánh dấu STALE thay vì trộn chung." />
      <section className="mt-7 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Serving release" value={servingRelease} detail="Nguồn chuẩn: inference API /model-info" accent={servingRelease !== "UNKNOWN"} />
        <MetricCard label="Version alignment" value={alignmentStatus} detail={alignmentDetail} accent={alignmentStatus === "ALIGNED"} />
        <MetricCard label="Drift state" value={driftValue} detail={driftDetail} accent={driftStatus === "STABLE" && driftMatchesServing} />
        <MetricCard label="Ready services" value={`${overview.services?.ready ?? 0}/${overview.services?.checked ?? 0}`} detail="MLflow, Prometheus, Qdrant, Triton, API" />
      </section>
      <article className="panel mt-6 rounded-2xl p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="eyebrow">Serving version contract</p>
            <h2 className="mt-2 text-xl font-bold">Đối chiếu release đang hoạt động</h2>
            <p className="mt-2 text-sm leading-6 text-slate-400">Chỉ báo ALIGNED khi MLflow champion trùng runtime release và Qdrant alias trỏ đúng collection mà runtime sử dụng.</p>
          </div>
          <span className={`rounded-full border px-3 py-1 text-xs font-black ${alignmentStatus === "ALIGNED" ? "border-teal-300/35 bg-teal-300/10 text-teal-200" : alignmentStatus === "MISMATCH" ? "border-rose-400/35 bg-rose-400/10 text-rose-300" : "border-amber-300/35 bg-amber-300/10 text-amber-200"}`}>{alignmentStatus}</span>
        </div>
        <dl className="mt-5 divide-y divide-slate-800 overflow-hidden rounded-xl border border-slate-700 bg-slate-950/30">
          {rows.map(([label, value]) => (
            <div key={label} className="grid gap-1 px-4 py-3 sm:grid-cols-[220px_1fr] sm:gap-4">
              <dt className="text-xs font-bold uppercase tracking-wider text-slate-500">{label}</dt>
              <dd className="break-all font-mono text-sm text-slate-200">{value}</dd>
            </div>
          ))}
        </dl>
      </article>
      <article className="panel mt-6 rounded-2xl p-6">
        <p className="eyebrow">Full dashboard</p><h2 className="mt-2 text-xl font-bold">Grafana model & system telemetry</h2>
        <p className="mt-2 text-sm leading-6 text-slate-400">Xem latency p50/p95/p99, error rate, GPU/CPU/RAM, embedding norm và similarity distribution.</p>
        {grafana && <a href={grafana.url} target="_blank" rel="noreferrer" className="mt-5 inline-flex rounded-lg border border-teal-300/35 bg-teal-300/10 px-4 py-2.5 text-sm font-bold text-teal-200 hover:bg-teal-300/15">Mở Grafana ↗</a>}
      </article>
    </div>
  );
}
