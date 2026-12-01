"use client";

import { useState, useEffect, useMemo } from "react";
import { useTranslations } from "next-intl";
import Link from "next/link";
import { useBank } from "@/lib/bank-context";
import { bankRoute } from "@/lib/bank-url";
import { Hint } from "@/components/form-layout";
import { useFeatures } from "@/lib/features-context";
import { client, MentalModel } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Database,
  Link2,
  FolderOpen,
  Activity,
  Clock,
  Brain,
  BookOpen,
  ArrowRight,
  CheckCircle2,
  AlertCircle,
  XCircle,
  RefreshCw,
  ExternalLink,
} from "lucide-react";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "@/components/ui/dialog";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import type { TooltipContentProps } from "recharts";

export interface BankStats {
  bank_id: string;
  total_nodes: number;
  total_links: number;
  total_documents: number;
  nodes_by_fact_type: {
    world?: number;
    experience?: number;
    opinion?: number;
  };
  links_by_link_type: {
    temporal?: number;
    semantic?: number;
    entity?: number;
    caused_by?: number;
    causes?: number;
    enables?: number;
    prevents?: number;
  };
  pending_operations: number;
  failed_operations: number;
  operations_by_status?: Record<string, number>;
  last_consolidated_at: string | null;
  /** Last time a memory was stored, edited or consolidated. Null on an empty bank. */
  last_memory_write_at: string | null;
  pending_consolidation: number;
  failed_consolidation: number;
  total_observations: number;
}

/** What the mental-models card reads: the per-model staleness answer, nothing else.
 * It also took the two refresh timestamps back when it derived staleness itself. */
type MentalModelSummary = Pick<
  MentalModel,
  "is_stale" | "is_page" | "last_refreshed_at" | "last_refresh_failed_at"
>;

type Period = "1h" | "12h" | "1d" | "7d" | "30d" | "90d";
const PERIODS: Period[] = ["1h", "12h", "1d", "7d", "30d", "90d"];

type TimeField = "created_at" | "mentioned_at" | "occurred_start";
type TimeFieldLabel = { short: string; long: string };
type TimeFieldTranslator = (
  key:
    | "timeFieldIngestedShort"
    | "timeFieldIngestedLong"
    | "timeFieldMentionedShort"
    | "timeFieldMentionedLong"
    | "timeFieldOccurredShort"
    | "timeFieldOccurredLong"
) => string;

function getTimeFieldLabels(t: TimeFieldTranslator): Record<TimeField, TimeFieldLabel> {
  return {
    created_at: { short: t("timeFieldIngestedShort"), long: t("timeFieldIngestedLong") },
    mentioned_at: { short: t("timeFieldMentionedShort"), long: t("timeFieldMentionedLong") },
    occurred_start: { short: t("timeFieldOccurredShort"), long: t("timeFieldOccurredLong") },
  };
}
const TIME_FIELDS: TimeField[] = ["created_at", "mentioned_at", "occurred_start"];

interface TimeseriesBucket {
  time: string;
  world: number;
  experience: number;
  observation: number;
  // formatted client-side
  label?: string;
}

type FactKey = "world" | "experience" | "observation";

/** Each memory type summed over the buckets so far, for the "Running total" view. */
export function runningTotals<B extends Pick<TimeseriesBucket, FactKey>>(buckets: B[]): B[] {
  const sum = { world: 0, experience: 0, observation: 0 };
  return buckets.map((b) => {
    sum.world += b.world || 0;
    sum.experience += b.experience || 0;
    sum.observation += b.observation || 0;
    return { ...b, ...sum };
  });
}

// Palette. Memory-type hues deliberately avoid the link-type hues (teal/blue/amber)
// so the two distributions read as different dimensions.
export const CHART_COLORS = {
  primary: "var(--primary)",
  // Memory composition — modern violet / pink / indigo palette.
  // Picked to stay distinct from the link-type hues (teal/blue/amber).
  world: "#8b5cf6", // violet-500
  experience: "#ec4899", // pink-500
  observation: "#6366f1", // indigo-500
  // Link types — match the graph view exactly (data-view.tsx:215)
  temporal: "#009296", // brand teal
  semantic: "#0074d9", // brand blue
  entity: "#f59e0b", // brand amber
  causal: "#8b5cf6", // violet-500, matching the graph view
  // Status
  success: "var(--chart-5)",
  warning: "var(--chart-4)",
  danger: "var(--destructive)",
  muted: "var(--muted)",
  mutedFg: "var(--muted-foreground)",
  border: "var(--border)",
};

const CAUSAL_LINK_TYPES = ["caused_by", "causes", "enables", "prevents"] as const;

export function getCausalLinkCount(linkCounts: BankStats["links_by_link_type"]): number {
  // Retain writes caused_by, while transferred legacy banks may still contain the
  // other three relationship names. The chart presents them as one causal family.
  return CAUSAL_LINK_TYPES.reduce((total, linkType) => total + (linkCounts[linkType] ?? 0), 0);
}

const FACT_META: Record<FactKey, { label: string; color: string }> = {
  world: { label: "World", color: CHART_COLORS.world },
  experience: { label: "Experience", color: CHART_COLORS.experience },
  observation: { label: "Observations", color: CHART_COLORS.observation },
};

export function formatCompact(n: number): string {
  if (n < 1000) return n.toString();
  if (n < 1_000_000) {
    const k = n / 1000;
    return `${k >= 10 ? k.toFixed(0) : k.toFixed(1).replace(/\.0$/, "")}k`;
  }
  if (n < 1_000_000_000) {
    const m = n / 1_000_000;
    return `${m >= 10 ? m.toFixed(0) : m.toFixed(1).replace(/\.0$/, "")}M`;
  }
  const b = n / 1_000_000_000;
  return `${b >= 10 ? b.toFixed(0) : b.toFixed(1).replace(/\.0$/, "")}B`;
}

function CompactNumber({ value, className }: { value: number; className?: string }) {
  return (
    <span className={className} title={value.toLocaleString()}>
      {formatCompact(value)}
    </span>
  );
}

// Custom tooltip — clean shadow card, no harsh borders, tabular numbers.
// Recharts' content prop can be rendered without all the normally-required
// TooltipContentProps fields populated, so we make them Partial here.
type ChartTooltipProps = Partial<TooltipContentProps<number, string>> & {
  valueLabel?: string;
};

export function ChartTooltip({ active, payload, label, valueLabel }: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-lg border border-border/60 bg-popover/95 backdrop-blur-sm px-3 py-2 shadow-md">
      {label != null && (
        <div className="text-[11px] font-medium text-foreground mb-1.5">{label}</div>
      )}
      <div className="space-y-1">
        {payload.map((p, i) => (
          <div key={i} className="flex items-center gap-2 text-[11px]">
            <span
              className="w-2 h-2 rounded-[2px]"
              style={{ backgroundColor: p.color || (p.payload as { fill?: string })?.fill }}
            />
            <span className="text-muted-foreground">{p.name || valueLabel || "Value"}</span>
            <span className="ml-auto pl-3 font-semibold tabular-nums text-foreground">
              {(p.value ?? 0).toLocaleString()}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function SectionHeading({ children }: { children: React.ReactNode }) {
  return (
    <h3 className="text-[11px] font-semibold text-muted-foreground uppercase tracking-[0.08em] mb-3">
      {children}
    </h3>
  );
}

type RelativeTimeTranslator = (
  key:
    | "relativeTimeNever"
    | "relativeTimeJustNow"
    | "relativeTimeMinutes"
    | "relativeTimeHours"
    | "relativeTimeDays",
  values?: Record<string, number>
) => string;

function formatRelativeTime(ts: string | null, t?: RelativeTimeTranslator): string {
  if (!ts) return t ? t("relativeTimeNever") : "Never";
  const diff = Date.now() - new Date(ts).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return t ? t("relativeTimeJustNow") : "just now";
  if (mins < 60) return t ? t("relativeTimeMinutes", { mins }) : `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return t ? t("relativeTimeHours", { hours }) : `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return t ? t("relativeTimeDays", { days }) : `${days}d ago`;
}

// Bucket timestamps arrive from the memories-timeseries endpoint, which is
// canonically UTC. An ISO string without an explicit offset (e.g. `2026-04-18T00:00:00`)
// would be parsed by `new Date()` as *local* time per ECMA-262, shifting the
// displayed bucket by the browser's timezone. Append `Z` when the offset is
// missing so we always anchor to UTC before converting to the user's locale.
function parseBucketIso(iso: string): Date {
  return new Date(/[+Z-]$/.test(iso) || /[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`);
}

export function formatBucketLabel(iso: string, trunc: string): string {
  const d = parseBucketIso(iso);
  if (trunc === "day") {
    return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }
  return d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

export function formatBucketTooltip(iso: string, trunc: string): string {
  const d = parseBucketIso(iso);
  if (trunc === "day") {
    return d.toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric" });
  }
  return d.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

// Slim horizontal progress bar — replaces ugly recharts radial gauge.
function ProgressRow({
  done,
  total,
  doneColor,
}: {
  done: number;
  total: number;
  doneColor: string;
}) {
  const ratio = total > 0 ? done / total : 0;
  const percent = Math.round(ratio * 100);
  return (
    <div className="space-y-1.5">
      <div className="flex items-baseline justify-between">
        <span className="text-xs text-muted-foreground">
          <span className="tabular-nums font-semibold text-foreground text-sm">
            {done.toLocaleString()}
          </span>
          <span className="text-muted-foreground"> / {total.toLocaleString()}</span>
        </span>
        <span className="text-xs font-semibold tabular-nums text-foreground">{percent}%</span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-500"
          style={{ width: `${percent}%`, backgroundColor: doneColor }}
        />
      </div>
    </div>
  );
}

interface DistributionItem {
  name: string;
  value: number;
  color: string;
  /** Makes the legend entry a link (e.g. to the list filtered on it). */
  href?: string;
}

export function Distribution({
  title,
  items,
  emptyLabel,
}: {
  title: string;
  items: DistributionItem[];
  emptyLabel: string;
}) {
  const total = items.reduce((s, i) => s + i.value, 0);
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <h4 className="text-[11px] font-semibold text-muted-foreground uppercase tracking-[0.08em]">
          {title}
        </h4>
        <CompactNumber value={total} className="text-xs text-muted-foreground tabular-nums" />
      </div>
      {total === 0 ? (
        <div className="text-xs text-muted-foreground py-2">{emptyLabel}</div>
      ) : (
        <>
          <div className="h-1.5 flex w-full rounded-full overflow-hidden bg-muted">
            {items
              .filter((d) => d.value > 0)
              .map((d) => (
                <div
                  key={d.name}
                  className="h-full"
                  style={{
                    width: `${(d.value / total) * 100}%`,
                    backgroundColor: d.color,
                  }}
                  title={`${d.name}: ${d.value.toLocaleString()}`}
                />
              ))}
          </div>
          <div className="grid grid-cols-3 gap-3 text-sm">
            {items.map((d) => {
              const body = (
                <>
                  <div className="flex items-center gap-1.5">
                    <span className="w-2 h-2 rounded-[2px]" style={{ backgroundColor: d.color }} />
                    <span className="text-[11px] uppercase tracking-wider text-muted-foreground font-medium">
                      {d.name}
                    </span>
                  </div>
                  <div className="flex items-baseline gap-1.5">
                    <CompactNumber
                      value={d.value}
                      className="text-base font-semibold tabular-nums"
                    />
                    <span className="text-[10px] text-muted-foreground tabular-nums">
                      {total > 0 ? `${((d.value / total) * 100).toFixed(0)}%` : "0%"}
                    </span>
                  </div>
                </>
              );
              return d.href ? (
                <Link
                  key={d.name}
                  href={d.href}
                  className="-m-1 block space-y-0.5 rounded p-1 hover:bg-muted"
                >
                  {body}
                </Link>
              ) : (
                <div key={d.name} className="space-y-0.5">
                  {body}
                </div>
              );
            })}
          </div>
        </>
      )}
    </div>
  );
}

export function InlineStat({
  icon: Icon,
  label,
  value,
  display,
  note,
}: {
  icon: typeof Database;
  label: string;
  value: number;
  /** Shown instead of the compact number (e.g. a byte size). */
  display?: string;
  /** A small line under the value (e.g. "2 in progress"). */
  note?: React.ReactNode;
}) {
  return (
    <div className="flex items-center gap-3 p-4">
      <div className="p-2 rounded-md bg-muted">
        <Icon className="w-4 h-4 text-muted-foreground" />
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-xs text-muted-foreground font-medium">{label}</p>
        {display != null ? (
          <span className="text-2xl font-semibold text-foreground leading-tight tabular-nums block">
            {display}
          </span>
        ) : (
          <CompactNumber
            value={value}
            className="text-2xl font-semibold text-foreground leading-tight tabular-nums block"
          />
        )}
        {note}
      </div>
    </div>
  );
}

const OPS_STATUS_ORDER = ["completed", "processing", "pending", "failed", "cancelled"] as const;
const OPS_STATUS_COLORS: Record<string, string> = {
  completed: "#10b981", // emerald-500
  processing: "#3b82f6", // blue-500
  pending: "#f59e0b", // amber-500
  failed: "#ef4444", // red-500
  cancelled: "#6b7280", // gray-500
};
const OPS_STATUS_LABELS: Record<string, string> = {
  completed: "completed",
  processing: "processing",
  pending: "pending",
  failed: "failed",
  cancelled: "cancelled",
};

interface OpsStatusEntry {
  status: string;
  label: string;
  value: number;
  color: string;
}

function OperationsCard({ byStatus }: { byStatus: Record<string, number> }) {
  const t = useTranslations("bankStats");
  const statusLabel: Record<string, string> = {
    completed: t("opsCompleted"),
    processing: t("opsProcessing"),
    pending: t("opsPending"),
    failed: t("opsFailed"),
    cancelled: t("opsCancelled"),
  };
  const entries: OpsStatusEntry[] = OPS_STATUS_ORDER.map((s) => ({
    status: s,
    label: statusLabel[s] ?? OPS_STATUS_LABELS[s],
    value: byStatus[s] || 0,
    color: OPS_STATUS_COLORS[s],
  }));
  for (const [key, val] of Object.entries(byStatus)) {
    if (!OPS_STATUS_ORDER.includes(key as (typeof OPS_STATUS_ORDER)[number])) {
      entries.push({ status: key, label: key, value: val, color: CHART_COLORS.mutedFg });
    }
  }
  const total = entries.reduce((sum, e) => sum + e.value, 0);
  const visible = entries.filter((e) => e.value > 0);

  return (
    <Card>
      <CardHeader className="pb-2 flex flex-row items-center justify-between space-y-0">
        <CardTitle className="text-sm font-semibold flex items-center gap-2">
          <Activity className="w-3.5 h-3.5 text-muted-foreground" />
          {t("operations")}
        </CardTitle>
        <span className="text-xs text-muted-foreground tabular-nums">
          <CompactNumber value={total} /> {t("totalSuffix")}
        </span>
      </CardHeader>
      <CardContent>
        {total === 0 ? (
          <div className="h-[100px] flex items-center justify-center text-sm text-muted-foreground">
            {t("noOperationsYet")}
          </div>
        ) : (
          <div className="space-y-3">
            <div className="h-1.5 flex w-full rounded-full overflow-hidden bg-muted">
              {visible.map((e) => (
                <div
                  key={e.status}
                  className="h-full"
                  style={{
                    width: `${(e.value / total) * 100}%`,
                    backgroundColor: e.color,
                  }}
                  title={`${e.label}: ${e.value.toLocaleString()}`}
                />
              ))}
            </div>
            <div className="space-y-1.5">
              {visible.map((e) => (
                <div key={e.status} className="flex items-center gap-2 text-xs">
                  <span
                    className="w-2 h-2 rounded-[2px] flex-shrink-0"
                    style={{ backgroundColor: e.color }}
                  />
                  <span className="text-muted-foreground flex-1">{e.label}</span>
                  <CompactNumber
                    value={e.value}
                    className="font-semibold tabular-nums text-foreground"
                  />
                  <span className="text-[10px] text-muted-foreground tabular-nums w-9 text-right">
                    {((e.value / total) * 100).toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

/** Card title with a "View all" link to the page that lists what the card counts. */
function StatCardHeader({
  title,
  href,
  Icon,
}: {
  title: string;
  href: string;
  Icon?: typeof Brain;
}) {
  const tHome = useTranslations("home");
  return (
    <CardHeader className="pb-2">
      <div className="flex items-center justify-between gap-2">
        <CardTitle className="text-sm font-semibold flex items-center gap-2">
          {Icon && <Icon className="w-3.5 h-3.5 text-muted-foreground" />}
          {title}
        </CardTitle>
        <Link href={href} className="text-xs text-primary hover:underline flex items-center gap-1">
          {tHome("viewAll")} <ArrowRight className="w-3 h-3" />
        </Link>
      </div>
    </CardHeader>
  );
}

function ConsolidationCard({
  done,
  pending,
  failed,
  total,
  lastConsolidatedAt,
  href,
}: {
  done: number;
  pending: number;
  failed: number;
  total: number;
  lastConsolidatedAt: string | null;
  href: string;
}) {
  const t = useTranslations("bankStats");
  const [failedOpen, setFailedOpen] = useState(false);
  const hasFailed = failed > 0;

  return (
    <Card>
      <StatCardHeader title={t("consolidation")} href={href} />
      <CardContent className="space-y-4">
        <ProgressRow done={done} total={total} doneColor={CHART_COLORS.success} />
        <div className="grid grid-cols-2 xl:grid-cols-4 gap-3 pt-1">
          <div className="space-y-0.5">
            <div className="flex items-center gap-1.5">
              <CheckCircle2 className="w-3 h-3 text-emerald-500" />
              <span className="text-[10px] uppercase tracking-wider whitespace-nowrap text-muted-foreground font-medium">
                {t("done")}
              </span>
              <Hint text={t("hintConsolidationDone")} />
            </div>
            <CompactNumber
              value={done}
              className="text-base font-semibold tabular-nums text-foreground block"
            />
          </div>
          <div className="space-y-0.5">
            <div className="flex items-center gap-1.5">
              <AlertCircle className="w-3 h-3 text-amber-500" />
              <span className="text-[10px] uppercase tracking-wider whitespace-nowrap text-muted-foreground font-medium">
                {t("pending")}
              </span>
              <Hint text={t("hintConsolidationPending")} />
            </div>
            <CompactNumber
              value={pending}
              className="text-base font-semibold tabular-nums text-foreground block"
            />
          </div>
          <div className="space-y-0.5">
            <div className="flex items-center gap-1.5">
              <XCircle
                className={`w-3 h-3 ${
                  hasFailed ? "text-red-600 dark:text-red-400" : "text-muted-foreground/50"
                }`}
              />
              <span
                className={`text-[10px] uppercase tracking-wider whitespace-nowrap font-medium ${
                  hasFailed ? "text-red-600 dark:text-red-400" : "text-muted-foreground"
                }`}
              >
                {t("failed")}
              </span>
              <Hint text={t("hintConsolidationFailed")} />
            </div>
            <button
              type="button"
              onClick={() => hasFailed && setFailedOpen(true)}
              disabled={!hasFailed}
              className={`text-left rounded-md -mx-1 px-1 transition-colors ${
                hasFailed
                  ? "cursor-pointer hover:bg-red-500/10 focus:outline-none focus:ring-2 focus:ring-red-500/40"
                  : "cursor-default"
              }`}
              title={hasFailed ? t("viewFailedMemoriesLabel") : undefined}
            >
              <span
                className={`text-base font-semibold tabular-nums block ${
                  hasFailed ? "text-red-600 dark:text-red-400" : "text-foreground"
                }`}
              >
                <CompactNumber value={failed} />
                {hasFailed && <ExternalLink className="inline w-3 h-3 ml-1 opacity-70" />}
              </span>
            </button>
          </div>
          <div className="space-y-0.5">
            <div className="flex items-center gap-1.5">
              <Clock className="w-3 h-3 text-muted-foreground" />
              <span className="text-[10px] uppercase tracking-wider whitespace-nowrap text-muted-foreground font-medium">
                {t("last")}
              </span>
              <Hint text={t("hintConsolidationLast")} />
            </div>
            <span className="text-base font-semibold text-foreground block leading-tight">
              {formatRelativeTime(lastConsolidatedAt, t as RelativeTimeTranslator)}
            </span>
          </div>
        </div>
      </CardContent>
      <FailedConsolidationsDialog open={failedOpen} onOpenChange={setFailedOpen} />
    </Card>
  );
}

interface FailedMemoryItem {
  id: string;
  text: string;
  context: string;
  fact_type: string;
  consolidation_failed_at: string | null;
}

function FailedConsolidationsDialog({
  open,
  onOpenChange,
}: {
  open: boolean;
  onOpenChange: (value: boolean) => void;
}) {
  const t = useTranslations("bankStats");
  const tFailed = useTranslations("failedConsolidations");
  const { currentBank } = useBank();
  const [items, setItems] = useState<FailedMemoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [recovering, setRecovering] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    if (!open || !currentBank) return;
    let cancelled = false;
    setLoading(true);
    client
      .listMemories(currentBank, { consolidationState: "failed", limit: 200 })
      .then((res) => {
        if (cancelled) return;
        setItems(res.items as FailedMemoryItem[]);
        setTotal(res.total);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, currentBank, refreshTick]);

  const handleRecover = async () => {
    if (!currentBank) return;
    setRecovering(true);
    try {
      const res = await client.recoverConsolidation(currentBank);
      // The backend recovery endpoint only clears consolidation_failed_at; it does
      // not queue a consolidation task. Kick one off here so the reset memories
      // are actually picked up by the worker instead of sitting in pending state.
      if (res.retried_count > 0) {
        await client.triggerConsolidation(currentBank);
      }
      toast.success(tFailed("recoverSuccess", { count: res.retried_count }));
      setRefreshTick((t) => t + 1);
    } catch {
      // toast shown by interceptor
    } finally {
      setRecovering(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-4xl max-h-[80vh] flex flex-col">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <XCircle className="w-4 h-4 text-red-600 dark:text-red-400" />
            {tFailed("title")}
          </DialogTitle>
          <DialogDescription>{tFailed("description")}</DialogDescription>
        </DialogHeader>
        <div className="flex items-center justify-between gap-2 py-2">
          <span className="text-sm text-muted-foreground">
            {loading ? tFailed("loading") : tFailed("totalFailed", { total })}
          </span>
          <Button size="sm" onClick={handleRecover} disabled={recovering || loading || total === 0}>
            <RefreshCw className={`w-3.5 h-3.5 mr-1.5 ${recovering ? "animate-spin" : ""}`} />
            {tFailed("recoverAll")}
          </Button>
        </div>
        <div className="flex-1 min-h-0 overflow-auto border border-border rounded-md">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-[140px]">{tFailed("colFailedAt")}</TableHead>
                <TableHead className="w-[100px]">{tFailed("colType")}</TableHead>
                <TableHead>{tFailed("colText")}</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {items.length === 0 && !loading && (
                <TableRow>
                  <TableCell colSpan={3} className="text-center text-muted-foreground py-8">
                    {tFailed("noFailedConsolidations")}
                  </TableCell>
                </TableRow>
              )}
              {items.map((row) => (
                <TableRow key={row.id}>
                  <TableCell className="text-xs text-muted-foreground whitespace-nowrap">
                    {formatRelativeTime(row.consolidation_failed_at, t as RelativeTimeTranslator)}
                  </TableCell>
                  <TableCell className="text-xs capitalize">{row.fact_type}</TableCell>
                  <TableCell className="text-sm">
                    <div className="line-clamp-2">{row.text}</div>
                    {row.context && (
                      <div className="text-xs text-muted-foreground mt-0.5 line-clamp-1">
                        {row.context}
                      </div>
                    )}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </DialogContent>
    </Dialog>
  );
}

/** Freshness of a set of mental models — used for standalone models and for pages. */
function MentalModelsCard({
  models,
  title,
  emptyLabel,
  Icon,
  href,
  hints,
}: {
  models: MentalModelSummary[];
  title: string;
  emptyLabel: string;
  Icon: typeof Brain;
  href: string;
  /** What each number means, worded for this card's items. */
  hints: { inSync: string; stale: string; failed: string; last: string };
}) {
  const t = useTranslations("bankStats");
  // The counts use the shared staleness vocabulary so the tile, the tree and the
  // model dialog all say the same word for the same boolean.
  const ts = useTranslations("staleness");
  const total = models.length;
  // `is_stale` is the API's per-model answer, evaluated against that model's own
  // tags and fact types — the same check that decides whether a scheduled refresh
  // does any work. This card used to derive it here by comparing each model's
  // last_memory_seen_at against the bank-wide last write, which flagged every model
  // that had not read the newest memory in the bank even when that memory was
  // nowhere near its scope, and stayed that way for as long as the model's own
  // scope was quiet.
  const stale = models.filter((m) => m.is_stale).length;
  const inSync = total - stale;
  // A failed last refresh pauses the automatic triggers for that model until it is
  // refreshed by hand, so it is worth seeing even when the model is not stale.
  const failed = models.filter((m) => m.last_refresh_failed_at).length;
  const hasFailed = failed > 0;
  const lastRefreshedAt = models.reduce<string | null>(
    (latest, m) =>
      m.last_refreshed_at && (!latest || m.last_refreshed_at > latest)
        ? m.last_refreshed_at
        : latest,
    null
  );

  return (
    <Card>
      <StatCardHeader title={title} href={href} Icon={Icon} />
      <CardContent className="space-y-4">
        {total === 0 ? (
          <div className="text-sm text-muted-foreground py-4">{emptyLabel}</div>
        ) : (
          <>
            <ProgressRow done={inSync} total={total} doneColor={CHART_COLORS.success} />
            <div className="grid grid-cols-2 xl:grid-cols-4 gap-3 pt-1">
              <div className="space-y-0.5">
                <div className="flex items-center gap-1.5">
                  <CheckCircle2 className="w-3 h-3 text-emerald-500" />
                  <span className="text-[10px] uppercase tracking-wider whitespace-nowrap text-muted-foreground font-medium">
                    {ts("inSync")}
                  </span>
                  <Hint text={hints.inSync} />
                </div>
                <span className="text-base font-semibold tabular-nums text-foreground block">
                  {inSync}
                </span>
              </div>
              <div className="space-y-0.5">
                <div className="flex items-center gap-1.5">
                  <AlertCircle className="w-3 h-3 text-amber-500" />
                  <span className="text-[10px] uppercase tracking-wider whitespace-nowrap text-muted-foreground font-medium">
                    {ts("stale")}
                  </span>
                  <Hint text={hints.stale} />
                </div>
                <span className="text-base font-semibold tabular-nums text-foreground block">
                  {stale}
                </span>
              </div>
              <div className="space-y-0.5">
                <div className="flex items-center gap-1.5">
                  <XCircle
                    className={`w-3 h-3 ${
                      hasFailed ? "text-red-600 dark:text-red-400" : "text-muted-foreground/50"
                    }`}
                  />
                  <span
                    className={`text-[10px] uppercase tracking-wider whitespace-nowrap font-medium ${
                      hasFailed ? "text-red-600 dark:text-red-400" : "text-muted-foreground"
                    }`}
                  >
                    {t("failed")}
                  </span>
                  <Hint text={hints.failed} />
                </div>
                <span
                  className={`text-base font-semibold tabular-nums block ${
                    hasFailed ? "text-red-600 dark:text-red-400" : "text-foreground"
                  }`}
                >
                  {failed}
                </span>
              </div>
              <div className="space-y-0.5">
                <div className="flex items-center gap-1.5">
                  <Clock className="w-3 h-3 text-muted-foreground" />
                  <span className="text-[10px] uppercase tracking-wider whitespace-nowrap text-muted-foreground font-medium">
                    {t("last")}
                  </span>
                  <Hint text={hints.last} />
                </div>
                <span className="text-base font-semibold text-foreground block leading-tight">
                  {formatRelativeTime(lastRefreshedAt, t as RelativeTimeTranslator)}
                </span>
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}

export const AXIS_TICK_STYLE = {
  fontSize: 11,
  fill: CHART_COLORS.mutedFg,
  fontWeight: 500,
};

/**
 * The "Memory store" summary card (top stat strip + composition + link types).
 * Exported so the bank Home dashboard can reuse the exact same card.
 */
export function MemoryStoreCard({
  stats,
  observationsEnabled,
}: {
  stats: BankStats;
  observationsEnabled: boolean;
}) {
  const t = useTranslations("bankStats");
  return (
    <Card>
      <CardContent className="p-0">
        {/* Stat strip */}
        <div className="grid grid-cols-1 md:grid-cols-3 md:divide-x divide-y md:divide-y-0 divide-border/60">
          <InlineStat icon={Database} label={t("memories")} value={stats.total_nodes} />
          <InlineStat icon={FolderOpen} label={t("documents")} value={stats.total_documents} />
          <InlineStat icon={Link2} label={t("links")} value={stats.total_links} />
        </div>

        {/* Composition + Link types side by side */}
        <div className="grid grid-cols-1 md:grid-cols-2 md:divide-x divide-y md:divide-y-0 divide-border/60 border-t border-border/60">
          <div className="p-5">
            <Distribution
              title={t("memoryComposition")}
              items={[
                {
                  name: t("world"),
                  value: stats.nodes_by_fact_type?.world || 0,
                  color: CHART_COLORS.world,
                },
                {
                  name: t("experience"),
                  value: stats.nodes_by_fact_type?.experience || 0,
                  color: CHART_COLORS.experience,
                },
                ...(observationsEnabled
                  ? [
                      {
                        name: t("observations"),
                        value: stats.total_observations || 0,
                        color: CHART_COLORS.observation,
                      },
                    ]
                  : []),
              ]}
              emptyLabel={t("noMemoriesYet")}
            />
          </div>
          <div className="p-5">
            <Distribution
              title={t("linkTypes")}
              items={[
                {
                  name: t("temporal"),
                  value: stats.links_by_link_type?.temporal || 0,
                  color: CHART_COLORS.temporal,
                },
                {
                  name: t("semantic"),
                  value: stats.links_by_link_type?.semantic || 0,
                  color: CHART_COLORS.semantic,
                },
                {
                  name: t("entity"),
                  value: stats.links_by_link_type?.entity || 0,
                  color: CHART_COLORS.entity,
                },
                {
                  name: t("causal"),
                  value: getCausalLinkCount(stats.links_by_link_type ?? {}),
                  color: CHART_COLORS.causal,
                },
              ]}
              emptyLabel={t("noLinksYet")}
            />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

/**
 * The "Memories by <ingested/mentioned/occurred> time" activity chart — a
 * self-contained widget (owns its own period/time-field/series state + polling
 * fetch). Exported so the bank Home dashboard can reuse it.
 */
export function MemoriesActivityChart({
  bankId,
  observationsEnabled,
}: {
  bankId: string;
  observationsEnabled: boolean;
}) {
  const t = useTranslations("bankStats");
  // The "Running total" label is the LLM Requests chart's, so both switches read the same.
  const tLlm = useTranslations("llmRequestsView");
  const timeFieldLabels = getTimeFieldLabels(t as TimeFieldTranslator);
  const [period, setPeriod] = useState<Period>("7d");
  const [cumulative, setCumulative] = useState(false);
  const [timeField, setTimeField] = useState<TimeField>("created_at");
  const [timeseries, setTimeseries] = useState<{ trunc: string; buckets: TimeseriesBucket[] }>({
    trunc: "day",
    buckets: [],
  });
  const [enabledSeries, setEnabledSeries] = useState<Record<FactKey, boolean>>({
    world: true,
    experience: true,
    observation: true,
  });

  useEffect(() => {
    if (!bankId) return;
    const load = async () => {
      try {
        const data = await client.getMemoriesTimeseries(bankId, period, timeField);
        const next = { trunc: data.trunc, buckets: data.buckets || [] };
        // A poll that brings nothing new keeps the same object, so the chart
        // only animates on a real change.
        setTimeseries((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next));
      } catch (error) {
        console.error("Error loading memories timeseries:", error);
      }
    };
    load();
    const interval = setInterval(load, 5000);
    return () => clearInterval(interval);
  }, [bankId, period, timeField]);

  const factSeries: FactKey[] = observationsEnabled
    ? ["world", "experience", "observation"]
    : ["world", "experience"];
  const chartData = useMemo(() => {
    const rows = timeseries.buckets.map((b) => ({
      ...b,
      label: formatBucketLabel(b.time, timeseries.trunc),
      tooltipLabel: formatBucketTooltip(b.time, timeseries.trunc),
    }));
    return cumulative ? runningTotals(rows) : rows;
  }, [timeseries, cumulative]);
  // The period's total, whichever view is on.
  const ingestedTotal = timeseries.buckets.reduce(
    (sum, b) => sum + factSeries.reduce((s, k) => s + (enabledSeries[k] ? b[k] || 0 : 0), 0),
    0
  );
  const toggleSeries = (k: FactKey) => setEnabledSeries((prev) => ({ ...prev, [k]: !prev[k] }));
  const factLabel: Record<FactKey, string> = {
    world: t("world"),
    experience: t("experience"),
    observation: t("observations"),
  };

  return (
    <Card>
      <CardHeader className="pb-2 space-y-2">
        <div className="flex flex-row items-center justify-between">
          <CardTitle className="text-sm font-semibold">
            {t("memoriesByTimeChartTitle", {
              field: timeFieldLabels[timeField].short.toLowerCase(),
            })}
          </CardTitle>
          <div className="flex items-center gap-0.5 rounded-md bg-muted/60 p-0.5">
            {PERIODS.map((p) => (
              <button
                key={p}
                onClick={() => setPeriod(p)}
                className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors tabular-nums ${
                  period === p
                    ? "bg-background text-foreground shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {p}
              </button>
            ))}
          </div>
        </div>
        <div className="flex items-center gap-0.5 rounded-md bg-muted/60 p-0.5 w-fit">
          {TIME_FIELDS.map((tf) => (
            <button
              key={tf}
              onClick={() => setTimeField(tf)}
              title={timeFieldLabels[tf].long}
              className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors ${
                timeField === tf
                  ? "bg-background text-foreground shadow-sm"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {timeFieldLabels[tf].short}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1.5">
            {factSeries.map((k) => {
              const meta = FACT_META[k];
              const on = enabledSeries[k];
              return (
                <button
                  key={k}
                  onClick={() => toggleSeries(k)}
                  className={`flex items-center gap-1.5 px-2 py-0.5 rounded-md text-[11px] font-medium transition-all ${
                    on
                      ? "bg-muted text-foreground"
                      : "bg-transparent text-muted-foreground/60 hover:text-muted-foreground"
                  }`}
                >
                  <span
                    className="w-2 h-2 rounded-[2px] transition-opacity"
                    style={{ backgroundColor: meta.color, opacity: on ? 1 : 0.3 }}
                  />
                  {factLabel[k]}
                </button>
              );
            })}
          </div>
          <div className="flex items-center gap-3">
            <label className="flex items-center gap-2 cursor-pointer text-[11px]">
              <Switch checked={cumulative} onCheckedChange={setCumulative} />
              <span className="text-muted-foreground">{tLlm("runningTotal")}</span>
            </label>
            <span className="text-xs text-muted-foreground tabular-nums">
              <CompactNumber value={ingestedTotal} /> {t("totalSuffix")}
            </span>
          </div>
        </div>
      </CardHeader>
      <CardContent>
        {chartData.length === 0 || ingestedTotal === 0 ? (
          <div className="h-[180px] flex items-center justify-center text-sm text-muted-foreground">
            {t("noMemoriesIngestedInPeriod")}
          </div>
        ) : (
          <div className="h-[180px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 8, right: 8, bottom: 0, left: -10 }}>
                <defs>
                  {factSeries.map((k) => (
                    <linearGradient key={k} id={`grad-${k}`} x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={FACT_META[k].color} stopOpacity={0.35} />
                      <stop offset="100%" stopColor={FACT_META[k].color} stopOpacity={0} />
                    </linearGradient>
                  ))}
                </defs>
                <CartesianGrid
                  vertical={false}
                  stroke={CHART_COLORS.border}
                  strokeOpacity={0.5}
                  strokeDasharray="2 4"
                />
                <XAxis
                  dataKey="label"
                  tick={AXIS_TICK_STYLE}
                  axisLine={false}
                  tickLine={false}
                  dy={4}
                  minTickGap={20}
                />
                <YAxis
                  tick={AXIS_TICK_STYLE}
                  axisLine={false}
                  tickLine={false}
                  width={40}
                  allowDecimals={false}
                  tickFormatter={(v: number) => formatCompact(v)}
                />
                <Tooltip
                  content={<ChartTooltip />}
                  labelFormatter={(_v, payload) => payload?.[0]?.payload?.tooltipLabel || ""}
                  cursor={{ stroke: CHART_COLORS.mutedFg, strokeWidth: 1, strokeDasharray: "3 3" }}
                />
                {factSeries.map((k) =>
                  enabledSeries[k] ? (
                    <Area
                      key={k}
                      type="monotone"
                      dataKey={k}
                      name={factLabel[k]}
                      stackId="a"
                      stroke={FACT_META[k].color}
                      strokeWidth={2}
                      fill={`url(#grad-${k})`}
                    />
                  ) : null
                )}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export function BankStatsView() {
  const t = useTranslations("bankStats");
  const { currentBank } = useBank();
  const { features } = useFeatures();
  const observationsEnabled = features?.observations ?? false;
  const [stats, setStats] = useState<BankStats | null>(null);
  const [mentalModels, setMentalModels] = useState<MentalModelSummary[]>([]);
  const [loading, setLoading] = useState(false);

  const loadData = async () => {
    if (!currentBank) return;

    setLoading(true);
    try {
      const [statsData, mentalModelsData] = await Promise.all([
        client.getBankStats(currentBank),
        // The card counts every model's freshness, so it needs the whole set, not
        // the first page. It reloads every few seconds — metadata keeps the stored
        // reflect payloads off the wire.
        client.listAllMentalModels(currentBank, { detail: "metadata" }),
      ]);
      setStats(statsData as BankStats);
      setMentalModels(mentalModelsData);
    } catch (error) {
      console.error("Error loading bank stats:", error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (currentBank) {
      loadData();
      const interval = setInterval(loadData, 5000);
      return () => clearInterval(interval);
    }
  }, [currentBank]);

  if (loading && !stats) {
    return (
      <div className="flex items-center justify-center py-12">
        <Spinner size="lg" variant="jump" className="mx-auto mb-3" />
      </div>
    );
  }

  if (!stats || !currentBank) return null;

  // Done / pending / failed are shown side by side and must not overlap: the API's
  // pending_consolidation already excludes permanently failed memories, so those are
  // subtracted here too rather than being counted as done.
  const consolidatedDone = Math.max(
    0,
    stats.total_nodes - stats.pending_consolidation - (stats.failed_consolidation ?? 0)
  );

  return (
    <div className="space-y-8">
      {/* MEMORY STORE — unified card: top stat strip + composition + link types */}
      <section>
        <SectionHeading>{t("memoryStore")}</SectionHeading>
        <MemoryStoreCard stats={stats} observationsEnabled={observationsEnabled} />
      </section>

      {/* SYNTHESIS — consolidation, mental models, pages */}
      <section>
        <SectionHeading>{t("synthesisSection")}</SectionHeading>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          <ConsolidationCard
            done={consolidatedDone}
            pending={stats.pending_consolidation}
            failed={stats.failed_consolidation ?? 0}
            total={stats.total_nodes}
            lastConsolidatedAt={stats.last_consolidated_at}
            href={bankRoute(currentBank, "?view=data&subTab=observations")}
          />
          <MentalModelsCard
            models={mentalModels.filter((m) => !m.is_page)}
            title={t("mentalModels")}
            emptyLabel={t("noMentalModels")}
            Icon={Brain}
            href={bankRoute(currentBank, "?view=pages&pagesTab=models")}
            hints={{
              inSync: t("hintModelsInSync"),
              stale: t("hintModelsStale"),
              failed: t("hintModelsFailed"),
              last: t("hintModelsLast"),
            }}
          />
          <MentalModelsCard
            models={mentalModels.filter((m) => m.is_page)}
            title={t("pages")}
            emptyLabel={t("noPages")}
            Icon={BookOpen}
            href={bankRoute(currentBank, "?view=pages&pagesTab=pages")}
            hints={{
              inSync: t("hintPagesInSync"),
              stale: t("hintPagesStale"),
              failed: t("hintPagesFailed"),
              last: t("hintPagesLast"),
            }}
          />
        </div>
      </section>

      {/* ACTIVITY */}
      <section>
        <SectionHeading>{t("activity")}</SectionHeading>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div className="lg:col-span-2">
            {currentBank && (
              <MemoriesActivityChart
                bankId={currentBank}
                observationsEnabled={observationsEnabled}
              />
            )}
          </div>

          <OperationsCard byStatus={stats.operations_by_status || {}} />
        </div>
      </section>
    </div>
  );
}
