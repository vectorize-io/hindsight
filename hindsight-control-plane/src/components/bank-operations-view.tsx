"use client";

import { useState, useEffect, useCallback, useRef } from "react";
import { useTranslations } from "next-intl";
import { useSearchParams } from "next/navigation";
import { TraceRuns } from "./llm-requests-view";
import { toast } from "sonner";
import { useBank } from "@/lib/bank-context";
import { client, type ControlPlaneClient, type OperationProgress } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  RefreshCw,
  Clock,
  AlertCircle,
  CheckCircle,
  X,
  RotateCcw,
  Code,
  Ban,
  Trash2,
  FileText,
  Download,
} from "lucide-react";
import { Spinner } from "@/components/ui/spinner";
import { DocumentChunkModal } from "./document-chunk-modal";
import { withBasePath } from "@/lib/base-path";
import { formatDurationMs, formatWatermark, operationDurationMs } from "@/lib/relative-time";

interface Operation {
  id: string;
  task_type: string;
  items_count: number;
  document_id: string | null;
  created_at: string;
  updated_at?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  status: string;
  error_message: string | null;
  next_retry_at?: string | null;
  progress?: OperationProgress | null;
}

interface ChildOperationStatus {
  operation_id: string;
  status: string;
  sub_batch_index: number | null;
  items_count: number | null;
  error_message: string | null;
}

/** Per-operation-type outcome payload the API reports under `details`.
 *  Discriminated by its own `operation_type`; refresh is the only type today. */
interface RefreshOperationDetail {
  operation_type: "refresh_mental_model";
  outcome: string;
  failure_reason?: string | null;
}

type OperationDetails =
  | {
      operation_id: string;
      status: string;
      operation_type: string | null;
      created_at: string | null;
      updated_at: string | null;
      started_at?: string | null;
      completed_at: string | null;
      error_message: string | null;
      next_retry_at?: string | null;
      progress?: OperationProgress | null;
      result_metadata?: {
        items_count?: number;
        total_tokens?: number;
        num_sub_batches?: number;
        is_parent?: boolean;
        [key: string]: any;
      } | null;
      details?: RefreshOperationDetail | null;
      child_operations?: ChildOperationStatus[] | null;
      task_payload?: Record<string, unknown> | null;
      error?: never; // Not present in success case
    }
  | {
      error: string; // Error state when loading fails
      operation_id?: never;
      status?: never;
      operation_type?: never;
      created_at?: never;
      updated_at?: never;
      started_at?: never;
      completed_at?: never;
      error_message?: never;
      next_retry_at?: never;
      progress?: never;
      result_metadata?: never;
      details?: never;
      child_operations?: never;
      task_payload?: never;
    };

const OPERATION_TYPE_VALUES = [
  "all",
  "retain",
  "consolidation",
  "refresh_mental_model",
  "file_convert_retain",
  "webhook_delivery",
  "graph_maintenance",
  "vector_index_maintenance",
  "export_documents",
  "import_documents",
  "export_bank",
  "import_bank",
  "clone_bank",
  "knowledge_ingest",
] as const;

const STATUS_FILTER_VALUES = [
  null,
  "pending",
  "processing",
  "completed",
  "failed",
  "cancelled",
] as const;

// The five job calls, from the memory-bank API or the knowledge-bank one: the same job table and
// shapes, but a knowledge bank's jobs are only served under /knowledge-banks.
// Looked up on each call, not bound at load: tests swap `client` for a partial fake.
type Ops = {
  list: ControlPlaneClient["listOperations"];
  get: ControlPlaneClient["getOperationStatus"];
  cancel: ControlPlaneClient["cancelOperation"];
  retry: ControlPlaneClient["retryOperation"];
  remove: ControlPlaneClient["deleteOperation"];
};
const MEMORY_BANK_OPS: Ops = {
  list: (...a) => client.listOperations(...a),
  get: (...a) => client.getOperationStatus(...a),
  cancel: (...a) => client.cancelOperation(...a),
  retry: (...a) => client.retryOperation(...a),
  remove: (...a) => client.deleteOperation(...a),
};
const KNOWLEDGE_BANK_OPS: Ops = {
  list: (...a) => client.listKnowledgeBankOperations(...a),
  get: (...a) => client.getKnowledgeBankOperation(...a),
  cancel: (...a) => client.cancelKnowledgeBankOperation(...a),
  retry: (...a) => client.retryKnowledgeBankOperation(...a),
  remove: (...a) => client.deleteKnowledgeBankOperation(...a),
};

export function BankOperationsView({
  bankId,
  knowledgeBank = false,
  hideTypeFilter = false,
}: {
  /** A bank outside the bank context: a knowledge bank, whose page keeps the context empty. */
  bankId?: string;
  /** `bankId` is a knowledge bank: its jobs come from the knowledge-bank API. */
  knowledgeBank?: boolean;
  /** For a bank with one kind of operation (a knowledge bank only ingests), where the filter has nothing to pick. */
  hideTypeFilter?: boolean;
} = {}) {
  const t = useTranslations("bankOperations");
  const { currentBank: contextBank } = useBank();
  const currentBank = bankId ?? contextBank;
  const ops = knowledgeBank ? KNOWLEDGE_BANK_OPS : MEMORY_BANK_OPS;
  const [operations, setOperations] = useState<Operation[]>([]);
  const [totalOperations, setTotalOperations] = useState(0);
  const [statusFilter, setStatusFilter] = useState<string | null>(null);
  const [taskTypeFilter, setTaskTypeFilter] = useState<string | null>(null);
  const [limit] = useState(10);
  const [offset, setOffset] = useState(0);
  const [cancellingOpId, setCancellingOpId] = useState<string | null>(null);
  const [retryingOpId, setRetryingOpId] = useState<string | null>(null);
  const [retryingAll, setRetryingAll] = useState(false);
  const [deletingOpId, setDeletingOpId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedOperation, setSelectedOperation] = useState<OperationDetails | null>(null);
  const [dialogOpen, setDialogOpen] = useState(false);
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [loadingPayload, setLoadingPayload] = useState(false);
  const [payloadLoadedFor, setPayloadLoadedFor] = useState<string | null>(null);
  const [documentModalId, setDocumentModalId] = useState<string | null>(null);
  // Ticks once a second so the "last heartbeat" relative time counts up live between
  // the 5s data polls — a heartbeat that keeps aging without the snapshot advancing is
  // the signal a job is stuck.
  const [nowMs, setNowMs] = useState(() => Date.now());

  const statusLabels: Record<string, string> = {
    all: t("status.all"),
    pending: t("status.pending"),
    processing: t("status.processing"),
    completed: t("status.completed"),
    failed: t("status.failed"),
    cancelled: t("status.cancelled"),
  };

  const operationTypeLabels: Record<string, string> = {
    all: t("operationType.all"),
    retain: t("operationType.retain"),
    consolidation: t("operationType.consolidation"),
    refresh_mental_model: t("operationType.refreshMentalModel"),
    file_convert_retain: t("operationType.fileConvertRetain"),
    webhook_delivery: t("operationType.webhookDelivery"),
    graph_maintenance: t("operationType.graphMaintenance"),
    vector_index_maintenance: t("operationType.vectorIndexMaintenance"),
    export_documents: t("operationType.exportDocuments"),
    import_documents: t("operationType.importDocuments"),
    export_bank: t("operationType.exportBank"),
    import_bank: t("operationType.importBank"),
    clone_bank: t("operationType.cloneBank"),
    knowledge_ingest: t("operationType.knowledgeIngest"),
  };

  const formatStatus = (status: string | null | undefined) =>
    status ? (statusLabels[status] ?? status) : t("unknown");

  const formatOperationType = (operationType: string | null | undefined) =>
    operationType ? (operationTypeLabels[operationType] ?? operationType) : t("notAvailable");

  const renderStatusBadge = (
    status: string | null | undefined,
    title?: string | null,
    nextRetryAt?: string | null
  ) => {
    const label = formatStatus(status);

    if (status === "pending") {
      // "Pending" alone cannot distinguish "queued, waiting for a worker" from
      // "deliberately held back until a known time" — which is what a refresh
      // parked by min_refresh_interval_seconds, or any extension-deferred task,
      // actually is. Without this the UI just looks stuck.
      const deferredUntil = nextRetryAt ? new Date(nextRetryAt) : null;
      if (deferredUntil && deferredUntil.getTime() > Date.now()) {
        return (
          <span
            className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-amber-500/10 text-amber-600 dark:text-amber-400 border border-amber-500/20"
            title={t("deferredUntilTitle", { time: deferredUntil.toLocaleString() })}
          >
            <Clock className="w-3 h-3" />
            {t("status.deferred")}
            <span className="opacity-70">
              {deferredUntil.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
            </span>
          </span>
        );
      }
      return (
        <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-amber-500/10 text-amber-600 dark:text-amber-400 border border-amber-500/20">
          <Clock className="w-3 h-3" />
          {label}
        </span>
      );
    }

    if (status === "processing") {
      return (
        <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-blue-500/10 text-blue-600 dark:text-blue-400 border border-blue-500/20">
          <Spinner size="xs" />
          {label}
        </span>
      );
    }

    if (status === "failed") {
      return (
        <span
          className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-red-500/10 text-red-600 dark:text-red-400 border border-red-500/20"
          title={title ?? undefined}
        >
          <AlertCircle className="w-3 h-3" />
          {label}
        </span>
      );
    }

    if (status === "completed") {
      return (
        <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
          <CheckCircle className="w-3 h-3" />
          {label}
        </span>
      );
    }

    if (status === "cancelled") {
      return (
        <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-gray-500/10 text-gray-600 dark:text-gray-400 border border-gray-500/20">
          <Ban className="w-3 h-3" />
          {label}
        </span>
      );
    }

    return (
      <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-medium bg-muted text-muted-foreground border border-border">
        {label}
      </span>
    );
  };

  // Compact "time since the snapshot was written", recomputed against the 1s tick so it
  // counts up live. Seconds granularity (unlike the minute-level bankStats helper) because
  // a heartbeat that hasn't moved for even ~30s on an active job is already suspicious.
  const formatHeartbeat = (atIso: string): string => {
    const at = new Date(atIso).getTime();
    if (Number.isNaN(at)) return "";
    const secs = Math.max(0, Math.round((nowMs - at) / 1000));
    if (secs < 5) return t("heartbeat.justNow");
    if (secs < 60) return t("heartbeat.secondsAgo", { secs });
    if (secs < 3600) return t("heartbeat.minutesAgo", { mins: Math.floor(secs / 60) });
    return t("heartbeat.hoursAgo", { hours: Math.floor(secs / 3600) });
  };

  // Start to end, or start to now while it runs: `nowMs` ticks every second while anything
  // is processing, so a running operation's duration counts up and a stuck one stands out.
  const formatRunTime = (startedAt?: string | null, endedAt?: string | null): string => {
    const ms = operationDurationMs(startedAt, endedAt, nowMs);
    return ms === null ? "—" : formatDurationMs(ms);
  };

  // Render the last-known progress snapshot for a running operation. The worker writes
  // it per LLM batch / sub-batch; a snapshot that keeps advancing (and a heartbeat that
  // stays fresh) means a healthy long-running job, a frozen one means it may be stuck.
  // `compact` keeps it to a single inline row for the table; the full form (with stage
  // label, counters and a labelled heartbeat) is used in the details dialog.
  const renderProgress = (
    progress: OperationProgress | null | undefined,
    opts?: { compact?: boolean }
  ) => {
    if (!progress) return null;
    const stageLabel = progress.stage.replace(/[._]/g, " ");
    const hasCounts =
      typeof progress.processed === "number" &&
      typeof progress.total === "number" &&
      progress.total > 0;
    const pct = hasCounts
      ? Math.min(100, Math.round((progress.processed! / progress.total!) * 100))
      : null;
    const heartbeat = progress.at ? formatHeartbeat(progress.at) : null;

    if (opts?.compact) {
      // Single line so the table row stays short: bar + count + heartbeat age. The stage
      // name and absolute timestamp move to the tooltip (and the details dialog).
      return (
        <div
          className="flex items-center gap-1.5 text-[11px] text-muted-foreground whitespace-nowrap"
          title={`${stageLabel}${progress.at ? ` — ${new Date(progress.at).toLocaleString()}` : ""}`}
        >
          {pct !== null && (
            <span className="h-1 w-14 shrink-0 rounded-full bg-muted overflow-hidden">
              <span
                className="block h-full rounded-full bg-blue-500/70"
                style={{ width: `${pct}%` }}
              />
            </span>
          )}
          {hasCounts && (
            <span className="font-mono">
              {progress.processed}/{progress.total}
            </span>
          )}
          {heartbeat && <span className="text-muted-foreground/70">· {heartbeat}</span>}
        </div>
      );
    }

    return (
      <div className="mt-1 space-y-1">
        <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
          <span className="capitalize">{stageLabel}</span>
          {hasCounts && (
            <span className="font-mono">
              {progress.processed}/{progress.total}
            </span>
          )}
        </div>
        {pct !== null && (
          <div className="h-1 w-24 rounded-full bg-muted overflow-hidden">
            <div className="h-full rounded-full bg-blue-500/70" style={{ width: `${pct}%` }} />
          </div>
        )}
        {progress.at && (
          <div
            className="flex items-center gap-1 text-[10px] text-muted-foreground/80"
            title={new Date(progress.at).toLocaleString()}
          >
            <Clock className="w-2.5 h-2.5" />
            <span>
              {t("field.lastHeartbeat")} · {formatHeartbeat(progress.at)}
            </span>
          </div>
        )}
      </div>
    );
  };

  const loadOperations = useCallback(
    async (
      newStatusFilter: string | null = statusFilter,
      newOffset: number = offset,
      newTaskTypeFilter: string | null = taskTypeFilter
    ) => {
      if (!currentBank) return;

      setLoading(true);
      try {
        const opsData = await ops.list(currentBank, {
          status: newStatusFilter || undefined,
          type: newTaskTypeFilter || undefined,
          limit,
          offset: newOffset,
          excludeParents: true,
        });
        setOperations(opsData.operations || []);
        setTotalOperations(opsData.total || 0);
        // Refresh the clock on every poll so relative times (e.g. the "Updated" column)
        // stay accurate even when nothing is processing and the 1s ticker is idle.
        setNowMs(Date.now());
      } catch (error) {
        console.error("Error loading operations:", error);
      } finally {
        setLoading(false);
      }
    },
    [ops, currentBank, statusFilter, offset, taskTypeFilter, limit]
  );

  const handleFilterChange = (newFilter: string | null) => {
    setStatusFilter(newFilter);
    setOffset(0);
    loadOperations(newFilter, 0, taskTypeFilter);
  };

  const handleTaskTypeFilterChange = (newTaskType: string | null) => {
    setTaskTypeFilter(newTaskType);
    setOffset(0);
    loadOperations(statusFilter, 0, newTaskType);
  };

  const handlePageChange = (newOffset: number) => {
    setOffset(newOffset);
    loadOperations(statusFilter, newOffset, taskTypeFilter);
  };

  const handleCancelOperation = async (operationId: string) => {
    if (!currentBank) return;

    setCancellingOpId(operationId);
    try {
      await ops.cancel(currentBank, operationId);
      await loadOperations();
    } catch (error) {
      // Error toast is shown automatically by the API client interceptor
    } finally {
      setCancellingOpId(null);
    }
  };

  const handleRetryOperation = async (operationId: string) => {
    if (!currentBank) return;

    setRetryingOpId(operationId);
    try {
      await ops.retry(currentBank, operationId);
      await loadOperations();
    } catch (error) {
      // Error toast is shown automatically by the API client interceptor
    } finally {
      setRetryingOpId(null);
    }
  };

  // Deferred = still pending but parked until a future time (e.g. a
  // provider-reported quota reset). Retry runs it now instead of waiting.
  const isDeferred = (op: { status?: string | null; next_retry_at?: string | null }) =>
    op.status === "pending" && !!op.next_retry_at && Date.parse(op.next_retry_at) > Date.now();

  // Retries only the failed and deferred operations on the current page, oldest first.
  // Sequential rather than Promise.all so a page of retries doesn't hit the API
  // at once; a failed call is skipped (the client already toasts it) and the
  // rest go on. Workers claim by created_at, which a retry keeps, so the oldest
  // also runs first.
  const handleRetryAll = async () => {
    if (!currentBank) return;
    const failed = operations
      .filter((op) => op.status === "failed" || isDeferred(op))
      .sort((a, b) => Date.parse(a.created_at) - Date.parse(b.created_at));
    setRetryingAll(true);
    let done = 0;
    for (const op of failed) {
      try {
        await ops.retry(currentBank, op.id);
        done++;
      } catch {
        // Error toast is shown automatically by the API client interceptor
      }
    }
    setRetryingAll(false);
    const notify = done === failed.length ? toast.success : toast.error;
    notify(t("retryAllDone", { done, total: failed.length }));
    await loadOperations();
  };
  const failedOnPage = operations.filter((op) => op.status === "failed" || isDeferred(op)).length;

  const handleDeleteOperation = async (operationId: string) => {
    if (!currentBank) return;

    setDeletingOpId(operationId);
    try {
      await ops.remove(currentBank, operationId);
      if (selectedOperation?.operation_id === operationId) {
        setDialogOpen(false);
        setSelectedOperation(null);
      }
      await loadOperations();
    } catch (error) {
      // Error toast is shown automatically by the API client interceptor
    } finally {
      setDeletingOpId(null);
    }
  };

  const handleOperationClick = async (operationId: string) => {
    if (!currentBank) return;

    setLoadingDetails(true);
    setDialogOpen(true);
    setPayloadLoadedFor(null);
    try {
      const details = await ops.get(currentBank, operationId);
      setSelectedOperation(details);
    } catch (error) {
      console.error("Error loading operation details:", error);
      setSelectedOperation({ error: t("operationDetailsLoadError") });
    } finally {
      setLoadingDetails(false);
    }
  };

  // `?operation=<id>` opens that operation's details, so a model call's trace can link here.
  const linkedOperationId = useSearchParams()?.get("operation") ?? null;
  useEffect(() => {
    if (linkedOperationId && currentBank && !knowledgeBank) handleOperationClick(linkedOperationId);
    // Open once per linked id; handleOperationClick is recreated every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [linkedOperationId, currentBank, knowledgeBank]);

  const handleLoadRaw = async () => {
    if (!currentBank || !selectedOperation?.operation_id) return;

    setLoadingPayload(true);
    try {
      const opId = selectedOperation.operation_id;
      const details = await ops.get(currentBank, opId, {
        includePayload: true,
      });
      setSelectedOperation(details);
      setPayloadLoadedFor(opId);
    } catch (error) {
      console.error("Error loading raw payload:", error);
    } finally {
      setLoadingPayload(false);
    }
  };

  // Poll faster while work is in flight so the progress bar / heartbeat feel live, and
  // back off to a calmer cadence when everything is terminal.
  const hasProcessing = operations.some((op) => op.status === "processing");
  useEffect(() => {
    if (currentBank) {
      loadOperations(statusFilter, offset, taskTypeFilter);
      const interval = setInterval(
        () => loadOperations(statusFilter, offset, taskTypeFilter),
        hasProcessing ? 2000 : 5000
      );
      return () => clearInterval(interval);
    }
  }, [currentBank, statusFilter, offset, taskTypeFilter, hasProcessing, loadOperations]);

  // Only tick the heartbeat clock while something is actually running — no point
  // re-rendering every second when every operation is in a terminal state.
  useEffect(() => {
    if (!hasProcessing) return;
    const tick = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(tick);
  }, [hasProcessing]);

  // Flash a row when it transitions into a terminal state, so a completion that lands
  // on a poll reads as a deliberate change rather than a silent badge swap. We diff the
  // status each load against the previous one and briefly mark the changed ids.
  const prevStatusRef = useRef<Record<string, string>>({});
  const [flashIds, setFlashIds] = useState<Set<string>>(new Set());
  useEffect(() => {
    const prev = prevStatusRef.current;
    const justFinished = operations
      .filter(
        (op) =>
          prev[op.id] &&
          prev[op.id] !== op.status &&
          (op.status === "completed" || op.status === "failed" || op.status === "cancelled")
      )
      .map((op) => op.id);
    prevStatusRef.current = Object.fromEntries(operations.map((op) => [op.id, op.status]));
    if (justFinished.length === 0) return;
    setFlashIds((s) => new Set([...s, ...justFinished]));
    const timer = setTimeout(
      () =>
        setFlashIds((s) => {
          const next = new Set(s);
          justFinished.forEach((id) => next.delete(id));
          return next;
        }),
      1200
    );
    return () => clearTimeout(timer);
  }, [operations]);

  if (!currentBank) return null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-lg font-semibold">{t("title")}</h3>
            <button
              onClick={() => loadOperations()}
              className="p-1 rounded hover:bg-muted transition-colors"
              title={t("refreshOperations")}
              disabled={loading}
            >
              <RefreshCw
                className={`w-4 h-4 text-muted-foreground hover:text-foreground ${loading ? "animate-spin" : ""}`}
              />
            </button>
          </div>
          <p className="text-sm text-muted-foreground">
            {t("operationCount", { count: totalOperations })}
            {statusFilter ? ` (${formatStatus(statusFilter)})` : ""}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 min-w-0">
          {(statusFilter === "failed" || statusFilter === "pending") && failedOnPage > 0 && (
            <Button variant="outline" size="sm" onClick={handleRetryAll} disabled={retryingAll}>
              {retryingAll ? <Spinner size="xs" /> : <RotateCcw className="w-3 h-3 mr-1" />}
              {t("action.retryAll", { count: failedOnPage })}
            </Button>
          )}
          {!hideTypeFilter && (
            <Select
              value={taskTypeFilter ?? "all"}
              onValueChange={(val) => handleTaskTypeFilterChange(val === "all" ? null : val)}
            >
              <SelectTrigger className="h-9 w-[180px] text-sm">
                <SelectValue placeholder={t("allTypes")} />
              </SelectTrigger>
              <SelectContent>
                {OPERATION_TYPE_VALUES.map((value) => (
                  <SelectItem key={value} value={value}>
                    <div>
                      <div>{operationTypeLabels[value]}</div>
                      {value !== "all" && (
                        <div className="text-xs text-muted-foreground font-mono">{value}</div>
                      )}
                    </div>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
          <div className="flex max-w-full gap-1 overflow-x-auto bg-muted p-1 rounded-lg">
            {STATUS_FILTER_VALUES.map((filter) => (
              <button
                key={filter ?? "all"}
                onClick={() => handleFilterChange(filter)}
                className={`shrink-0 whitespace-nowrap px-3 py-1.5 text-sm font-medium rounded-md transition-colors ${
                  statusFilter === filter
                    ? "bg-background shadow-sm"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {filter ? formatStatus(filter) : statusLabels.all}
              </button>
            ))}
          </div>
        </div>
      </div>
      <div>
        {operations.length > 0 ? (
          <>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead className="w-[100px]">{t("table.id")}</TableHead>
                    <TableHead>{t("table.type")}</TableHead>
                    <TableHead>{t("table.created")}</TableHead>
                    <TableHead>{t("field.started")}</TableHead>
                    <TableHead>{t("field.ended")}</TableHead>
                    <TableHead>{t("field.duration")}</TableHead>
                    <TableHead>{t("field.updated")}</TableHead>
                    {/* Fixed width so the row doesn't reflow when the inline progress
                        appears/disappears as an operation starts or finishes. */}
                    <TableHead className="w-[300px]">{t("table.status")}</TableHead>
                    {/* Fixed width + always-present label so the column doesn't grow
                        when a row's Cancel/Retry button appears. */}
                    <TableHead className="w-[150px]">{t("table.actions")}</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {operations.map((op) => (
                    <TableRow
                      key={op.id}
                      className={`cursor-pointer transition-colors duration-700 hover:bg-muted/50 ${
                        flashIds.has(op.id)
                          ? op.status === "completed"
                            ? "bg-emerald-500/15"
                            : "bg-red-500/15"
                          : op.status === "failed"
                            ? "bg-red-500/5"
                            : ""
                      }`}
                      onClick={() => handleOperationClick(op.id)}
                    >
                      <TableCell className="font-mono text-xs text-muted-foreground">
                        {op.id.substring(0, 8)}
                      </TableCell>
                      <TableCell className="font-medium" title={op.task_type}>
                        {formatOperationType(op.task_type)}
                      </TableCell>
                      <TableCell className="text-sm text-muted-foreground">
                        {new Date(op.created_at).toLocaleString()}
                      </TableCell>
                      {/* Short labels: the row already carries a full Created date, and
                          three of them side by side would crowd the table. Full time on hover. */}
                      {[op.started_at, op.completed_at].map((at, i) => (
                        <TableCell
                          key={i}
                          className="text-sm text-muted-foreground whitespace-nowrap"
                          title={at ? new Date(at).toLocaleString() : undefined}
                        >
                          {at ? formatWatermark(at) : "—"}
                        </TableCell>
                      ))}
                      <TableCell className="text-sm text-muted-foreground whitespace-nowrap tabular-nums">
                        {formatRunTime(op.started_at, op.completed_at)}
                      </TableCell>
                      <TableCell
                        className="text-sm text-muted-foreground"
                        title={op.updated_at ? new Date(op.updated_at).toLocaleString() : undefined}
                      >
                        {op.updated_at ? formatHeartbeat(op.updated_at) : "—"}
                      </TableCell>
                      <TableCell className="w-[300px]">
                        <div className="flex items-center gap-2 whitespace-nowrap">
                          {renderStatusBadge(op.status, op.error_message, op.next_retry_at)}
                          {op.status === "processing" &&
                            renderProgress(op.progress, { compact: true })}
                        </div>
                      </TableCell>
                      <TableCell className="w-[150px] whitespace-nowrap">
                        {(op.status === "pending" || op.status === "processing") && (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 text-xs text-muted-foreground hover:text-red-600 dark:hover:text-red-400"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleCancelOperation(op.id);
                            }}
                            disabled={cancellingOpId === op.id}
                          >
                            {cancellingOpId === op.id ? (
                              <Spinner size="xs" />
                            ) : (
                              <X className="w-3 h-3 mr-1" />
                            )}
                            {cancellingOpId === op.id ? "" : t("action.cancel")}
                          </Button>
                        )}
                        {(op.status === "failed" ||
                          op.status === "cancelled" ||
                          isDeferred(op)) && (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 text-xs text-muted-foreground hover:text-blue-600 dark:hover:text-blue-400"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleRetryOperation(op.id);
                            }}
                            disabled={retryingOpId === op.id}
                          >
                            {retryingOpId === op.id ? (
                              <Spinner size="xs" />
                            ) : (
                              <RotateCcw className="w-3 h-3 mr-1" />
                            )}
                            {retryingOpId === op.id ? "" : t("action.retry")}
                          </Button>
                        )}
                        {(op.status === "failed" ||
                          op.status === "cancelled" ||
                          op.status === "completed") && (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="h-7 text-xs text-muted-foreground hover:text-red-600 dark:hover:text-red-400"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteOperation(op.id);
                            }}
                            disabled={deletingOpId === op.id}
                          >
                            {deletingOpId === op.id ? (
                              <Spinner size="xs" />
                            ) : (
                              <Trash2 className="w-3 h-3 mr-1" />
                            )}
                            {deletingOpId === op.id ? "" : t("action.delete")}
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
            {/* Pagination */}
            {totalOperations > limit && (
              <div className="flex items-center justify-between mt-4 pt-4 border-t">
                <p className="text-sm text-muted-foreground">
                  {t("pagination", {
                    start: offset + 1,
                    end: Math.min(offset + limit, totalOperations),
                    total: totalOperations,
                  })}
                </p>
                <div className="flex gap-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => handlePageChange(Math.max(0, offset - limit))}
                    disabled={offset === 0}
                  >
                    {t("paginationPrevious")}
                  </Button>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => handlePageChange(offset + limit)}
                    disabled={offset + limit >= totalOperations}
                  >
                    {t("paginationNext")}
                  </Button>
                </div>
              </div>
            )}
          </>
        ) : (
          <p className="text-muted-foreground text-center py-8 text-sm">
            {statusFilter
              ? t("emptyStateWithStatus", { status: formatStatus(statusFilter) })
              : t("emptyState")}
          </p>
        )}
      </div>

      {/* Operation Details Dialog */}
      <Dialog open={dialogOpen} onOpenChange={setDialogOpen}>
        <DialogContent className="max-w-3xl max-h-[80vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle>{t("operationDetails")}</DialogTitle>
            <DialogDescription>
              {selectedOperation?.operation_id && (
                <span className="font-mono text-xs">{selectedOperation.operation_id}</span>
              )}
            </DialogDescription>
          </DialogHeader>
          {loadingDetails ? (
            <div className="flex items-center justify-center py-8">
              <Spinner size="md" variant="jump" />
            </div>
          ) : selectedOperation ? (
            <div className="space-y-4">
              {selectedOperation.error ? (
                <div className="text-red-600 dark:text-red-400">{selectedOperation.error}</div>
              ) : (
                <>
                  {/* Basic Info */}
                  <div className="grid grid-cols-2 gap-4">
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.status")}
                      </div>
                      <div className="mt-1">
                        {renderStatusBadge(
                          selectedOperation.status,
                          null,
                          selectedOperation.next_retry_at
                        )}
                      </div>
                    </div>
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.type")}
                      </div>
                      <div
                        className="mt-1 font-mono text-sm"
                        title={selectedOperation.operation_type ?? undefined}
                      >
                        {formatOperationType(selectedOperation.operation_type)}
                      </div>
                    </div>
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.created")}
                      </div>
                      <div className="mt-1 text-sm">
                        {selectedOperation.created_at
                          ? new Date(selectedOperation.created_at).toLocaleString()
                          : t("notAvailable")}
                      </div>
                    </div>
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.updated")}
                      </div>
                      <div className="mt-1 text-sm">
                        {selectedOperation.updated_at
                          ? new Date(selectedOperation.updated_at).toLocaleString()
                          : t("notAvailable")}
                      </div>
                    </div>
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.started")}
                      </div>
                      <div className="mt-1 text-sm">
                        {selectedOperation.started_at
                          ? new Date(selectedOperation.started_at).toLocaleString()
                          : "—"}
                      </div>
                    </div>
                    {/* "Ended", not "Completed": the time is also set when an operation
                        fails or is cancelled. */}
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.ended")}
                      </div>
                      <div className="mt-1 text-sm">
                        {selectedOperation.completed_at
                          ? new Date(selectedOperation.completed_at).toLocaleString()
                          : "—"}
                      </div>
                    </div>
                    <div>
                      <div className="text-sm font-medium text-muted-foreground">
                        {t("field.duration")}
                      </div>
                      <div className="mt-1 text-sm tabular-nums">
                        {(() => {
                          // The dialog holds the snapshot it opened with; the polled list row
                          // is fresher, so an operation that ends while the dialog is open
                          // stops counting instead of running on.
                          const live = operations.find(
                            (o) => o.id === selectedOperation.operation_id
                          );
                          return formatRunTime(
                            live?.started_at ?? selectedOperation.started_at,
                            live?.completed_at ?? selectedOperation.completed_at
                          );
                        })()}
                      </div>
                    </div>
                    {selectedOperation.result_metadata?.items_count !== undefined && (
                      <div>
                        <div className="text-sm font-medium text-muted-foreground">
                          {t("totalItems")}
                        </div>
                        <div className="mt-1 text-sm">
                          {selectedOperation.result_metadata.items_count}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Progress snapshot — only meaningful while the operation is in
                      flight. For a terminal operation the status badge + completed_at are
                      the truth; a leftover heartbeat would misleadingly read as in-progress. */}
                  {selectedOperation.status === "processing" && selectedOperation.progress && (
                    <div>
                      <div className="text-sm font-medium text-muted-foreground mb-1">
                        {t("field.progress")}
                      </div>
                      {renderProgress(selectedOperation.progress)}
                      {selectedOperation.operation_type === "consolidation" && (
                        <p className="mt-1.5 text-[11px] leading-snug text-muted-foreground/70">
                          {t("progressEstimateNote")}
                        </p>
                      )}
                    </div>
                  )}

                  {/* Action buttons */}
                  {(selectedOperation.status === "pending" ||
                    selectedOperation.status === "processing" ||
                    selectedOperation.status === "failed" ||
                    selectedOperation.status === "cancelled" ||
                    selectedOperation.status === "completed" ||
                    selectedOperation.result_metadata?.document_id) && (
                    <div className="flex flex-wrap gap-2">
                      {(selectedOperation.status === "pending" ||
                        selectedOperation.status === "processing") && (
                        <Button
                          variant="outline"
                          size="sm"
                          className="text-xs"
                          onClick={() => handleCancelOperation(selectedOperation.operation_id)}
                          disabled={cancellingOpId === selectedOperation.operation_id}
                        >
                          {cancellingOpId === selectedOperation.operation_id ? (
                            <Spinner size="xs" className="mr-1" />
                          ) : (
                            <X className="w-3 h-3 mr-1" />
                          )}
                          {t("action.cancel")}
                        </Button>
                      )}
                      {(selectedOperation.status === "failed" ||
                        selectedOperation.status === "cancelled" ||
                        isDeferred(selectedOperation)) && (
                        <Button
                          variant="outline"
                          size="sm"
                          className="text-xs"
                          onClick={() => handleRetryOperation(selectedOperation.operation_id)}
                          disabled={retryingOpId === selectedOperation.operation_id}
                        >
                          {retryingOpId === selectedOperation.operation_id ? (
                            <Spinner size="xs" className="mr-1" />
                          ) : (
                            <RotateCcw className="w-3 h-3 mr-1" />
                          )}
                          {t("action.retry")}
                        </Button>
                      )}
                      {(selectedOperation.status === "failed" ||
                        selectedOperation.status === "cancelled" ||
                        selectedOperation.status === "completed") && (
                        <Button
                          variant="outline"
                          size="sm"
                          className="text-xs"
                          onClick={() => handleDeleteOperation(selectedOperation.operation_id)}
                          disabled={deletingOpId === selectedOperation.operation_id}
                        >
                          {deletingOpId === selectedOperation.operation_id ? (
                            <Spinner size="xs" className="mr-1" />
                          ) : (
                            <Trash2 className="w-3 h-3 mr-1" />
                          )}
                          {t("action.delete")}
                        </Button>
                      )}
                      {selectedOperation.result_metadata?.document_id && (
                        <Button
                          variant="outline"
                          size="sm"
                          className="text-xs"
                          onClick={() =>
                            setDocumentModalId(
                              String(selectedOperation.result_metadata?.document_id)
                            )
                          }
                        >
                          <FileText className="w-3 h-3 mr-1" />
                          {t("viewDocument")}
                        </Button>
                      )}
                      {/* Export archives are downloadable straight from the completed
                          operation — the stored file is proxied through the CP so the
                          browser gets an attachment. */}
                      {selectedOperation.result_metadata?.download_url && (
                        <Button
                          variant="outline"
                          size="sm"
                          className="text-xs"
                          onClick={() => {
                            const url = withBasePath(
                              `/api/files/download?path=${encodeURIComponent(
                                String(selectedOperation.result_metadata?.download_url)
                              )}`
                            );
                            const a = document.createElement("a");
                            a.href = url;
                            a.download = String(
                              selectedOperation.result_metadata?.filename ?? "export.zip"
                            );
                            document.body.appendChild(a);
                            a.click();
                            a.remove();
                          }}
                        >
                          <Download className="w-3 h-3 mr-1" />
                          {t("action.download")}
                        </Button>
                      )}
                    </div>
                  )}

                  {/* Outcome details (typed, per-operation-type) */}
                  {selectedOperation.details && (
                    <div>
                      <div className="text-sm font-medium text-muted-foreground mb-2">
                        {t("outcomeDetails")}
                      </div>
                      <pre className="rounded-lg border bg-muted/30 p-3 text-xs font-mono overflow-x-auto max-h-96 whitespace-pre-wrap break-words">
                        {JSON.stringify(selectedOperation.details, null, 2)}
                      </pre>
                    </div>
                  )}

                  {/* Metadata */}
                  {selectedOperation.result_metadata &&
                    Object.keys(selectedOperation.result_metadata).length > 0 && (
                      <div>
                        <div className="text-sm font-medium text-muted-foreground mb-2">
                          {t("metadata")}
                        </div>
                        <pre className="rounded-lg border bg-muted/30 p-3 text-xs font-mono overflow-x-auto max-h-96 whitespace-pre-wrap break-words">
                          {JSON.stringify(selectedOperation.result_metadata, null, 2)}
                        </pre>
                      </div>
                    )}

                  {/* Error Message */}
                  {selectedOperation.error_message && (
                    <div className="rounded-lg border border-red-500/20 bg-red-500/5 p-3">
                      <div className="text-sm font-medium text-red-600 dark:text-red-400 mb-1">
                        {t("error")}
                      </div>
                      <div className="text-sm text-red-600/80 dark:text-red-400/80 font-mono">
                        {selectedOperation.error_message}
                      </div>
                    </div>
                  )}

                  {/* Model calls the operation's task made (a batch: its sub-batches'). */}
                  {currentBank && !knowledgeBank && selectedOperation.operation_id && (
                    <TraceRuns
                      key={selectedOperation.operation_id}
                      bankId={currentBank}
                      filter={{ operation_id: selectedOperation.operation_id }}
                      keep={(entry) => {
                        // An older server ignores the filter and returns every request.
                        const ids = new Set([
                          selectedOperation.operation_id,
                          ...(selectedOperation.child_operations ?? []).map((c) => c.operation_id),
                        ]);
                        return ids.has(String(entry.metadata?.operation_id ?? ""));
                      }}
                      wrap={(list) => (
                        <div>
                          <div className="text-sm font-medium text-muted-foreground mb-2">
                            {t("modelCalls")}
                          </div>
                          {list}
                        </div>
                      )}
                    />
                  )}

                  {/* Child Operations (for parent operations) */}
                  {selectedOperation.child_operations &&
                    selectedOperation.child_operations.length > 0 && (
                      <div>
                        <div className="text-sm font-medium text-muted-foreground mb-2">
                          {t("subBatchesCount", {
                            count:
                              selectedOperation.result_metadata?.num_sub_batches ||
                              selectedOperation.child_operations.length,
                          })}
                        </div>
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead className="w-[60px]">{t("table.index")}</TableHead>
                              <TableHead className="w-[100px]">{t("table.id")}</TableHead>
                              <TableHead className="w-[80px]">{t("table.items")}</TableHead>
                              <TableHead>{t("table.status")}</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {selectedOperation.child_operations.map((child) => (
                              <TableRow key={child.operation_id}>
                                <TableCell className="text-sm">{child.sub_batch_index}</TableCell>
                                <TableCell className="font-mono text-xs text-muted-foreground">
                                  {child.operation_id.substring(0, 8)}
                                </TableCell>
                                <TableCell className="text-sm">{child.items_count}</TableCell>
                                <TableCell>
                                  {renderStatusBadge(child.status, child.error_message)}
                                </TableCell>
                              </TableRow>
                            ))}
                          </TableBody>
                        </Table>
                      </div>
                    )}

                  {/* Raw payload */}
                  {(() => {
                    const loadedThisOp = payloadLoadedFor === selectedOperation.operation_id;
                    const hasPayload = !!selectedOperation.task_payload;
                    const isParent = !!selectedOperation.result_metadata?.is_parent;
                    return (
                      <div>
                        <div className="flex items-center justify-between mb-2">
                          <div className="text-sm font-medium text-muted-foreground">
                            {t("rawPayload")}
                          </div>
                          {!loadedThisOp && (
                            <Button
                              variant="outline"
                              size="sm"
                              className="h-7 text-xs"
                              onClick={handleLoadRaw}
                              disabled={loadingPayload}
                            >
                              {loadingPayload ? (
                                <Spinner size="xs" className="mr-1" />
                              ) : (
                                <Code className="w-3 h-3 mr-1" />
                              )}
                              {t("loadRaw")}
                            </Button>
                          )}
                        </div>
                        {hasPayload ? (
                          <pre className="rounded-lg border bg-muted/30 p-3 text-xs font-mono overflow-x-auto max-h-96 whitespace-pre-wrap break-words">
                            {JSON.stringify(selectedOperation.task_payload, null, 2)}
                          </pre>
                        ) : loadedThisOp ? (
                          <p className="text-xs text-muted-foreground">
                            {isParent ? t("rawPayloadParentHelp") : t("rawPayloadEmpty")}
                          </p>
                        ) : (
                          <p className="text-xs text-muted-foreground">{t("rawPayloadHelp")}</p>
                        )}
                      </div>
                    );
                  })()}
                </>
              )}
            </div>
          ) : null}
        </DialogContent>
      </Dialog>

      <DocumentChunkModal
        type="document"
        id={documentModalId}
        onClose={() => setDocumentModalId(null)}
      />
    </div>
  );
}
