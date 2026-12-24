/**
 * Metrics: KPI tiles with count-up numbers, latency per query (retrieval vs generation),
 * tokens per document, provider quota state with live countdowns, and recent queries.
 */
import { useEffect, useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { motion } from "motion/react"
import { Bar, BarChart, CartesianGrid, XAxis, YAxis } from "recharts"
import { CircleCheck, Clock, Gauge, OctagonPause } from "lucide-react"
import { api, type ProviderRow } from "@/lib/api"
import { CountUp, Shimmer, fmtAgo, fmtCompact, fmtInt, fmtMs } from "@/components/bits"
import {
  ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig,
} from "@/components/ui/chart"
import { cn } from "@/lib/utils"

const latencyConfig = {
  retrieval: { label: "Retrieval", color: "var(--chart-1)" },
  generation: { label: "Answer + verify", color: "var(--chart-2)" },
} satisfies ChartConfig
const tokensConfig = { tokens: { label: "Tokens", color: "var(--chart-1)" } } satisfies ChartConfig

export default function MetricsPage() {
  const { data, error } = useQuery({ queryKey: ["metrics"], queryFn: api.metrics, refetchInterval: 5000 })
  const t = data?.totals

  const tiles = t
    ? [
        { label: "Documents", value: t.documents, sub: `${fmtInt(t.pages)} pages` },
        { label: "Pages failed", value: t.pages_failed, sub: `${t.flags} flags raised`, tone: t.pages_failed ? "text-bad" : undefined },
        { label: "LLM tokens", value: t.tokens, sub: `${t.llm_failures} failed calls`, format: fmtCompact },
        { label: "Queries", value: t.queries, sub: `${t.refusals} refused (${t.queries ? Math.round((t.refusals / t.queries) * 100) : 0}%)` },
        { label: "Avg latency", value: t.avg_query_ms, sub: "per answered query", format: fmtMs },
      ]
    : []

  const latency = (data?.per_query ?? [])
    .filter((q) => q.status === "done" && q.total_ms)
    .slice(0, 30)
    .reverse()
    .map((q, i) => ({
      i: i + 1,
      question: q.question,
      retrieval: q.retrieval_ms ?? 0,
      generation: Math.max(0, (q.total_ms ?? 0) - (q.retrieval_ms ?? 0)),
    }))

  const tokens = [...(data?.per_document ?? [])]
    .filter((d) => d.tokens > 0)
    .sort((a, b) => b.tokens - a.tokens)
    .slice(0, 8)
    .map((d) => ({ name: d.filename.replace(/\.(pdf|png|jpe?g)$/i, ""), tokens: d.tokens }))

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-[1320px] flex-col gap-5 px-6 py-6">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Metrics</h1>
          <p className="mt-1 text-sm text-muted-foreground">Ingestion, answer latency and free-tier quota. Refreshes every 5 s.</p>
          {error && <p className="mt-2 text-sm text-bad">Cannot load metrics: {error.message}</p>}
        </div>

        <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
          {!t && Array.from({ length: 5 }, (_, i) => <Shimmer key={i} className="h-[104px] rounded-xl" />)}
          {tiles.map((k, i) => (
            <motion.div
              key={k.label}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0, transition: { delay: i * 0.05 } }}
              whileHover={{ y: -2, transition: { type: "spring", stiffness: 260, damping: 26 } }}
              className="panel flex flex-col gap-1 p-4"
            >
              <span className="text-xs text-muted-foreground">{k.label}</span>
              <CountUp value={k.value} format={k.format} className={cn("text-[28px] leading-tight font-medium", k.tone)} />
              <span className="text-xs text-muted-foreground">{k.sub}</span>
            </motion.div>
          ))}
        </div>

        <div className="grid gap-3 lg:grid-cols-[3fr_2fr]">
          <Panel title="Latency per query" hint="last 30 answered queries, oldest first">
            {latency.length ? (
              <ChartContainer config={latencyConfig} className="aspect-auto h-64 w-full">
                <BarChart data={latency} barCategoryGap={3}>
                  <CartesianGrid vertical={false} strokeOpacity={0.5} />
                  <XAxis dataKey="i" tickLine={false} axisLine={false} tickMargin={6} fontSize={11} />
                  <YAxis tickLine={false} axisLine={false} width={44} fontSize={11} tickFormatter={(v) => fmtMs(v)} />
                  <ChartTooltip
                    cursor={{ fillOpacity: 0.08 }}
                    content={
                      <ChartTooltipContent
                        labelFormatter={(_l, p) => <span className="block max-w-56 truncate">{p?.[0]?.payload?.question}</span>}
                        formatter={(v, name) => (
                          <div className="flex w-full items-center justify-between gap-4">
                            <span className="text-muted-foreground">{latencyConfig[name as keyof typeof latencyConfig]?.label}</span>
                            <span className="num">{fmtMs(Number(v))}</span>
                          </div>
                        )}
                      />
                    }
                  />
                  <ChartLegend content={<ChartLegendContent />} />
                  {/* 2px surface gap between stacked segments, rounded data end on top */}
                  <Bar dataKey="retrieval" stackId="a" fill="var(--color-retrieval)" stroke="var(--surface)" strokeWidth={2} />
                  <Bar dataKey="generation" stackId="a" fill="var(--color-generation)" stroke="var(--surface)" strokeWidth={2} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ChartContainer>
            ) : (
              <EmptyChart text={data ? "No answered queries yet." : undefined} />
            )}
          </Panel>

          <Panel title="Tokens per document" hint="ingestion-time LLM use (vision OCR, figure captions)">
            {tokens.length ? (
              <ChartContainer config={tokensConfig} className="aspect-auto h-64 w-full">
                <BarChart data={tokens} layout="vertical" margin={{ left: 4, right: 16 }} barCategoryGap={6}>
                  <XAxis type="number" hide />
                  <YAxis type="category" dataKey="name" tickLine={false} axisLine={false} width={150} fontSize={11} tickFormatter={(v: string) => (v.length > 22 ? v.slice(0, 21) + "…" : v)} />
                  <ChartTooltip cursor={{ fillOpacity: 0.08 }} content={<ChartTooltipContent formatter={(v) => <span className="num">{fmtInt(Number(v))} tokens</span>} />} />
                  <Bar dataKey="tokens" fill="var(--color-tokens)" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ChartContainer>
            ) : (
              <EmptyChart text={data ? "No ingestion tokens used yet." : undefined} />
            )}
          </Panel>
        </div>

        <Panel title="Providers" hint="free-tier fallback chain; state comes from the shared Postgres limiter">
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {(data?.providers ?? []).map((p, i) => <ProviderCard key={p.provider} p={p} i={i} />)}
            {!data && Array.from({ length: 4 }, (_, i) => <Shimmer key={i} className="h-28 rounded-xl" />)}
            {data?.providers.length === 0 && <p className="text-sm text-muted-foreground">No LLM calls recorded yet.</p>}
          </div>
        </Panel>

        <Panel title="Recent queries">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-left text-[11.5px] tracking-wide text-muted-foreground uppercase">
                  <th className="py-2 pr-3 font-medium">Question</th>
                  <th className="py-2 pr-3 font-medium">Result</th>
                  <th className="py-2 pr-3 text-right font-medium">Retrieval</th>
                  <th className="py-2 pr-3 text-right font-medium">Total</th>
                  <th className="py-2 pr-3 text-right font-medium">Tokens</th>
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 text-right font-medium">When</th>
                </tr>
              </thead>
              <tbody>
                {(data?.per_query ?? []).slice(0, 12).map((q) => (
                  <motion.tr key={q.id} initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="border-b last:border-0 hover:bg-accent/40">
                    <td className="max-w-[360px] truncate py-2 pr-3">{q.question}</td>
                    <td className="py-2 pr-3">
                      <span className={cn("text-xs", q.status === "failed" ? "text-bad" : q.refused ? "text-muted-foreground" : "text-ok")}>
                        {q.status === "failed" ? "failed" : q.refused ? "refused" : q.status === "running" ? "running" : "answered"}
                      </span>
                    </td>
                    <td className="num py-2 pr-3 text-right text-muted-foreground">{q.retrieval_ms != null ? fmtMs(q.retrieval_ms) : "–"}</td>
                    <td className="num py-2 pr-3 text-right">{q.total_ms != null ? fmtMs(q.total_ms) : "–"}</td>
                    <td className="num py-2 pr-3 text-right text-muted-foreground">{fmtInt(q.prompt_tokens + q.completion_tokens)}</td>
                    <td className="num truncate py-2 pr-3 text-xs text-muted-foreground">{q.provider ? `${q.provider} / ${q.model}` : "–"}</td>
                    <td className="py-2 text-right text-xs text-muted-foreground">{fmtAgo(q.created_at)}</td>
                  </motion.tr>
                ))}
                {data?.per_query.length === 0 && (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-sm text-muted-foreground">No questions asked yet.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </div>
  )
}

function Panel({ title, hint, children }: { title: string; hint?: string; children: React.ReactNode }) {
  return (
    <section className="panel p-4">
      <div className="mb-3 flex items-baseline gap-2">
        <h2 className="text-sm font-medium">{title}</h2>
        {hint && <span className="text-xs text-muted-foreground">{hint}</span>}
      </div>
      {children}
    </section>
  )
}

function EmptyChart({ text }: { text?: string }) {
  return text ? <p className="grid h-64 place-items-center text-sm text-muted-foreground">{text}</p> : <Shimmer className="h-64" />
}

/** Re-renders every second so cooldown countdowns tick. */
function useNow() {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [])
  return now
}

function ProviderCard({ p, i }: { p: ProviderRow; i: number }) {
  const now = useNow()
  const cooldown = p.cooldown_until ? new Date(p.cooldown_until).getTime() - now : 0
  const exhausted = p.exhausted_until ? new Date(p.exhausted_until).getTime() - now : 0
  const state =
    exhausted > 0
      ? { label: `Exhausted · ${new Date(p.exhausted_until!).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`, icon: OctagonPause, tone: "text-bad" }
      : cooldown > 0
        ? { label: `Cooldown ${Math.ceil(cooldown / 1000)}s`, icon: Clock, tone: "text-warn" }
        : { label: "Ready", icon: CircleCheck, tone: "text-ok" }
  const Icon = state.icon
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0, transition: { delay: i * 0.05 } }}
      className="flex flex-col gap-3 rounded-xl border bg-raised/50 p-3.5"
    >
      <div className="flex items-center gap-2">
        <Gauge className="size-4 text-muted-foreground" />
        <span className="font-medium capitalize">{p.provider}</span>
        <span className={cn("ml-auto flex shrink-0 items-center gap-1 text-xs tabular-nums", state.tone)}>
          <Icon className="size-3.5" />
          {state.label}
        </span>
      </div>
      <div className="grid grid-cols-3 gap-2 text-xs">
        <Stat label="Requests" value={fmtInt(p.requests_today)} />
        <Stat label="Tokens" value={fmtCompact(p.tokens_today)} />
        <Stat label="Failures" value={fmtInt(p.failures_today)} tone={p.failures_today ? "text-warn" : undefined} />
      </div>
      {cooldown > 0 && (
        <div className="relative h-1 overflow-hidden rounded-full bg-muted" aria-hidden>
          {/* drains as the cooldown runs out (assumes ~60 s windows) */}
          <div
            className="absolute inset-0 origin-left bg-warn transition-transform duration-1000 ease-linear motion-reduce:transition-none"
            style={{ transform: `scaleX(${Math.min(1, cooldown / 60_000)})` }}
          />
        </div>
      )}
    </motion.div>
  )
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div>
      <div className="text-muted-foreground">{label}</div>
      <div className={cn("num mt-0.5 text-sm", tone)}>{value}</div>
    </div>
  )
}
