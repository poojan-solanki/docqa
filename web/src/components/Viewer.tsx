/**
 * Source viewer: the whole PDF as one vertical scroll (react-pdf), or one image, with cited regions
 * drawn on top. Every page gets its real height up front (from the PDF's page sizes), so a citation
 * can smooth-scroll straight to its region on any page; only pages near the viewport render a canvas.
 * Bboxes are page fractions with a top-left origin (PLAN.md contract), so they are placed with
 * fractions of the page size and stay correct at any zoom.
 */
import { Suspense, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { Document, Page, pdfjs } from "react-pdf"
import { motion } from "motion/react"
import { ChevronDown, ChevronUp, FileText, Minus, Plus } from "lucide-react"
import type { BBox } from "@/lib/api"
import { Button } from "@/components/ui/button"
import { Shimmer } from "@/components/bits"

pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString()

export interface ViewerDoc {
  id: string
  filename: string
  mime: string
  url: string
}

const GAP = 16 // px between pages
const PAD = 24 // px around the page column (p-6)
const RENDER_MARGIN = 900 // px above/below the viewport where pages get a canvas
const MAX_LIVE = 14 // canvases kept alive, so scrolling back to a page does not redraw it

type PdfProxy = { numPages: number; getPage: (n: number) => Promise<{ getViewport: (o: { scale: number }) => { width: number; height: number } }> }

export function Viewer({
  doc,
  page,
  highlights,
  jumpKey,
  children,
}: {
  doc: ViewerDoc | null
  page: number
  highlights: BBox[]
  jumpKey?: unknown // changes on every citation click, so clicking the same one again scrolls back to it
  children?: React.ReactNode // overlays such as the table drawer
}) {
  const [zoom, setZoom] = useState(1)
  const [width, setWidth] = useState(0)
  const [ratios, setRatios] = useState<number[]>([]) // height / width per page
  const [current, setCurrent] = useState(1)
  const [live, setLive] = useState<number[]>([]) // pages with a canvas, most recently seen last
  const scroller = useRef<HTMLDivElement>(null)
  const jumping = useRef(false) // a citation jump is gliding: hold page rendering until it lands
  const isImage = doc?.mime.startsWith("image/")
  const pageWidth = Math.round((width || 600) * zoom)

  // Fit the page to the panel width (minus padding); the user zoom multiplies it. The scrollbar
  // gutter is reserved (scrollbar-gutter: stable), so the first scrollbar does not resize pages;
  // sub-8px changes are ignored so small panel drags do not re-render every canvas.
  useEffect(() => {
    const el = scroller.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => {
      const w = Math.max(240, Math.round(e.contentRect.width - 48))
      setWidth((old) => (Math.abs(old - w) < 8 ? old : w))
    })
    ro.observe(el)
    return () => ro.disconnect()
  }, [doc?.id])

  useEffect(() => {
    setRatios([])
    setLive([])
    setCurrent(1)
  }, [doc?.id])

  const onLoad = useCallback(async (pdf: PdfProxy) => {
    const pages = await Promise.all(Array.from({ length: pdf.numPages }, (_, i) => pdf.getPage(i + 1)))
    setRatios(pages.map((p) => { const v = p.getViewport({ scale: 1 }); return v.height / v.width }))
  }, [])

  // Page tops in px, from the known sizes: no layout reads needed to scroll anywhere.
  const tops = useMemo(() => {
    const out: number[] = []
    let y = PAD
    for (const r of ratios) {
      out.push(y)
      y += r * pageWidth + GAP
    }
    return out
  }, [ratios, pageWidth])

  const pageAt = useCallback((offset: number) => {
    let lo = 0, hi = tops.length - 1
    while (lo < hi) { // last page whose top is at or above offset
      const mid = (lo + hi + 1) >> 1
      if (tops[mid] <= offset) lo = mid
      else hi = mid - 1
    }
    return lo + 1
  }, [tops])

  // Give pages from..to a canvas; keep the most recent MAX_LIVE so scrolling back does not redraw.
  const keepLive = useCallback((from: number, to: number) => {
    setLive((old) => {
      const add = Array.from({ length: to - from + 1 }, (_, i) => from + i)
      if (add.every((n) => old.includes(n))) return old
      return [...old.filter((n) => !add.includes(n)), ...add].slice(-MAX_LIVE)
    })
  }, [])

  const syncVisible = useCallback(() => {
    const el = scroller.current
    if (!el || !tops.length) return
    setCurrent(pageAt(el.scrollTop + el.clientHeight / 2))
    if (jumping.current) return // mounting pages mid-glide is what made the first jump stutter
    keepLive(pageAt(Math.max(0, el.scrollTop - RENDER_MARGIN)), pageAt(el.scrollTop + el.clientHeight + RENDER_MARGIN))
  }, [pageAt, keepLive, tops.length])

  useEffect(() => {
    const el = scroller.current
    if (!el) return
    let raf = 0
    const onScroll = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(syncVisible) }
    el.addEventListener("scroll", onScroll, { passive: true })
    syncVisible()
    return () => { el.removeEventListener("scroll", onScroll); cancelAnimationFrame(raf) }
  }, [syncVisible])

  // Zoom: keep the same spot of the same page in view.
  const prevWidth = useRef(pageWidth)
  useLayoutEffect(() => {
    const el = scroller.current
    if (el && prevWidth.current !== pageWidth && prevWidth.current > 0 && !jumping.current) {
      el.scrollTop = PAD + (el.scrollTop - PAD) * (pageWidth / prevWidth.current)
    }
    prevWidth.current = pageWidth
  }, [pageWidth])

  const scrollToPage = useCallback(
    (n: number, frac = 0) => {
      const el = scroller.current
      if (!el) return
      const top = isImage ? PAD : tops[n - 1]
      if (top === undefined) return
      const h = isImage ? el.scrollHeight : (ratios[n - 1] ?? 0) * pageWidth
      const target = Math.max(0, frac ? top + frac * h - el.clientHeight / 3 : top - PAD / 2)
      if (!isImage) {
        // Draw the destination first, so the glide ends on a finished page.
        keepLive(pageAt(target), pageAt(target + el.clientHeight))
        // A far jump skips the pages in between: cut to one screen short, then glide the rest.
        const lead = el.clientHeight * 0.8
        if (Math.abs(target - el.scrollTop) > lead * 2.5) el.scrollTop = target + (target > el.scrollTop ? -lead : lead)
      }
      if (Math.abs(target - el.scrollTop) < 2) return
      jumping.current = true
      const done = () => {
        jumping.current = false
        el.removeEventListener("scrollend", done)
        clearTimeout(timer)
        syncVisible()
      }
      const timer = setTimeout(done, 900) // browsers without scrollend
      el.addEventListener("scrollend", done)
      el.scrollTo({ top: target, behavior: "smooth" })
    },
    [tops, ratios, pageWidth, isImage, pageAt, keepLive, syncVisible],
  )

  // Citation click: glide to the first cited region (or the page top). Runs again once the page
  // sizes are known after the document loads, so jumping into a freshly opened PDF also lands.
  const ready = isImage || ratios.length > 0
  useEffect(() => {
    if (!ready) return
    const first = highlights.find((b) => isImage || b.page_no === page) ?? highlights[0]
    scrollToPage(first && !isImage ? first.page_no : page, first ? first.y0 : 0)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jumpKey, doc?.id, ready])

  // Cited boxes per page, stable across re-renders (the chat re-renders on every streamed token).
  const hlKey = JSON.stringify(highlights)
  const boxesByPage = useMemo(() => {
    const m = new Map<number, BBox[]>()
    for (const b of JSON.parse(hlKey) as BBox[]) m.set(b.page_no, [...(m.get(b.page_no) ?? []), b])
    return m
  }, [hlKey])

  if (!doc) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-center text-sm text-muted-foreground">
        <div className="grid size-11 place-items-center rounded-xl border bg-surface">
          <FileText className="size-5" />
        </div>
        <p className="max-w-64">Click a citation to open its page here with the cited region highlighted.</p>
      </div>
    )
  }

  const numPages = ratios.length || 1

  return (
    <div className="relative flex h-full flex-col">
      <div className="flex h-11 shrink-0 items-center gap-2 border-b px-3">
        <FileText className="size-4 text-muted-foreground" />
        <span className="truncate text-sm font-medium">{doc.filename}</span>
        <div className="ml-auto flex items-center gap-0.5">
          <Button variant="ghost" size="icon-sm" aria-label="Zoom out" onClick={() => setZoom((z) => Math.max(0.6, z - 0.2))}>
            <Minus />
          </Button>
          <span className="num w-10 text-center text-xs text-muted-foreground">{Math.round(zoom * 100)}%</span>
          <Button variant="ghost" size="icon-sm" aria-label="Zoom in" onClick={() => setZoom((z) => Math.min(2.4, z + 0.2))}>
            <Plus />
          </Button>
          {!isImage && (
            <>
              <div className="mx-1 h-4 w-px bg-border" />
              <Button variant="ghost" size="icon-sm" aria-label="Previous page" disabled={current <= 1} onClick={() => scrollToPage(current - 1)}>
                <ChevronUp />
              </Button>
              <span className="num min-w-16 text-center text-xs">
                {current} <span className="text-muted-foreground">/ {numPages}</span>
              </span>
              <Button variant="ghost" size="icon-sm" aria-label="Next page" disabled={current >= numPages} onClick={() => scrollToPage(current + 1)}>
                <ChevronDown />
              </Button>
            </>
          )}
        </div>
      </div>
      <div ref={scroller} className="relative flex-1 overflow-auto bg-muted/40 p-6 [overflow-anchor:none] [scrollbar-gutter:stable]">
        {isImage ? (
          <Sheet width={pageWidth} boxes={highlights}>
            <img src={doc.url} alt={doc.filename} className="block w-full" />
          </Sheet>
        ) : (
          // react-pdf 11 suspends while the file and each page load. Without boundaries here the
          // nearest one is the router's, which blanks the whole app (chat included) on every load.
          <Suspense fallback={<Shimmer className="mx-auto aspect-[1/1.3] w-full max-w-[640px]" />}>
            <Document
              key={doc.id}
              file={doc.url}
              onLoadSuccess={onLoad as never}
              loading={<Shimmer className="mx-auto aspect-[1/1.3] w-full max-w-[640px]" />}
              error={<p className="text-center text-sm text-bad">Could not load this PDF.</p>}
            >
              <div className="flex flex-col items-center" style={{ gap: GAP }}>
                {ratios.map((r, i) => (
                  <PdfSheet key={i + 1} n={i + 1} width={pageWidth} height={r * pageWidth}
                            boxes={boxesByPage.get(i + 1) ?? NONE} draw={live.includes(i + 1)} />
                ))}
              </div>
            </Document>
          </Suspense>
        )}
      </div>
      {children}
    </div>
  )
}

const NONE: BBox[] = []

/** One PDF page slot: always its full size, a canvas only while `draw` (near the viewport).
 * Memoized, so scrolling (which moves the page counter) does not re-render every page. */
const PdfSheet = memo(function PdfSheet({ n, width, height, boxes, draw }: { n: number; width: number; height: number; boxes: BBox[]; draw: boolean }) {
  return (
    <Sheet width={width} height={height} boxes={boxes}>
      {draw ? (
        <Suspense fallback={<Shimmer className="h-full w-full rounded-none" />}>
          <PdfPage n={n} width={width} />
        </Suspense>
      ) : <div className="num grid h-full place-items-center text-xs text-muted-foreground/60">{n}</div>}
    </Sheet>
  )
})

const PdfPage = memo(function PdfPage({ n, width }: { n: number; width: number }) {
  return (
    <Page
      pageNumber={n}
      width={width}
      renderTextLayer={false}
      renderAnnotationLayer={false}
      loading={<Shimmer className="h-full w-full rounded-none" />}
    />
  )
})

/** One page sheet with its cited regions; boxes are fractions of the sheet size. */
function Sheet({ width, height, boxes, children }: { width: number; height?: number; boxes: BBox[]; children: React.ReactNode }) {
  const [measured, setMeasured] = useState(0)
  const ref = useCallback((el: HTMLDivElement | null) => {
    if (!el || height !== undefined) return
    const ro = new ResizeObserver(([e]) => setMeasured(e.contentRect.height))
    ro.observe(el)
    return () => ro.disconnect()
  }, [height])
  const h = height ?? measured
  return (
    <div
      ref={ref}
      className="relative mx-auto overflow-hidden bg-white shadow-[0_0_0_1px_oklch(0_0_0/6%),0_20px_50px_-20px_oklch(0_0_0/50%)]"
      style={{ width, height }}
    >
      {children}
      {h > 0 &&
        boxes.map((b, i) => (
          <motion.div
            key={`${i}-${b.x0}-${b.y0}`}
            className="pointer-events-none absolute top-0 left-0 rounded-[3px] border-2 border-hl bg-hl/15 will-change-transform"
            style={{ x: b.x0 * width, y: b.y0 * h, width: (b.x1 - b.x0) * width, height: (b.y1 - b.y0) * h }}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.25 }}
          >
            {/* arrival ring: transform + opacity only, replays for each new citation */}
            <motion.div
              className="absolute -inset-1 rounded-[5px] border-2 border-hl"
              initial={{ opacity: 0.7, scale: 1 }}
              animate={{ opacity: 0, scale: 1.12 }}
              transition={{ duration: 0.9, ease: "easeOut", delay: 0.45 }}
            />
          </motion.div>
        ))}
    </div>
  )
}
