/**
 * Source viewer: one PDF page (react-pdf) or one image, with cited regions drawn on top.
 * Bboxes are page fractions with a top-left origin (PLAN.md contract), so they are placed with
 * fractions of the measured sheet size and stay correct at any zoom. Boxes glide to a new region
 * with transform x/y (compositor) when the citation changes; a ring fades out on arrival.
 */
import { useCallback, useEffect, useRef, useState } from "react"
import { Document, Page, pdfjs } from "react-pdf"
import { AnimatePresence, motion } from "motion/react"
import { ChevronLeft, ChevronRight, FileText, Minus, Plus } from "lucide-react"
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

export function Viewer({
  doc,
  page,
  highlights,
  onPage,
  children,
}: {
  doc: ViewerDoc | null
  page: number
  highlights: BBox[]
  onPage: (page: number) => void
  children?: React.ReactNode // overlays such as the table drawer
}) {
  const [numPages, setNumPages] = useState(1)
  const [zoom, setZoom] = useState(1)
  const [width, setWidth] = useState(600)
  const scroller = useRef<HTMLDivElement>(null)
  const firstBox = useRef<HTMLDivElement>(null)
  const [sheet, setSheet] = useState({ w: 0, h: 0 })
  // Callback ref (React 19 cleanup): track the rendered page size; bboxes are fractions of it.
  const sheetRef = useCallback((el: HTMLDivElement | null) => {
    if (!el) return
    const ro = new ResizeObserver(([e]) =>
      setSheet((s) => (s.w === e.contentRect.width && s.h === e.contentRect.height ? s : { w: e.contentRect.width, h: e.contentRect.height })),
    )
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  const isImage = doc?.mime.startsWith("image/")
  const boxes = highlights.filter((b) => isImage || b.page_no === page)

  // Fit the page to the panel width (minus padding); the user zoom multiplies it.
  useEffect(() => {
    const el = scroller.current
    if (!el) return
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(240, e.contentRect.width - 48)))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])


  // Bring the first highlighted region into view once the page has rendered.
  useEffect(() => {
    const t = setTimeout(() => firstBox.current?.scrollIntoView({ behavior: "smooth", block: "center" }), 450)
    return () => clearTimeout(t)
  }, [highlights, page, doc?.id])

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

  const pageWidth = width * zoom
  const page_ = (
    <div ref={sheetRef} className="relative bg-white shadow-[0_0_0_1px_oklch(0_0_0/6%),0_20px_50px_-20px_oklch(0_0_0/50%)]" style={{ width: pageWidth }}>
      {isImage ? (
        <img src={doc.url} alt={doc.filename} className="block w-full" />
      ) : (
        <Page
          pageNumber={page}
          width={pageWidth}
          renderTextLayer={false}
          renderAnnotationLayer={false}
          loading={<Shimmer className="aspect-[1/1.3] w-full rounded-none" />}
        />
      )}
      {sheet.h > 0 &&
        boxes.map((b, i) => (
          <motion.div
            key={i}
            ref={i === 0 ? firstBox : undefined}
            className="pointer-events-none absolute top-0 left-0 rounded-[3px] border-2 border-hl bg-hl/15 will-change-transform"
            initial={{ opacity: 0, x: b.x0 * sheet.w, y: b.y0 * sheet.h, width: (b.x1 - b.x0) * sheet.w, height: (b.y1 - b.y0) * sheet.h }}
            animate={{ opacity: 1, x: b.x0 * sheet.w, y: b.y0 * sheet.h, width: (b.x1 - b.x0) * sheet.w, height: (b.y1 - b.y0) * sheet.h }}
            transition={{ type: "spring", stiffness: 200, damping: 28, opacity: { duration: 0.2 } }}
          >
            {/* arrival ring: transform + opacity only; re-keyed so it replays for each citation */}
            <motion.div
              key={`${page}-${b.x0}-${b.y0}`}
              className="absolute -inset-1 rounded-[5px] border-2 border-hl"
              initial={{ opacity: 0.7, scale: 1 }}
              animate={{ opacity: 0, scale: 1.12 }}
              transition={{ duration: 0.9, ease: "easeOut", delay: 0.2 }}
            />
          </motion.div>
        ))}
    </div>
  )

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
              <Button variant="ghost" size="icon-sm" aria-label="Previous page" disabled={page <= 1} onClick={() => onPage(page - 1)}>
                <ChevronLeft />
              </Button>
              <span className="num min-w-16 text-center text-xs">
                {page} <span className="text-muted-foreground">/ {numPages}</span>
              </span>
              <Button variant="ghost" size="icon-sm" aria-label="Next page" disabled={page >= numPages} onClick={() => onPage(page + 1)}>
                <ChevronRight />
              </Button>
            </>
          )}
        </div>
      </div>
      <div ref={scroller} className="relative flex-1 overflow-auto bg-muted/40 p-6">
        {isImage ? (
          <div className="mx-auto w-fit">{page_}</div>
        ) : (
          <Document
            key={doc.id}
            file={doc.url}
            onLoadSuccess={({ numPages }) => setNumPages(numPages)}
            loading={<Shimmer className="mx-auto aspect-[1/1.3] w-full max-w-[640px]" />}
            error={<p className="text-center text-sm text-bad">Could not load this PDF.</p>}
          >
            <AnimatePresence mode="popLayout" initial={false}>
              <motion.div
                key={page}
                className="mx-auto w-fit"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                transition={{ duration: 0.22, ease: "easeOut" }}
              >
                {page_}
              </motion.div>
            </AnimatePresence>
          </Document>
        )}
      </div>
      {children}
    </div>
  )
}
