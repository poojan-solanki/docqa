/** Extracted table (GET /api/tables/{id}) as a grid; shown in a dialog or inline in the viewer. */
import { useQuery } from "@tanstack/react-query"
import { motion } from "motion/react"
import { api } from "@/lib/api"
import { Shimmer } from "@/components/bits"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"

const isNumber = (s: string) => /^[\s$€£₹(+-]*[\d.,]+[)%]?\s*$/.test(s)

export function TableView({ tableId }: { tableId: string }) {
  const { data, isLoading, error } = useQuery({ queryKey: ["table", tableId], queryFn: () => api.getTable(tableId) })
  if (error) return <p className="p-4 text-sm text-bad">{String(error)}</p>
  if (isLoading || !data) return <Shimmer className="h-40" />
  return (
    <div className="overflow-auto rounded-lg border">
      <table className="w-full text-[13px]">
        <thead className="sticky top-0 bg-raised">
          <tr>
            {data.header.map((h, i) => (
              <th key={i} className={`border-b px-3 py-2 font-medium whitespace-nowrap ${i ? "text-right" : "text-left"}`}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.rows.map((row, r) => (
            <motion.tr
              key={r}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0, transition: { delay: Math.min(r * 0.03, 0.5) } }}
              className="border-b last:border-0 hover:bg-accent/40"
            >
              {row.map((cell, c) => (
                <td key={c} className={`px-3 py-1.5 ${isNumber(cell) ? "num text-right" : c ? "text-right" : ""}`}>{cell}</td>
              ))}
            </motion.tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function TableDialog({ tableId, onClose }: { tableId: string | null; onClose: () => void }) {
  const { data } = useQuery({ queryKey: ["table", tableId], queryFn: () => api.getTable(tableId!), enabled: !!tableId })
  return (
    <Dialog open={!!tableId} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-w-3xl sm:max-w-3xl">
        <DialogHeader>
          <DialogTitle>{data?.caption ?? "Table"}</DialogTitle>
          <DialogDescription className="num">
            {data ? `page ${data.page_no} · ${data.n_rows} rows × ${data.n_cols} columns` : "Loading"}
          </DialogDescription>
        </DialogHeader>
        {tableId && <TableView tableId={tableId} />}
      </DialogContent>
    </Dialog>
  )
}
