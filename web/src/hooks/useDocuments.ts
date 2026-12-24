import { useQuery } from "@tanstack/react-query"
import { api } from "@/lib/api"

/** Shared documents query; polls fast only while something is being ingested. */
export function useDocuments() {
  return useQuery({
    queryKey: ["documents"],
    queryFn: api.listDocuments,
    refetchInterval: (q) => (q.state.data?.some((d) => d.status === "processing" || d.status === "queued") ? 1500 : 10_000),
  })
}
