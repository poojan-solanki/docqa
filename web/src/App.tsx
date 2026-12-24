/** App shell: providers, top bar with animated nav, live worker indicator, ⌘K palette, routes. */
import { Suspense, lazy, useEffect, useState } from "react"
import { BrowserRouter, NavLink, Route, Routes, useLocation, useNavigate } from "react-router"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { useTheme } from "@/hooks/useTheme"
import { AnimatePresence, MotionConfig, motion } from "motion/react"
import { BarChart3, FileStack, MessageSquareText, Moon, Search, Sun } from "lucide-react"
import { MOCK } from "@/lib/api"
import { cn } from "@/lib/utils"
import { useDocuments } from "@/hooks/useDocuments"
import { Shimmer, StatusDot } from "@/components/bits"
import { Button } from "@/components/ui/button"
import { Toaster } from "@/components/ui/sonner"
import { TooltipProvider } from "@/components/ui/tooltip"
import {
  Command, CommandDialog, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList, CommandShortcut,
} from "@/components/ui/command"
// Route-level code splitting: react-pdf/pdf.js load with Ask, recharts with Metrics.
const Library = lazy(() => import("@/pages/Library"))
const Ask = lazy(() => import("@/pages/Ask"))
const MetricsPage = lazy(() => import("@/pages/Metrics"))

const queryClient = new QueryClient({ defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 1 } } })

const NAV = [
  { to: "/", label: "Library", icon: FileStack },
  { to: "/ask", label: "Ask", icon: MessageSquareText },
  { to: "/metrics", label: "Metrics", icon: BarChart3 },
]

export default function App() {
  return (
      <QueryClientProvider client={queryClient}>
        <MotionConfig reducedMotion="user">
          <TooltipProvider delayDuration={200}>
            <BrowserRouter>
              <Shell />
            </BrowserRouter>
            <Toaster position="bottom-right" />
          </TooltipProvider>
        </MotionConfig>
      </QueryClientProvider>
  )
}

function Shell() {
  const location = useLocation()
  const [paletteOpen, setPaletteOpen] = useState(false)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === "k" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault()
        setPaletteOpen((o) => !o)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  return (
    <div className="flex h-dvh flex-col">
      <header className="flex h-13 shrink-0 items-center gap-6 border-b bg-background/80 px-4 backdrop-blur">
        <div className="flex items-center gap-2">
          <Logo />
          <span className="text-[15px] font-semibold tracking-tight">docqa</span>
          {MOCK && (
            <span className="rounded-md border border-dashed px-1.5 py-px text-[10.5px] font-medium text-muted-foreground">mock data</span>
          )}
        </div>
        <nav className="flex items-center gap-1" aria-label="Main">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end className="relative rounded-md px-3 py-1.5 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring">
              {({ isActive }) => (
                <>
                  {isActive && (
                    <motion.span
                      layoutId="nav-pill"
                      className="absolute inset-0 z-0 rounded-md bg-accent"
                      transition={{ type: "spring", stiffness: 260, damping: 30 }}
                    />
                  )}
                  <span className={`relative z-10 flex items-center gap-1.5 transition-colors ${isActive ? "text-foreground" : "text-muted-foreground hover:text-foreground"}`}>
                    <Icon className="size-4" />
                    {label}
                  </span>
                </>
              )}
            </NavLink>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <WorkerIndicator />
          <Button variant="outline" size="sm" className="gap-2 text-muted-foreground" onClick={() => setPaletteOpen(true)}>
            <Search className="size-3.5" />
            <span className="hidden sm:inline">Search</span>
            <kbd className="num rounded border bg-muted px-1 text-[10px]">Ctrl K</kbd>
          </Button>
          <ThemeToggle />
        </div>
      </header>
      <main className="relative min-h-0 flex-1">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={location.pathname}
            className="absolute inset-0"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.16, ease: "easeOut" }}
          >
            <Suspense fallback={<div className="mx-auto max-w-[1320px] p-6"><Shimmer className="h-64 rounded-xl" /></div>}>
              <Routes location={location}>
                <Route path="/" element={<Library />} />
                <Route path="/ask" element={<Ask />} />
                <Route path="/metrics" element={<MetricsPage />} />
              </Routes>
            </Suspense>
          </motion.div>
        </AnimatePresence>
      </main>
      <Palette open={paletteOpen} onOpenChange={setPaletteOpen} />
    </div>
  )
}

function Logo() {
  // Two stacked pages with a highlight bar: "documents + evidence".
  return (
    <svg viewBox="0 0 24 24" className="size-6" aria-hidden>
      <rect x="6" y="2.5" width="13" height="16" rx="2.5" className="fill-muted stroke-border" />
      <rect x="3.5" y="5.5" width="13" height="16" rx="2.5" className="fill-surface stroke-foreground/50" strokeWidth="1.2" />
      <rect x="6" y="11" width="8" height="3" rx="1" className="fill-brand" />
      <rect x="6" y="16" width="5.5" height="1.4" rx=".7" className="fill-foreground/30" />
    </svg>
  )
}

/** "3 ingesting" with a breathing dot while workers are busy; calm "Idle" otherwise. */
function WorkerIndicator() {
  const { data } = useDocuments()
  const busy = data?.filter((d) => d.status === "processing" || d.status === "queued").length ?? 0
  // One element; colour and text change in place (no presence swap, so the header never shifts).
  return (
    <div className="flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs text-muted-foreground" aria-live="polite">
      <StatusDot className={cn("transition-colors duration-300", busy ? "text-brand-text" : "text-ok")} live={busy > 0} />
      {busy ? <span><span className="num text-foreground">{busy}</span> ingesting</span> : "Workers idle"}
    </div>
  )
}

function ThemeToggle() {
  const { theme, setTheme } = useTheme()
  const dark = theme === "dark"
  return (
    <Button variant="ghost" size="icon-sm" aria-label="Toggle theme" onClick={() => setTheme(dark ? "light" : "dark")}>
      <AnimatePresence mode="wait" initial={false}>
        <motion.span key={dark ? "moon" : "sun"} initial={{ rotate: -90, opacity: 0 }} animate={{ rotate: 0, opacity: 1 }} exit={{ rotate: 90, opacity: 0 }} transition={{ duration: 0.18 }}>
          {dark ? <Moon className="size-4" /> : <Sun className="size-4" />}
        </motion.span>
      </AnimatePresence>
    </Button>
  )
}

function Palette({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const navigate = useNavigate()
  const { data: docs = [] } = useDocuments()
  const { theme, setTheme } = useTheme()
  const go = (to: string) => {
    onOpenChange(false)
    navigate(to)
  }
  return (
    <CommandDialog open={open} onOpenChange={onOpenChange} title="Search" description="Jump to a screen or document">
      <Command>
        <CommandInput placeholder="Search documents, screens, actions..." />
        <CommandList>
          <CommandEmpty>No results.</CommandEmpty>
          <CommandGroup heading="Go to">
            {NAV.map(({ to, label, icon: Icon }) => (
              <CommandItem key={to} onSelect={() => go(to)}>
                <Icon /> {label}
              </CommandItem>
            ))}
          </CommandGroup>
          <CommandGroup heading="Ask about a document">
            {docs.map((d) => (
              <CommandItem key={d.id} value={`${d.filename} ${d.id}`} onSelect={() => go(`/ask?doc=${d.id}`)}>
                <StatusDot className={d.status === "done" ? "text-ok" : d.status === "failed" ? "text-bad" : "text-brand-text"} />
                <span className="truncate">{d.filename}</span>
                <CommandShortcut className="num">{d.page_count ?? "?"}p</CommandShortcut>
              </CommandItem>
            ))}
          </CommandGroup>
          <CommandGroup heading="Actions">
            <CommandItem
              onSelect={() => {
                setTheme(theme === "light" ? "dark" : "light")
                onOpenChange(false)
              }}
            >
              {theme === "light" ? <Moon /> : <Sun />} Toggle theme
            </CommandItem>
          </CommandGroup>
        </CommandList>
      </Command>
    </CommandDialog>
  )
}
