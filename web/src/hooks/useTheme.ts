/** Dark/light theme: a `dark` class on <html>, saved in localStorage. Dark is the default. */
import { useSyncExternalStore } from "react"

type Theme = "dark" | "light"
const KEY = "docqa.theme"
const listeners = new Set<() => void>()

function apply(theme: Theme) {
  document.documentElement.classList.toggle("dark", theme === "dark")
  document.documentElement.style.colorScheme = theme
}
apply((localStorage.getItem(KEY) as Theme) ?? "dark")

const read = (): Theme => (document.documentElement.classList.contains("dark") ? "dark" : "light")

export function setTheme(theme: Theme) {
  localStorage.setItem(KEY, theme)
  apply(theme)
  listeners.forEach((l) => l())
}

export function useTheme() {
  const theme = useSyncExternalStore((l) => (listeners.add(l), () => listeners.delete(l)), read)
  return { theme, setTheme }
}
