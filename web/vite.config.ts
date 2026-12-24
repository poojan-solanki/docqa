import path from 'node:path'
import fs from 'node:fs'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig, type Plugin } from 'vite'

// Dev-only: serve sample files from ../resources at /mock-files/* so mock mode can show real pages.
const resources = path.resolve(import.meta.dirname, '../resources')
const mockFiles: Plugin = {
  name: 'mock-files',
  configureServer(server) {
    server.middlewares.use('/mock-files', (req, res, next) => {
      const file = path.join(resources, decodeURIComponent(req.url ?? '').split('?')[0])
      if (!file.startsWith(resources) || !fs.existsSync(file)) return next()
      res.setHeader('Content-Type', file.endsWith('.pdf') ? 'application/pdf' : 'image/png')
      fs.createReadStream(file).pipe(res)
    })
  },
}

export default defineConfig({
  plugins: [react(), tailwindcss(), mockFiles],
  resolve: { alias: { '@': path.resolve(import.meta.dirname, './src') } },
  // pdf.js (Ask route only) is ~400 kB on its own; everything else is split per route.
  build: { chunkSizeWarningLimit: 800 },
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8010' },
  },
})
