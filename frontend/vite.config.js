import { defineConfig } from 'vite'
import { fileURLToPath } from 'node:url'

export default defineConfig({
  esbuild: { jsx: 'automatic' },
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
    fs: { allow: [fileURLToPath(new URL('..', import.meta.url))] },
  },
})
