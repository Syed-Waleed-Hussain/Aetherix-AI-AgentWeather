import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwind from '@tailwindcss/vite'

const snapshotId = 'virtual:aetherix-snapshot'
const snapshotPath = new URL('./src/data/demo_snapshot.json', import.meta.url)

export default defineConfig({
  plugins: [
    react(),
    tailwind(),
    {
      name: 'aetherix-public-snapshot',
      resolveId(id) { if (id === snapshotId) return '\0' + id },
      load(id) {
        if (id === '\0' + snapshotId) {
          const raw = readFileSync(snapshotPath, 'utf8')
          return 'export default ' + JSON.stringify(JSON.parse(raw))
        }
      },
    },
  ],
  build: {
    rollupOptions: {
      output: {
        onlyExplicitManualChunks: true,
        manualChunks(id) {
          if (id.includes('/node_modules/gsap/')) return 'motion'
          if (id.endsWith('/three/build/three.core.js')) return 'three-core'
          if (id.endsWith('/three/build/three.module.js')) return 'three-renderer'
        },
      },
    },
  },
  server: { fs: { allow: [fileURLToPath(new URL('.', import.meta.url))] }, strictPort: true },
  test: { environment: 'jsdom', setupFiles: './src/testSetup.ts', env: { VITE_FEED_URL: 'off' } },
})
