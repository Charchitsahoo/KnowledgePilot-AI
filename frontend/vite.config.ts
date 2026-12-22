import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { loadEnv } from 'vite'
import { defineConfig } from 'vitest/config'

export default defineConfig(({ command, mode }) => {
  const env = { ...loadEnv(mode, process.cwd(), 'VITE_'), ...process.env }
  // A production build without an API URL would silently call localhost: fail the deploy.
  if (command === 'build' && mode === 'production') {
    const url = env.VITE_API_URL ?? ''
    if (!/^https:\/\/[^/\s]+$/.test(url.replace(/\/+$/, ''))) {
      throw new Error('VITE_API_URL must be set to the backend origin (https://..., no path) for production builds')
    }
  }
  return {
    plugins: [react(), tailwindcss()],
    server: { port: 5173 },
    build: { sourcemap: false },
    test: {
      environment: 'jsdom',
      setupFiles: ['./src/test/setup.ts'],
      css: false,
    },
  }
})
