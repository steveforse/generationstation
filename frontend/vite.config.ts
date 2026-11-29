import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

const rootDir = resolve(dirname(fileURLToPath(import.meta.url)), '..')

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, rootDir, '')
  const apiHost = env.GS_API_HOST || '127.0.0.1'
  const apiTargetHost = apiHost === '0.0.0.0' ? '127.0.0.1' : apiHost
  const apiTarget = `http://${apiTargetHost}:${env.GS_API_PORT || '8000'}`

  return {
    plugins: [react()],
    server: {
      host: env.GS_FRONTEND_HOST || 'localhost',
      port: Number(env.GS_FRONTEND_PORT || 5173),
      strictPort: true,
      proxy: {
        '/api': { target: apiTarget, changeOrigin: true },
        '/health': { target: apiTarget, changeOrigin: true },
      },
    },
  }
})
