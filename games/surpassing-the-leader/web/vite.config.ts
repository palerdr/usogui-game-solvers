import { defineConfig } from "vite";

// constraint: Vite serves public/ (art, audio, fonts) at the site root itself, so only /api goes to the Python server.
const BACKEND = "http://127.0.0.1:8000";

export default defineConfig({
  server: {
    port: 5173,
    proxy: {
      "/api": { target: BACKEND, changeOrigin: true },
    },
  },
});
