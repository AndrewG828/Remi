import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Build straight into the Python package so `remi serve` can ship it.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/remi_music/web/static", emptyOutDir: true },
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
