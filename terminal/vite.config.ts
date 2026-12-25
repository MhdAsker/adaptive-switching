import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwind from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwind()],
  server: {
    proxy: { "/api": { target: "http://127.0.0.1:8765", ws: true } },
  },
  build: {
    rollupOptions: { output: { manualChunks(id) {
      if (id.includes("/zrender/")) return "chart-renderer";
      if (id.includes("/echarts/")) return "charts";
    } } },
  },
});
