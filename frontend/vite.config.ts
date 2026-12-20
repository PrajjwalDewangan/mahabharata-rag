import path from "path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  build: {
    outDir: "../ui/dist",
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      "/chat": "http://127.0.0.1:8000",
      "/parvas": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/section": "http://127.0.0.1:8000",
      "/reset": "http://127.0.0.1:8000",
    },
  },
});
