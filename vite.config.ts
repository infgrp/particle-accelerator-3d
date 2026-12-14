import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// GitHub Pages 의 하위 경로(/저장소이름/)에서도 열리도록 상대 경로로 빌드한다
export default defineConfig({
  base: "./",
  plugins: [react()],
  worker: { format: "es" },
  build: { chunkSizeWarningLimit: 8000, target: "es2022" },
});
