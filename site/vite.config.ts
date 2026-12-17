import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
  base: '/',
  worker: {
    format: 'es',
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    emptyOutDir: true,
    assetsInlineLimit: 4096,
    rollupOptions: {
      input: {
        main: resolve(__dirname, 'index.html'),
        demo: resolve(__dirname, 'demo/index.html'),
      },
    },
  },
  server: {
    host: '127.0.0.1',
    port: 9960,
    strictPort: true,
  },
  preview: {
    host: '127.0.0.1',
    port: 9960,
    strictPort: true,
    allowedHosts: ['.ts.net', 'localhost', '127.0.0.1'],
  },
});
