import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

// `npm run dev` serves the studio on :5174. A server added with the base URL
// "/aitk" goes through this proxy to AITK_API (default http://127.0.0.1:8675),
// so local development needs no CORS setup on the server.
const target = process.env.AITK_API ?? 'http://127.0.0.1:8675';

const here = (p: string) => fileURLToPath(new URL(p, import.meta.url));
const repoRoot = here('../../');
const upstreamSrc = here('../../ui/src/');
const upstreamPublic = here('../../ui/public/');

// Upstream's job-editor definitions (upstream/entry.ts) are compiled in, not
// fetched: `@/` is ui/src, except the modules a browser outside Next cannot
// run, which are swapped for upstream/shims.
const shims: Record<string, string> = {
  '@/helpers/basic': here('./upstream/shims/basic.ts'),
  '@/utils/readKey': here('./upstream/shims/readKey.ts'),
  '@/components/formInputs': here('./upstream/shims/formInputs.tsx'),
  'next/link': here('./upstream/shims/link.tsx'),
  'react-icons/io5': here('./upstream/shims/icons.tsx'),
  'virtual:aitk-upstream': here('./upstream/entry.ts'),
};

function upstream(): Plugin {
  return {
    name: 'aitk-upstream',
    enforce: 'pre',
    async resolveId(source, importer) {
      if (source in shims) return shims[source];
      if (source.startsWith('@/')) return this.resolve(upstreamSrc + source.slice(2), importer, { skipSelf: true });
      return null;
    },
    // upstream's help text shows images from its public folder by absolute URL
    // (<img src="/imgs/diff_guidance.png">), which the studio (served under
    // /studio/) does not have: make each one a bundled asset instead
    transform(code, id) {
      if (!id.replace(/\\/g, '/').startsWith(upstreamSrc.replace(/\\/g, '/')) || !code.includes('src="/imgs/')) return null;
      const rel = path.relative(path.dirname(id), path.join(upstreamPublic, 'imgs')).replace(/\\/g, '/');
      return code.replace(/src="\/imgs\/([^"]+)"/g, (_m, f) => `src={new URL(${JSON.stringify(`${rel}/${f}`)}, import.meta.url).href}`);
    },
  };
}

export default defineConfig({
  plugins: [upstream(), react()],
  base: './',
  // upstream's files resolve react from their own folder otherwise
  resolve: { dedupe: ['react', 'react-dom'] },
  server: {
    port: 5174,
    fs: { allow: [repoRoot] },
    proxy: {
      '/aitk': {
        target,
        changeOrigin: true,
        rewrite: p => p.replace(/^\/aitk/, ''),
        // to the server this is a same-origin call: without this its CSRF check
        // would refuse writes carrying the dev page's Origin
        configure: proxy => proxy.on('proxyReq', req => req.removeHeader('origin')),
      },
    },
  },
});
