import { defineConfig } from 'vite';
import fs from 'node:fs';

// 开发期辅助：POST /__snap 保存渲染截图，供自动化验证画面效果
function snapEndpoint() {
  return {
    name: 'snap-endpoint',
    configureServer(server) {
      server.middlewares.use('/__snap', (req, res) => {
        if (req.method !== 'POST') { res.statusCode = 405; return res.end(); }
        let body = '';
        req.on('data', (c) => (body += c));
        req.on('end', () => {
          const m = body.match(/^data:image\/(\w+);base64,(.+)$/);
          if (m) {
            fs.writeFileSync(`snap.${m[1] === 'jpeg' ? 'jpg' : m[1]}`, Buffer.from(m[2], 'base64'));
            res.end('ok');
          } else { res.statusCode = 400; res.end('bad'); }
        });
      });
    },
  };
}

export default defineConfig({ plugins: [snapEndpoint()] });
