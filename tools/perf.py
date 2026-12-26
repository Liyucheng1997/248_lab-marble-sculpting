"""播放时间轴的性能与画面：每隔几秒记录 GPU 帧耗时。"""
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--enable-unsafe-webgpu', '--enable-gpu']); pg = b.new_page(viewport={'width': 1600, 'height': 900}); log = []
    pg.on('console', lambda m: log.append(m.text) if m.type == 'error' else None); pg.on('pageerror', lambda e: log.append('ERR ' + str(e)))
    pg.goto('http://localhost:5173/?s=' + (sys.argv[2] if len(sys.argv) > 2 else 'apollo')); pg.wait_for_function('window.__app', timeout=40000); pg.click('#bWatch')
    pg.evaluate('window.fc=0;(function f(){fc++;requestAnimationFrame(f)})()')
    for i in range(8):
        a = pg.evaluate('fc'); pg.wait_for_timeout(4600); print('T=%.2f fps=%.0f gpu=%.1fms w=%d' % tuple(pg.evaluate(f'[__app.S.T,(fc-{a})/4.6,__app.R.ema,__app.R.w]'))); pg.screenshot(path=f'{sys.argv[1]}/w{i}.png')
    print(list(dict.fromkeys(log))); b.close()
