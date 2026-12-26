"""无头 Chrome 截图：python tools/shot.py 输出目录 "名称=查询串@步数@页面脚本" ..."""
import sys, time
from playwright.sync_api import sync_playwright
out = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--enable-unsafe-webgpu', '--enable-gpu'])
    for a in sys.argv[2:]:
        name, q = a.split('=', 1); q, n, js = (q.split('@', 2) + ['60', ''])[:3] if q.count('@') < 2 else q.split('@', 2)
        size = (390, 844) if 'mobile' in name else (1600, 900)
        pg = b.new_page(viewport={'width': size[0], 'height': size[1]}); log = []
        pg.on('console', lambda m: log.append(m.text) if m.type in ('error', 'warning') else None); pg.on('pageerror', lambda e: log.append('ERR ' + str(e)))
        pg.goto('http://localhost:5173/?' + q)
        try: pg.wait_for_function('window.__app||!document.querySelector("#fail").hidden', timeout=40000)
        except Exception: log.append('timeout')
        if js: pg.evaluate('(async()=>{const A=__app,W=(ms)=>new Promise(r=>setTimeout(r,ms));' + js + '})()')
        pg.evaluate(f'(async()=>{{const A=__app;for(let i=0;i<{n};i++){{A.step(.016);if(i%6==5)await A.R.d.queue.onSubmittedWorkDone()}}}})()')
        pg.screenshot(path=f'{out}/{name}.png'); print(name, pg.evaluate('[__app.R.w,__app.R.h,__app.R.spp,__app.R.ema.toFixed(1),__app.S.T,JSON.stringify(__app.prog())]'))
        for l in dict.fromkeys(log): print('  !', l[:900])
        pg.close()
    b.close()
