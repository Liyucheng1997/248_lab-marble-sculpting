"""真实交互流程测试（合成事件，不碰系统鼠标）：雕刻、撤销、旋转、缩放、播放。"""
import sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', headless=True, args=['--enable-unsafe-webgpu', '--enable-gpu']); pg = b.new_page(viewport={'width': 1600, 'height': 900}); log = []
    pg.on('console', lambda m: log.append(m.text) if m.type == 'error' else None); pg.on('pageerror', lambda e: log.append('ERR ' + str(e)))
    pg.goto((sys.argv[2] if len(sys.argv) > 2 else 'http://localhost:5173/') + '?debug'); pg.wait_for_function('window.__app', timeout=40000); st = lambda: pg.evaluate('({T:+__app.S.T.toFixed(3),mode:__app.S.mode,undo:__app.stone.undoList.length,prog:__app.prog(),ema:+__app.R.ema.toFixed(1),px:__app.R.w,chips:__app.R.fx.chips.length,hover:!!__app.hover()})')
    pg.click('#bStart'); pg.wait_for_timeout(2500); print('start', st())
    pg.mouse.move(760, 300); pg.wait_for_timeout(400); print('hover', st())
    pg.mouse.down()
    for i in range(40): pg.mouse.move(700 + (i * 37) % 200, 260 + i * 5); pg.wait_for_timeout(60)
    pg.screenshot(path=out + '/p1.png'); pg.mouse.up(); pg.wait_for_timeout(1200); a = st(); print('carved', a)
    pg.keyboard.press('z'); pg.wait_for_timeout(1500); c = st(); print('undone', c)
    pg.keyboard.press('1'); pg.mouse.move(800, 250); pg.mouse.down(); pg.wait_for_timeout(1500); pg.mouse.up()
    pg.mouse.move(800, 300); pg.mouse.down(button='right'); pg.mouse.move(1000, 320, steps=8); pg.mouse.up(button='right'); pg.mouse.wheel(0, -500); pg.wait_for_timeout(1200); print('orbit', pg.evaluate('JSON.stringify(__app.goal)'))
    pg.keyboard.press(' '); pg.wait_for_timeout(9000); pg.screenshot(path=out + '/p2.png'); print('play', st())
    pg.keyboard.press(' ')
    with pg.expect_download(timeout=30000) as d: pg.click('[data-pop=popMore]'); pg.wait_for_timeout(300); pg.click('#bSTL')
    d.value.save_as(out + '/m.stl'); import os, struct; f = open(out + '/m.stl', 'rb'); f.seek(80); n = struct.unpack('<I', f.read(4))[0]; print('stl tris', n, 'size ok', os.path.getsize(out + '/m.stl') == 84 + 50 * n)
    with pg.expect_download(timeout=15000) as d: pg.keyboard.press('p')
    d.value.save_as(out + '/photo.png'); print('photo', os.path.getsize(out + '/photo.png'))
    pg.click('#works button:nth-child(4)'); pg.wait_for_timeout(1500); print('free', st()['prog'])
    print('errors', list(dict.fromkeys(log)), pg.evaluate('window.__gpuErrors')); b.close()
