import asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        for n,w,h,k in (('w',1180,860,'herbalB'),('m',720,900,'stars')):
            g=await (await b.new_context(viewport=dict(width=w,height=h))).new_page(); er=[]; g.on('pageerror',lambda e:er.append(str(e))); await g.goto('file:///home/claude/sim/Voynich_scribe_simulator.html'); await g.wait_for_timeout(800)
            if k!='herbalB': await g.click(f'#secs [data-k={k}]')
            await g.click('#page'); await g.wait_for_function("document.querySelector('#say').textContent.includes('done')",timeout=60000); await g.wait_for_timeout(2600)
            if n=='w': await g.click('#every summary'); await g.wait_for_timeout(200); print('rows',await g.locator('#thr tr').count()); await g.click('#every summary')
            await g.screenshot(path=f'/tmp/{n}.png',full_page=True); print(n,er,await g.evaluate('document.documentElement.scrollWidth-innerWidth'),(await g.inner_text('#tlead'))[:80])
        await b.close()
asyncio.run(main())
