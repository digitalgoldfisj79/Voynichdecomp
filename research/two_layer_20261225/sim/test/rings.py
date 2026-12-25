import asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']); g=await (await b.new_context(viewport=dict(width=390,height=844),device_scale_factor=2)).new_page(); er=[]; g.on('pageerror',lambda e:er.append(str(e))); await g.goto('file:///home/claude/sim/Voynich_scribe_simulator.html'); await g.wait_for_timeout(900)
        for s in ('zodiac','astro','rosettes','text'):
            await g.click(f'#secs [data-k={s}]'); await g.wait_for_timeout(100); await g.click('#page'); await g.wait_for_function("document.querySelector('#say').textContent.includes('done')",timeout=90000); await g.wait_for_timeout(700); await g.locator('#folio').screenshot(path=f'/tmp/r_{s}.png'); print(s,await g.inner_text('#count'),'|',await g.inner_text('#gotn'),'|',(await g.inner_text('#tlead'))[:140])
        print(er); await b.close()
asyncio.run(main())
