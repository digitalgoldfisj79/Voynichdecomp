import asyncio
from playwright.async_api import async_playwright
P='file:///home/claude/sim/build13/Voynich_scribe_simulator.html'
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']); c=await b.new_context(viewport=dict(width=390,height=844),device_scale_factor=2,reduced_motion='reduce'); g=await c.new_page(); er=[]; g.on('pageerror',lambda e:er.append(str(e)))
        await g.goto(P); await g.wait_for_timeout(1500)
        print(await g.evaluate("[...document.querySelectorAll('button,input,textarea,select')].filter(e=>e.offsetParent).map(e=>(e.id||'')+':'+(e.type||'')+':'+(e.textContent||'').trim().slice(0,30)).join(' | ')"))
        await g.screenshot(path='/tmp/o1.png'); await g.get_by_text('Use my German').first.click(); await g.wait_for_timeout(200); await g.get_by_role('button',name='Write this').click(); await g.wait_for_timeout(300); await g.click('#page')
        for _ in range(100):
            await g.wait_for_timeout(100)
            if await g.locator('#throw').is_disabled(): break
        print('own German:',await g.inner_text('#gotn')); await g.screenshot(path='/tmp/o2.png',full_page=True)
        # rules off, one book
        for k in await g.evaluate("[...document.querySelectorAll('[id^=x-]')].map(e=>e.id)"):
            await g.locator('#'+k).uncheck(force=True); await g.wait_for_timeout(1500); print(k,'off |',(await g.inner_text('#ran')),'|',(await g.inner_text('#rows')).replace('\n',' ')[:330]); await g.locator('#'+k).check(force=True); await g.wait_for_timeout(1200)
        print('errors',er); await b.close()
asyncio.run(main())
