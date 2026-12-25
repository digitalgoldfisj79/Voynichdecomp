import sys,asyncio
from playwright.async_api import async_playwright
P='file:///home/claude/sim/build13/Voynich_scribe_simulator.html'
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        for n,w,h,d in (('phone',390,844,2),('wide',1180,860,1)):
            c=await b.new_context(viewport=dict(width=w,height=h),device_scale_factor=d,reduced_motion='reduce'); g=await c.new_page(); er=[]; g.on('pageerror',lambda e:er.append(str(e))); g.on('console',lambda m:er.append(m.text) if m.type=='error' else None)
            await g.goto(P); await g.wait_for_timeout(2500); await g.screenshot(path=f'/tmp/{n}1.png')
            if n=='phone' and 'quick' not in sys.argv:
                says=set()
                for i in range(await g.locator('#secs button').count()):
                    await g.locator('#secs button').nth(i).click(); await g.wait_for_timeout(200)
                    for k in range(60):
                        if await g.locator('#throw').is_disabled(): break
                        await g.click('#throw'); await g.wait_for_timeout(12); t=await g.inner_text('#steps')
                        for key in ('gave a front that will not','card forbids','too close to the line','sign above decides','takes no front','becomes m','Seven, at the start'): 
                            if key in t: says.add(key)
                    await g.click('#page')
                    for _ in range(200):
                        await g.wait_for_timeout(100)
                        if await g.locator('#throw').is_disabled(): break
                    print(await g.locator('#secs button').nth(i).inner_text(),'|',await g.inner_text('#gotn'),'|',await g.inner_text('#count'))
                print('messages seen',says); await g.locator('#every summary').click(); await g.wait_for_timeout(100); print((await g.inner_text('#thr'))[:200].replace('\n',' / '))
            await g.click('#go1000'); 
            for _ in range(300):
                await g.wait_for_timeout(100)
                if 'written' in await g.inner_text('#lvs'): break
            print(n,(await g.inner_text('#lb')).replace('\n',' | ')); await g.locator('#fell').screenshot(path=f'/tmp/{n}_fell.png'); await g.locator('#figs').screenshot(path=f'/tmp/{n}_figs.png')
            print(n,'errors',[e for e in er if 'fonts.g' not in e and 'ERR_' not in e],'sideways',await g.evaluate('document.documentElement.scrollWidth-innerWidth'),await g.inner_text('#ran'))
        await b.close()
asyncio.run(main())
