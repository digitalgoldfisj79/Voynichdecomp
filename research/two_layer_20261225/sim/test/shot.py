import sys,asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox'])
        for n,w,h,d in (('phone',390,844,2),('wide',1180,860,1)):
            c=await b.new_context(viewport=dict(width=w,height=h),device_scale_factor=d); g=await c.new_page(); er=[]; g.on('pageerror',lambda e:er.append(str(e))); g.on('console',lambda m:er.append(m.text) if m.type=='error' else None)
            await g.goto('file:///home/claude/sim/Voynich_scribe_simulator.html'); await g.wait_for_timeout(2500); await g.screenshot(path=f'/tmp/{n}1.png'); await g.screenshot(path=f'/tmp/{n}_full.png',full_page=True)
            print(n,'errors',[e for e in er if 'fonts.g' not in e and 'ERR_' not in e],'sideways',await g.evaluate('document.documentElement.scrollWidth-innerWidth'),await g.inner_text('#ran'),'|',await g.inner_text('#gotn'))
        await b.close()
asyncio.run(main())
