import asyncio,re
from playwright.async_api import async_playwright
U='file:///home/claude/sim/Voynich_scribe_simulator.html'
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path='/usr/bin/google-chrome',args=['--no-sandbox']); c=await b.new_context(viewport=dict(width=390,height=844),device_scale_factor=2,has_touch=True); g=await c.new_page(); er=[]; g.on('pageerror',lambda e:er.append(str(e)))
        T=lambda s:g.inner_text(s); cnt=lambda:T('#count')
        await g.goto(U); await g.wait_for_timeout(1500); print('start',await cnt())
        await g.click('#throw'); await g.wait_for_timeout(700); print('after throw 1:',await T('#say'),'|',(await T('#steps')).replace('\n',' ')[:120]); await g.click('#throw'); await g.wait_for_timeout(900); await g.screenshot(path='/tmp/a.png'); await g.wait_for_timeout(1500); print('after throw 2:',await cnt(),'|',(await T('#steps')).replace('\n',' ')[:260])
        x=await cnt(); await g.click('#undo'); await g.wait_for_timeout(200); print('undo',x,'->',await cnt()); await g.click('#throw'); await g.wait_for_timeout(700); await g.click('#undo'); await g.wait_for_timeout(200); print('undo half a vord ->',await cnt(),await T('#say'))
        await g.click('#line'); await g.wait_for_timeout(400); print('running, button says',await T('#throw')); await g.wait_for_function("document.querySelector('#throw').textContent!=='Pause'",timeout=60000); print('one line ->',await cnt())
        await g.click('#page'); await g.wait_for_function("document.querySelector('#say').textContent.includes('done')",timeout=60000); await g.wait_for_timeout(2700); print('page ->',await cnt(),'|',await T('#gotn')); await g.screenshot(path='/tmp/b.png',full_page=True)
        await g.locator('#folwrap').scroll_into_view_if_needed(); bx=await g.locator('#fol').bounding_box(); await g.mouse.click(bx['x']+90,bx['y']+70); await g.wait_for_timeout(200); print('picked:',await T('#eva'))
        await g.click('#every summary'); print('throws table rows',await g.locator('#thr tr').count())
        for s in ['herbalA','herbalB','astro','text','zodiac','baths','rosettes','pharma','stars']:
            await g.click(f'#secs [data-k={s}]'); r=[]
            for k in range(3):
                await g.wait_for_timeout(150); await g.click('#again') if k else None; await g.wait_for_timeout(150); await g.click('#page'); await g.wait_for_function("document.querySelector('#say').textContent.includes('done')",timeout=90000); m=re.match(r'(\d+) notes written, (\d+) read back, in order',await T('#gotn')); r.append(m and m[1]==m[2] and int(m[1]))
            print(s,'pages read back',r,await cnt(),'| sideways',await g.evaluate('document.documentElement.scrollWidth-innerWidth'))
        await g.click('#secs [data-k=herbalA]'); await g.click('#mine'); await g.fill('#mytext','Nimm Wasser und Wein, siede das Kraut und trinke es. Es ist gut für das Haupt und heiß.'); await g.click('#own button.go'); await g.wait_for_timeout(200); print('own German:',await T('#kept'),'|',await g.evaluate("[...document.querySelectorAll('#text b')].map(x=>x.textContent).join(' ')")); await g.click('#page'); await g.wait_for_function("document.querySelector('#say').textContent.includes('done')",timeout=60000); print('  back:',await T('#got'),'|',await T('#gotn'))
        await g.check('#mydice'); await g.click('#again'); await g.wait_for_timeout(900); print('own dice:',await T('#say')); n=0
        for k in range(120):
            if await g.locator('#closeq').is_visible(): await g.click('#cn' if k%2 else '#cy'); n+=1; await g.wait_for_timeout(1500); continue
            if await g.locator('#throw').is_disabled(): break
            for d,q in ((0,k%3),(1,(k*2+1)%4)):
                for _ in range(q): await g.locator('.die').nth(d).click(force=True)
            await g.click('#throw'); await g.wait_for_timeout(30 if k<7 else 1350)
            if k in (0,3,8): print('  ',k,await T('#say'))
            if k==9: await g.screenshot(path='/tmp/c.png')
            if k>44: break
        print('  own dice so far',await cnt(),'close questions',n,'|',await T('#gotn'))
        await g.reload(); await g.wait_for_timeout(1200); print('remembered:',await g.evaluate("document.querySelector('#secs [aria-pressed=true]').textContent+' / '+document.querySelector('#passage').selectedOptions[0].textContent"))
        for k in ('place','same'):
            await g.uncheck('#x-'+k); await g.wait_for_function("document.querySelector('#ran').textContent.includes('left out')",timeout=20000); await g.wait_for_timeout(300); print('without',k,'|',(await T('#rows')).replace('\n',' ')); await g.locator('#figs').screenshot(path=f'/tmp/f_{k}.png'); await g.check('#x-'+k); await g.wait_for_timeout(2500)
        await g.select_option('#which','stars'); await g.wait_for_timeout(300); print('stars only |',(await T('#rows')).replace('\n',' '))
        await g.set_viewport_size(dict(width=360,height=700)); await g.wait_for_timeout(400); print('360 wide, sideways',await g.evaluate('document.documentElement.scrollWidth-innerWidth')); print('errors',er); await b.close()
asyncio.run(main())
