"""Optional UI replay with local Chromium. No server required."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import sys

p=Path(sys.argv[1]).resolve()
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1260,'height':1050})
    errors=[]
    page.on("pageerror",lambda err:errors.append(str(err)))
    page.goto(p.as_uri())
    page.wait_for_selector('#neuron',timeout=6000)
    assert '4230749' in page.inner_text('#neuron')
    assert 'Total 470' in page.inner_text('#result')
    page.screenshot(path='../../../../atlas-preview.png')
    page.click('#zero')
    assert 'Total 0 ' in page.inner_text('#result')
    page.fill('input[aria-label="Value of 29"]','3')
    assert 'Total 6 ' in page.inner_text('#result')
    page.click('#one')
    for name,id_,total in [('fly','4651929',144),('worm','VA10',10),('gap','VA10',2),('all','4230749',None)]:
        page.select_option('#map',name)
        page.fill('#search',id_)
        page.press('#search','Enter')
        assert id_ in page.inner_text('#neuron')
        for mode in ['selected','neutral','mixed']:
            page.select_option('#mode',mode)
            if total: assert ('Total '+str(total)+' ') in page.inner_text('#result')
            print(name,id_,mode,page.inner_text('#result'))
    page.select_option('#map','fly')
    page.select_option('#filter','MBON')
    assert 'of 48' in page.inner_text('#page')
    page.set_viewport_size({'width':390,'height':850})
    page.screenshot(path='../../../../atlas-mobile.png')
    print('Mobile width',page.evaluate('document.documentElement.scrollWidth'))
    print('Page errors',errors)
    assert not errors
    browser.close()
