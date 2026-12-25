// Run against a local Streamlit instance backed by scripts/browser_fixture.py.
// PowerShell: .venv/Scripts/python.exe scripts/browser_fixture.py test-results/layout.sqlite3
// $env:CLIMATE_FORECAST_DB = (Resolve-Path test-results/layout.sqlite3).Path
// .venv/Scripts/python.exe -m streamlit run app.py --server.address 127.0.0.1
// In another shell, set PLAYWRIGHT_PATH to Playwright and BROWSER_PATH to Chromium/Edge,
// then run: node scripts/check_browser_layout.cjs. Use a fresh database each time.
const assert = require('node:assert/strict');
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const url = process.env.CLIMATE_TEST_URL || 'http://127.0.0.1:8501';
if (!['127.0.0.1', 'localhost', '[::1]'].includes(new URL(url).hostname)) throw new Error('Solo se admite loopback');
const widths = (process.env.CLIMATE_TEST_WIDTHS || '320,360,390,430,1366').split(',').map(Number);
(async () => {
  const browser = await chromium.launch({headless: true, ...(process.env.BROWSER_PATH ? {executablePath: process.env.BROWSER_PATH} : {})});
  try {
    for (const width of widths) {
      const page = await browser.newPage({viewport: {width, height: 844}, isMobile: width < 600, hasTouch: width < 600});
      await page.route('**/*', route => new URL(route.request().url()).origin === new URL(url).origin ? route.continue() : route.abort());
      await page.goto(url, {waitUntil: 'domcontentloaded'});
      await page.locator('.weather-hero').waitFor({timeout: 60000});
      const check = async view => {
        const d = await page.evaluate(() => {
          const main = document.querySelector('[data-testid="stMain"]');
          main.scrollLeft = 10000;
          return {client: main.clientWidth, scroll: main.scrollWidth, left: main.scrollLeft,
            document: document.documentElement.scrollWidth, viewport: innerWidth};
        });
        assert.ok(d.scroll <= d.client + 1 && d.left === 0 && d.document <= d.viewport + 1,
          `${width} ${view}: desbordamiento ${JSON.stringify(d)}`);
        console.log(`${width} ${view}: ${JSON.stringify(d)}`);
      };
      await check('Tiempo');
      for (const name of ['Mis lugares', 'Actualizar previsión']) {
        const button = page.getByRole('button', {name, exact: true}).filter({visible:true});
        const info = await button.evaluate(e => {
          const r=e.getBoundingClientRect(), before=getComputedStyle(e,'::before');
          return {left:r.left,right:r.right,width:r.width,icon:parseFloat(before.width),
            iconPosition:before.position, iconCenterX:parseFloat(before.left)+parseFloat(before.marginLeft)+parseFloat(before.width)/2, iconCenterY:parseFloat(before.top)+parseFloat(before.marginTop)+parseFloat(before.height)/2, innerWidth:e.clientWidth,innerHeight:e.clientHeight};
        });
        assert.ok(info.left >= 0 && info.right <= width && info.icon >= 19 && info.iconPosition === 'absolute' &&
          Math.abs(info.iconCenterX-info.innerWidth/2) < 1 && Math.abs(info.iconCenterY-info.innerHeight/2) < 1, `${width} ${name}: ${JSON.stringify(info)}`);
      }
      const scrolls = await page.evaluate(() => {
        const items = [document.querySelector('[data-testid="stHorizontalBlock"]:has(.location-toolbar-anchor) [role="radiogroup"]'),document.querySelector('.hourly-scroll')];
        return items.map(e=>{ const available=e.scrollWidth-e.clientWidth; e.scrollLeft=100; return {available,left:e.scrollLeft}; });
      });
      for (const s of scrolls) if (s.available > 2) assert.ok(s.left > 0, `${width}: scroll interno bloqueado ${JSON.stringify(s)}`);
      for (const [view, marker] of [['Aciertos','Los aciertos se ganan con el tiempo'], ['Histórico','Tu clima, con memoria.'], ['Ajustes','A tu manera.'], ['Tiempo','.weather-hero']]) {
        await page.locator('label[data-baseweb="radio"]').filter({hasText: new RegExp(`^${view}$`)}).click();
        if (marker.startsWith('.')) await page.locator(marker).waitFor({timeout:60000});
        else await page.getByText(marker, {exact:false}).first().waitFor({timeout:60000});
        await check(view);
      }
      await page.close();
    }
  } finally { await browser.close(); }
})().catch(error => {console.error(error); process.exitCode = 1;});
