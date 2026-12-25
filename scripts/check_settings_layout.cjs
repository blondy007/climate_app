// Fixture: python scripts/browser_fixture.py test-results/settings.sqlite3
// PowerShell: $env:CLIMATE_FORECAST_DB=(Resolve-Path test-results/settings.sqlite3).Path
// $env:CLIMATE_OWNER_USERNAME='fixture-user'; $env:CLIMATE_OWNER_PASSWORD_HASH='fixture-unused'; $env:CLIMATE_HTTPS_VERIFIED='1'
// python -m streamlit run app.py --server.address 127.0.0.1
// Set PLAYWRIGHT_PATH and BROWSER_PATH if needed, then node scripts/check_settings_layout.cjs.
// Local fixture only; the fictional account is never submitted.
const assert = require('node:assert/strict');
const {
  chromium
} = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const url = process.env.CLIMATE_TEST_URL || 'http://127.0.0.1:8501';
if (!['127.0.0.1', 'localhost', '[::1]'].includes(new URL(url).hostname)) throw new Error('Solo loopback');
const widths = (process.env.CLIMATE_TEST_WIDTHS || '320,360,390,430,1366').split(',').map(Number);
const modes = process.env.CLIMATE_TEST_THEMES?.split(',');
const defaults = ['light', 'auto-dark', 'dark', 'auto-light', 'dark'];
(async () => {
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.BROWSER_PATH ? {
      executablePath: process.env.BROWSER_PATH
    } : {})
  });
  try {
    for (const [index, width] of widths.entries())
      for (const mode of modes ?? [defaults[index % defaults.length]]) {
        const scheme = mode.endsWith('dark') ? 'dark' : 'light',
          theme = mode.startsWith('auto') ? 'auto' : mode;
        const page = await browser.newPage({
          viewport: {
            width,
            height: 844
          },
          isMobile: width < 600,
          hasTouch: width < 600,
          colorScheme: scheme
        });
        await page.route('**/*', r => new URL(r.request().url()).origin === new URL(url).origin ? r
          .continue() : r.abort());
        await page.goto(`${url}/?theme=${theme}&scheme=${scheme}`);
        await page.locator('.weather-hero').waitFor({
          timeout: 60000
        });
        const nav = name => page.locator('label[data-baseweb="radio"]').filter({
          hasText: new RegExp(`^${name}$`)
        });
        const ready = () => page.locator('.stApp[data-test-script-state="notRunning"]').waitFor();
        await ready();
        // The first browser preference sync triggers a second Streamlit run.
        await page.waitForFunction(() => localStorage.getItem('climateapp.forecast.preferences.v1') !== null);
        await ready();
        await page.getByRole('button', {name:'Mis lugares', exact:true}).click();
        await page.getByText('A tu manera.', {
          exact: false
        }).first().waitFor({
          timeout: 60000
        });
        const checkOverflow = async phase => {
          let m = await page.evaluate(() => {
            let e = document.querySelector('[data-testid="stMain"]');
            e.scrollLeft = 10000;
            return {
              w: e.clientWidth,
              s: e.scrollWidth,
              x: e.scrollLeft,
              doc: document.documentElement.scrollWidth,
              v: innerWidth
            }
          });
          assert.ok(m.s <= m.w + 1 && m.x === 0 && m.doc <= m.v + 1,
            `${width} ${mode} ${phase}: ${JSON.stringify(m)}`)
        };
        // Contrast of the rendered foreground against the first opaque ancestor.
        const contrast = async (locator, kind = 'color') => locator.evaluate((e, kind) => {
          const parse = s => (s.match(/[\d.]+/g) || []).map(Number);
          const style = getComputedStyle(e, kind === 'icon' ? '::before' : null),
            fg = parse(kind === 'icon' ? style.backgroundColor : kind === 'stroke' ? style.stroke :
              style.color);
          let n = e,
            bg;
          while (n) {
            bg = parse(getComputedStyle(n).backgroundColor);
            if (bg.length >= 3 && (bg.length < 4 || bg[3] > 0.99)) break;
            n = n.parentElement;
          }
          const lum = c => {
            let a = c.slice(0, 3).map(v => {
              v /= 255;
              return v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4
            });
            return .2126 * a[0] + .7152 * a[1] + .0722 * a[2]
          };
          const x = lum(fg),
            y = lum(bg);
          return (Math.max(x, y) + .05) / (Math.min(x, y) + .05);
        }, kind);
        const box = async l => {
          let b = await l.boundingBox();
          assert.ok(b && b.width >= 24 && b.height >= 24);
          return b
        };
        const sameRow = async (a, b, label) => {
          await ready();
          // Measure both controls in the same frame while the app scrolls to the editor.
          const [x, y] = await a.or(b).evaluateAll(nodes => nodes.map(n => n.getBoundingClientRect().toJSON()));
          assert.ok(x && y && Math.min(x.width, x.height, y.width, y.height) >= 44, label);
          assert.ok(Math.abs((x.y + x.height / 2) - (y.y + y.height / 2)) < 4 && x.x + x.width <= y
            .x + 1 && x.x >= 0 && y.x + y.width <= width + 1,
            `${width} ${mode} ${label}: ${JSON.stringify({x,y})}`)
        };
        await ready();
        const expectedBackground = scheme === 'dark' ? 'rgb(16, 30, 39)' : 'rgb(243, 246, 247)';
        assert.equal(await page.locator('.stApp').evaluate(e => getComputedStyle(e).backgroundColor),
          expectedBackground, 'Tema incorrecto');
        await checkOverflow('cerrado');
        const edit = page.getByRole('button', {
          name: /^Cambiar alias de Los Narejos/
        }).filter({
          visible: true
        });
        const remove = page.getByRole('button', {
          name: /^Quitar Los Narejos/
        }).filter({
          visible: true
        });
        await edit.waitFor({
          timeout: 30000
        });
        await sameRow(edit, remove, 'lugares');
        await edit.click();
        const save = page.getByRole('button', {
            name: 'Guardar alias',
            exact: true
          }).filter({
            visible: true
          }),
          cancel = page.getByRole('button', {
            name: 'Cancelar alias',
            exact: true
          }).filter({
            visible: true
          });
        await save.waitFor();
        await sameRow(save, cancel, 'alias');
        await checkOverflow('alias');
        for (const [name, button] of [
            ['guardar', save],
            ['cancelar', cancel]
          ]) {
          const icon = await button.evaluate(e => {
            let s = getComputedStyle(e, '::before');
            return {
              mask: s.maskImage,
              width: parseFloat(s.width)
            }
          });
          assert.ok(icon.mask !== 'none' && icon.width >= 19, `${width} ${mode} ${name}: icono ausente`);
          let c = await contrast(button, 'icon');
          assert.ok(c >= 3, `${width} ${mode} ${name}: contraste ${c}`);
          await button.focus();
          await page.keyboard.press('Shift+Tab');
          await page.keyboard.press('Tab');
          let focus = await button.evaluate(e => {
            let s = getComputedStyle(e);
            return {
              outline: s.outlineStyle,
              width: parseFloat(s.outlineWidth),
              keyboard: e === document.activeElement && e.matches(':focus-visible')
            }
          });
          assert.ok(await contrast(button, 'icon') >= 3, name);
          assert.ok(focus.outline !== 'none' && focus.width >= 2 && focus.keyboard,
            `${width} ${mode} ${name}: foco ${JSON.stringify(focus)}`);
        }
        await cancel.click();
        await save.waitFor({state:'hidden'});
        await ready();
        await remove.click();
        const yes = page.getByRole('button', {
            name: 'Sí, quitar',
            exact: true
          }),
          no = page.getByRole('button', {
            name: 'Cancelar',
            exact: true
          });
        await yes.waitFor();
        await sameRow(yes, no, 'confirmación');
        await checkOverflow('confirmación');
        await no.click();
        await yes.waitFor({state:'hidden'});
        await ready();
        await page.getByText('Añadir lugar', {
          exact: true
        }).click();
        for (const name of ['Buscar ciudad o localidad', 'Nombre', 'Latitud', 'Longitud',
          'Zona horaria']) {
          let l = page.getByLabel(name, {
            exact: true
          });
          await l.waitFor();
          await box(l)
        }
        await checkOverflow('añadir');
        await page.getByText('Añadir lugar', {
          exact: true
        }).click();
        const account = page.locator('[data-testid="stExpander"]').filter({
            hasText: 'Acceso personal · WeatherNext'
          }),
          summary = account.locator('summary');
        await page.mouse.move(0, 0);
        assert.ok(await contrast(summary.locator('p')) >= 4.5,
        `${width} ${mode} cuenta cerrada ilegible`);
        await summary.click();
        await page.getByLabel('Usuario', {
          exact: true
        }).waitFor();
        await page.mouse.move(0, 0);
        assert.ok(await contrast(summary.locator('p')) >= 4.5,
        `${width} ${mode} cuenta abierta ilegible`);
        for (const name of ['Usuario', 'Contraseña']) {
          const input = page.getByLabel(name, {
            exact: true
          });
          await box(input);
          await input.focus();
          assert.ok(await contrast(input) >= 4.5, name);
        }
        const password = page.getByLabel('Contraseña', {
          exact: true
        });
        assert.equal(await password.getAttribute('type'), 'password');
        const show = account.locator('[data-testid="stTextInput"] button').last();
        if (await show.count()) {
          await show.click();
          assert.equal(await password.getAttribute('type'), 'text');
          await show.click();
          assert.equal(await password.getAttribute('type'), 'password')
        }
        const tooltip = account.locator('[data-testid="stTooltipIcon"] button').last();
        assert.ok(await tooltip.isVisible());
        assert.ok(await contrast(tooltip.locator('svg'), 'stroke') >= 3,
          `${width} ${mode} ayuda ilegible`);
        await checkOverflow('cuenta abierta');
        await summary.click();
        await nav('Tiempo').click();
        await page.locator('.weather-hero').waitFor({
          timeout: 60000
        });
        await checkOverflow('Tiempo');
        console.log(`${width} ${mode}: ajustes, cuenta y tiempo OK`);
        await page.close();
      }
  } finally {
    await browser.close()
  }
})().catch(e => {
  console.error(e);
  process.exitCode = 1
});
