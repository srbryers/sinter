#!/usr/bin/env node
/**
 * Formal + Runtime Verification Gate for `sinter.showerthoughts.dev` (`/` and `/demo/`)
 *
 * Verifies:
 * 1. Stack hygiene (no Tailwind, no Astro, no left-border accent bars, no main-thread WASM).
 * 2. Plain-English UI copy gate (zero leaked engineering jargon such as OffscreenWorker,
 *    WASM, WebAssembly, Spock, Lean 4, or formally verified in visible copy).
 * 3. Static first-paint HTML on `/` and `/demo/` (headline, install cmd, OG tags, Shower Thoughts link, llms.txt).
 * 4. Live Chromium + WebKit browser gates (1440x900 & 390x844, Light & Dark, zero overflow,
 *    zero console/page errors, zero main-thread longtask > 50ms, wheel passthrough, reduced-motion pause,
 *    real Rust compaction + ToolCallGuard verdicts on `/demo/`, disclosure `inert`).
 * 5. Live runtime `spock trace` (`verify_trace`) replay of `canvas_lifecycle_and_scroll.spock`,
 *    `pipeline_mode.spock` (on `/`), and `worker_rpc_queue.spock` (on `/demo/`).
 * 6. `--canfail` mode proves the gates and `spock trace` actually reject injected violations.
 */

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync } from 'node:fs';
import http from 'node:http';
import { dirname, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, webkit } from 'playwright';

const SITE_DIR = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const DIST_DIR = join(SITE_DIR, 'dist');
const CANFAIL = process.argv.includes('--canfail');
const SCREENSHOT_DIR = process.env.SINTER_SHOT_DIR || '';

const BANNED_UI_JARGON = [
  'offscreenworker',
  'offscreencanvas',
  'live worker render',
  'rust/wasm',
  'webassembly',
  'formally verified',
  'spock trace',
  'lean 4',
];

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wasm': 'application/wasm',
  '.svg': 'image/svg+xml',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.mp4': 'video/mp4',
  '.txt': 'text/plain; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

function assert(cond, msg) {
  if (!cond) throw new Error(`GATE FAILED: ${msg}`);
}

function walk(dir, out = []) {
  for (const name of readdirSync(dir)) {
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      if (name === 'node_modules' || name === 'dist' || name === 'wasm-pkg' || name === '.lake') continue;
      walk(full, out);
    } else {
      out.push(full);
    }
  }
  return out;
}

function assertNoBannedJargon(visibleText, label) {
  const lower = visibleText.toLowerCase();
  for (const phrase of BANNED_UI_JARGON) {
    assert(!lower.includes(phrase), `Banned engineering jargon "${phrase}" leaked onto ${label}`);
  }
}

function runStaticHygieneChecks() {
  const pkg = JSON.parse(readFileSync(join(SITE_DIR, 'package.json'), 'utf8'));
  const allDeps = { ...(pkg.dependencies || {}), ...(pkg.devDependencies || {}) };
  for (const banned of ['tailwindcss', '@tailwindcss/vite', 'astro', '@astrojs/tailwind', 'react', 'react-dom']) {
    assert(!(banned in allDeps), `Banned dependency detected in package.json: ${banned}`);
  }

  const srcFiles = walk(join(SITE_DIR, 'src'));
  for (const f of srcFiles) {
    const content = readFileSync(f, 'utf8');
    if (f.endsWith('.css')) {
      assert(!/border-left\s*:/i.test(content), `Left-bordered accent bar found in ${f}`);
    }
    if ((f.endsWith('.ts') || f.endsWith('.js')) && !f.includes(`${join('src', 'workers')}`)) {
      assert(!content.includes('wasm-pkg/sinter_wasm'), `Main-thread WASM import found outside workers in ${f}`);
    }
  }

  const homeHtml = readFileSync(join(DIST_DIR, 'index.html'), 'utf8');
  assert(homeHtml.includes('Run local models at cloud speed.'), 'Static HTML missing core hero headline');
  assert(homeHtml.includes('scripts/install.sh'), 'Static HTML missing install command');
  assert(homeHtml.includes('https://showerthoughts.dev'), 'Static HTML missing Shower Thoughts funnel link');
  assert(homeHtml.includes('og:title') && homeHtml.includes('og:image'), 'Static HTML missing OG metadata');
  assert(existsSync(join(DIST_DIR, 'demo', 'index.html')), 'Missing built /demo/index.html');
  assert(existsSync(join(DIST_DIR, 'llms.txt')), 'Missing dist/llms.txt');
  assert(existsSync(join(DIST_DIR, 'media', 'sinter-vs-mlx-qwen4.mp4')), 'Missing dist/media/sinter-vs-mlx-qwen4.mp4');
}

function startStaticServer() {
  return new Promise((resolveServer) => {
    const server = http.createServer((req, res) => {
      const reqPath = (req.url || '/').split('?')[0];
      let rel = reqPath.replace(/^\/+/, '');
      if (rel === '' || rel.endsWith('/')) rel = `${rel}index.html`;
      const full = join(DIST_DIR, rel);
      if (!existsSync(full) || statSync(full).isDirectory()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = extname(full);
      res.writeHead(200, {
        'Content-Type': MIME[ext] || 'application/octet-stream',
        'Cache-Control': 'no-cache',
      });
      res.end(readFileSync(full));
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolveServer({ server, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function verify_trace(specRel, model, events, expectFailure = false) {
  const jsonl = events.map((e) => JSON.stringify(e)).join('\n') + '\n';
  try {
    const out = execFileSync(
      'spock',
      ['trace', join(SITE_DIR, specRel), '-', '--model', model],
      { input: jsonl, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] },
    );
    if (expectFailure) {
      throw new Error(`Expected spock trace to FAIL on mutated trace for ${specRel}, but it passed:\n${out}`);
    }
    return out.trim();
  } catch (err) {
    if (expectFailure) {
      return `correctly rejected (${err.status})`;
    }
    throw new Error(
      `spock trace failed for ${specRel} (${model}):\n${err.stderr || err.stdout || err.message}\nTrace:\n${jsonl}`,
    );
  }
}

async function attachGuards(page) {
  const errors = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(`console.error: ${m.text()}`);
  });
  await page.addInitScript(() => {
    window.__longTasks = [];
    if (typeof PerformanceObserver === 'function') {
      try {
        const po = new PerformanceObserver((list) => {
          for (const entry of list.getEntries()) {
            window.__longTasks.push({ name: entry.name, duration: entry.duration });
          }
        });
        po.observe({ type: 'longtask', buffered: true });
      } catch {
        // WebKit does not support longtask observer
      }
    }
  });
  return errors;
}

async function runBrowserSuite(baseUrl) {
  let capturedWorkerTrace = [];
  let capturedCanvasTrace = [];
  let capturedPipelineModeTrace = [];
  let capturedHandoffTrace = [];
  const results = [];

  if (SCREENSHOT_DIR) mkdirSync(SCREENSHOT_DIR, { recursive: true });

  for (const [engineName, launcher] of [
    ['chromium', chromium],
    ['webkit', webkit],
  ]) {
    const browser = await launcher.launch();
    try {
      for (const vp of [
        { name: 'desktop', width: 1440, height: 900 },
        { name: 'mobile', width: 390, height: 844 },
      ]) {
        // 1. Check landing page (`/`)
        const homeCtx = await browser.newContext({
          viewport: { width: vp.width, height: vp.height },
          colorScheme: 'light',
        });
        const homePage = await homeCtx.newPage();
        const homeErrors = await attachGuards(homePage);
        await homePage.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });
        await homePage.waitForTimeout(300);

        const homeOverflow = await homePage.evaluate(() => ({
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
        }));
        assert(
          homeOverflow.scrollWidth <= homeOverflow.innerWidth + 1,
          `${engineName}/${vp.name} / overflow: ${homeOverflow.scrollWidth} > ${homeOverflow.innerWidth}`,
        );

        const homeText = await homePage.evaluate(() => document.body.innerText);
        assertNoBannedJargon(homeText, `${engineName}/${vp.name} /`);

        const brokenImgs = await homePage.evaluate(async () => {
          const imgs = Array.from(document.querySelectorAll('img'));
          await Promise.all(imgs.map((img) => img.decode().catch(() => {})));
          return imgs
            .filter((img) => !img.complete || img.naturalWidth === 0)
            .map((img) => img.getAttribute('src'));
        });
        assert(brokenImgs.length === 0, `${engineName}/${vp.name} broken images: ${JSON.stringify(brokenImgs)}`);

        if (engineName === 'chromium' && vp.name === 'desktop') {
          // Verify wheel over canvas scrolls cleanly & canvas pauses on offscreen / hidden / reduced motion
          await homePage.mouse.move(500, 520);
          await homePage.mouse.wheel(0, 420);
          await homePage.waitForTimeout(150);
          const scrollY = await homePage.evaluate(() => window.scrollY);
          assert(scrollY > 80, `Wheel over token race canvas did not scroll page (scrollY=${scrollY})`);

          await homePage.evaluate(() => {
            window.__sinterCanvasCtrl?.setViewportVisible(false);
            window.__sinterCanvasCtrl?.setViewportVisible(true);
            window.__sinterCanvasCtrl?.setTabVisible(false);
            window.__sinterCanvasCtrl?.setTabVisible(true);
            window.__sinterCanvasCtrl?.setReducedMotion(true);
          });
          const rafUnderReduced = await homePage.evaluate(
            () => window.__sinterCanvasCtrl?.getState().raf_running,
          );
          assert(rafUnderReduced === false, 'Canvas RAF must stop under reduced motion');

          await homePage.evaluate(() => {
            window.__sinterCanvasCtrl?.setReducedMotion(false);
          });

          // Exercise PipelineMode switches (metal4 -> cuda -> replay -> metal4) synced with benchmark ledger
          await homePage.click('button[data-bench-platform="cuda"]');
          const modeAfterCuda = await homePage.evaluate(() => window.__sinterCanvasCtrl?.getPipelineMode());
          assert(modeAfterCuda === 'cuda', `Expected cuda PipelineMode, got ${modeAfterCuda}`);
          await homePage.click('#replay-race-btn');
          await homePage.click('button[data-bench-platform="metal4"]');
          const modeAfterMetal = await homePage.evaluate(() => window.__sinterCanvasCtrl?.getPipelineMode());
          assert(modeAfterMetal === 'metal4', `Expected metal4 PipelineMode, got ${modeAfterMetal}`);

          capturedCanvasTrace = await homePage.evaluate(
            () => window.__sinterSpockTraces?.canvasLifecycle() ?? [],
          );
          capturedPipelineModeTrace = await homePage.evaluate(
            () => window.__sinterSpockTraces?.pipelineMode() ?? [],
          );
        }

        const homeLong = await homePage.evaluate(() => (window.__longTasks ?? []).filter((t) => t.duration > 50));
        assert(homeLong.length === 0, `${engineName}/${vp.name} / long tasks > 50ms: ${JSON.stringify(homeLong)}`);
        assert(homeErrors.length === 0, `${engineName}/${vp.name} / errors: ${homeErrors.join('; ')}`);

        if (SCREENSHOT_DIR && engineName === 'chromium') {
          await homePage.evaluate(() => window.scrollTo(0, 0));
          await homePage.waitForTimeout(120);
          await homePage.screenshot({
            path: join(SCREENSHOT_DIR, `home-${vp.name}-light.png`),
            fullPage: false,
          });
          if (vp.name === 'desktop') {
            await homePage.screenshot({
              path: join(SCREENSHOT_DIR, `home-desktop-full.png`),
              fullPage: true,
            });
          }
          if (vp.name === 'mobile') {
            await homePage.click('#theme-toggle');
            await homePage.waitForTimeout(180);
            await homePage.screenshot({
              path: join(SCREENSHOT_DIR, `home-${vp.name}-dark.png`),
              fullPage: false,
            });
            await homePage.click('#theme-toggle');
          }
        }
        await homeCtx.close();

        // 2. Check interactive playground (`/demo/`)
        const demoCtx = await browser.newContext({
          viewport: { width: vp.width, height: vp.height },
          colorScheme: 'light',
        });
        const demoPage = await demoCtx.newPage();
        const demoErrors = await attachGuards(demoPage);
        await demoPage.goto(`${baseUrl}/demo/`, { waitUntil: 'networkidle' });

        await demoPage.waitForFunction(
          () => document.getElementById('compute-time-label')?.textContent?.includes('ms'),
          null,
          { timeout: 10000 },
        );

        const demoOverflow = await demoPage.evaluate(() => ({
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
        }));
        assert(
          demoOverflow.scrollWidth <= demoOverflow.innerWidth + 1,
          `${engineName}/${vp.name} /demo/ overflow: ${demoOverflow.scrollWidth} > ${demoOverflow.innerWidth}`,
        );

        const demoText = await demoPage.evaluate(() => document.body.innerText);
        assertNoBannedJargon(demoText, `${engineName}/${vp.name} /demo/`);

        // Live Rust compaction & guard verdicts
        const initVerdict = await demoPage.getAttribute('#guard-verdict-box', 'data-verdict');
        assert(initVerdict === 'blocked', `${engineName}/${vp.name} expected blocked, got ${initVerdict}`);

        await demoPage.click('button[data-action-test="read-bin"]');
        await demoPage.waitForFunction(
          () => document.getElementById('guard-verdict-box')?.getAttribute('data-verdict') === 'allowed',
          null,
          { timeout: 8000 },
        );

        await demoPage.click('button[data-action-test="edit-migrations"]');
        await demoPage.waitForFunction(
          () => document.getElementById('guard-verdict-box')?.getAttribute('data-verdict') === 'blocked',
          null,
          { timeout: 8000 },
        );

        await demoPage.click('button[data-action-test="edit-bin"]');
        await demoPage.waitForFunction(
          () => document.getElementById('stream-output')?.textContent?.includes('halted before'),
          null,
          { timeout: 8000 },
        );

        // Disclosure inert check
        const collapsedInert = await demoPage.evaluate(() => {
          const p = document.getElementById('how-disclosure-panel');
          return Boolean(p?.hasAttribute('inert') && p?.getAttribute('aria-hidden') === 'true');
        });
        assert(collapsedInert, `${engineName}/${vp.name} collapsed disclosure must be inert`);
        await demoPage.click('#how-disclosure-btn');
        const openedOk = await demoPage.evaluate(() => {
          const p = document.getElementById('how-disclosure-panel');
          return Boolean(p && !p.hasAttribute('inert') && p.getAttribute('aria-hidden') === 'false');
        });
        assert(openedOk, `${engineName}/${vp.name} opened disclosure must clear inert`);
        await demoPage.click('#how-disclosure-btn');

        if (SCREENSHOT_DIR && engineName === 'chromium' && vp.name === 'desktop') {
          await demoPage.screenshot({
            path: join(SCREENSHOT_DIR, `demo-tab1-compaction.png`),
            fullPage: false,
          });
        }

        // Exercise Tab 2 (Speculative Decode) & Tab 3 (Single-GPU Handoff)
        await demoPage.click('button[data-lab-tab="speculate"]');
        await demoPage.waitForTimeout(850);
        await demoPage.click('#spec-step-btn');
        const specText = await demoPage.evaluate(() => document.body.innerText);
        assertNoBannedJargon(specText, `${engineName}/${vp.name} /demo/ tab2`);
        if (SCREENSHOT_DIR && engineName === 'chromium' && vp.name === 'desktop') {
          await demoPage.waitForTimeout(380);
          await demoPage.screenshot({
            path: join(SCREENSHOT_DIR, `demo-tab2-speculate.png`),
            fullPage: false,
          });
        }

        await demoPage.click('button[data-lab-tab="handoff"]');
        await demoPage.click('#handoff-image-btn');
        const coResMem = await demoPage.textContent('#mem-used-label');
        assert(coResMem === '32 / 64 GB', `${engineName}/${vp.name} expected co-resident 32 / 64 GB, got ${coResMem}`);
        await demoPage.click('#handoff-video-btn');
        const vidMem = await demoPage.textContent('#mem-used-label');
        assert(vidMem === '29 / 64 GB', `${engineName}/${vp.name} expected exclusive video 29 / 64 GB, got ${vidMem}`);
        await demoPage.click('button[data-host-tier="Host24"]');
        await demoPage.click('#handoff-chat-btn');
        await demoPage.click('#handoff-image-btn');
        const smallMem = await demoPage.textContent('#mem-used-label');
        assert(smallMem === '12 / 24 GB', `${engineName}/${vp.name} expected 24GB handoff 12 / 24 GB, got ${smallMem}`);
        await demoPage.click('button[data-host-tier="Host64"]');
        await demoPage.click('#handoff-chat-btn');
        const handoffText = await demoPage.evaluate(() => document.body.innerText);
        assertNoBannedJargon(handoffText, `${engineName}/${vp.name} /demo/ tab3`);

        if (SCREENSHOT_DIR && engineName === 'chromium' && vp.name === 'desktop') {
          await demoPage.waitForTimeout(450);
          await demoPage.screenshot({
            path: join(SCREENSHOT_DIR, `demo-tab3-handoff.png`),
            fullPage: false,
          });
        }

        if (SCREENSHOT_DIR && engineName === 'chromium' && vp.name === 'mobile') {
          await demoPage.click('button[data-lab-tab="compaction"]');
          await demoPage.waitForTimeout(380);
          await demoPage.screenshot({
            path: join(SCREENSHOT_DIR, `demo-${vp.name}-light.png`),
            fullPage: false,
          });
        }

        if (engineName === 'chromium' && vp.name === 'desktop') {
          await demoPage.waitForFunction(() => window.__sinterComputeClient?.isIdle() === true, null, {
            timeout: 8000,
          });
          capturedWorkerTrace = await demoPage.evaluate(
            () => window.__sinterSpockTraces?.workerRpc() ?? [],
          );
          capturedHandoffTrace = await demoPage.evaluate(
            () => window.__sinterSpockTraces?.gpuHandoff() ?? [],
          );
        }

        const demoLong = await demoPage.evaluate(() => (window.__longTasks ?? []).filter((t) => t.duration > 50));
        assert(demoLong.length === 0, `${engineName}/${vp.name} /demo/ long tasks > 50ms: ${JSON.stringify(demoLong)}`);
        assert(demoErrors.length === 0, `${engineName}/${vp.name} /demo/ errors: ${demoErrors.join('; ')}`);
        await demoCtx.close();

        results.push(`${engineName}/${vp.name}: ok (/ & /demo/, overflow=0, jargon=0, longTasks>50ms=0)`);
      }
    } finally {
      await browser.close();
    }
  }

  return { results, capturedWorkerTrace, capturedCanvasTrace, capturedPipelineModeTrace, capturedHandoffTrace };
}

async function main() {
  runStaticHygieneChecks();
  console.log('✓ static hygiene & first-paint HTML checks passed (/ and /demo/)');

  const { server, url } = await startStaticServer();
  try {
    const { results, capturedWorkerTrace, capturedCanvasTrace, capturedPipelineModeTrace, capturedHandoffTrace } =
      await runBrowserSuite(url);
    for (const r of results) console.log(`✓ ${r}`);

    assert(capturedWorkerTrace.length >= 4, `Worker trace too short: ${capturedWorkerTrace.length}`);
    assert(capturedCanvasTrace.length >= 5, `Canvas trace too short: ${capturedCanvasTrace.length}`);
    assert(
      capturedPipelineModeTrace.length >= 4,
      `PipelineMode trace too short: ${capturedPipelineModeTrace.length}`,
    );
    assert(capturedHandoffTrace.length >= 6, `Handoff trace too short: ${capturedHandoffTrace.length}`);

    const wTraceOut = verify_trace(
      'specs/worker_rpc_queue.spock',
      'trace_runtime',
      capturedWorkerTrace,
      false,
    );
    console.log(`✓ live spock trace (worker_rpc_queue, ${capturedWorkerTrace.length} events): ${wTraceOut.split('\n')[0]}`);

    const cTraceOut = verify_trace(
      'specs/canvas_lifecycle_and_scroll.spock',
      'safety',
      capturedCanvasTrace,
      false,
    );
    console.log(`✓ live spock trace (canvas_lifecycle_and_scroll, ${capturedCanvasTrace.length} events): ${cTraceOut.split('\n')[0]}`);

    const pTraceOut = verify_trace(
      'specs/pipeline_mode.spock',
      'trace_runtime',
      capturedPipelineModeTrace,
      false,
    );
    console.log(`✓ live spock trace (pipeline_mode, ${capturedPipelineModeTrace.length} events): ${pTraceOut.split('\n')[0]}`);

    const hTraceOut = verify_trace(
      'specs/gpu_handoff_lab.spock',
      'safety',
      capturedHandoffTrace,
      false,
    );
    console.log(`✓ live spock trace (gpu_handoff_lab, ${capturedHandoffTrace.length} events): ${hTraceOut.split('\n')[0]}`);

    if (CANFAIL) {
      let jargonRejected = false;
      try {
        assertNoBannedJargon('Powered by OffscreenWorker and Rust/WASM', 'canfail-test');
      } catch {
        jargonRejected = true;
      }
      assert(jargonRejected, 'Can-fail jargon gate did not reject banned phrasing');
      console.log('✓ canfail banned-jargon gate: correctly rejected');

      const badWorkerTrace = [
        capturedWorkerTrace[0],
        { action: 'submit', args: [], state: { latest_gen: 1, worker_busy: true, in_flight_gen: 1, queued_gen: 'None', applied_gen: 0, dropped_stale_count: 0 } },
        { action: 'submit', args: [], state: { latest_gen: 2, worker_busy: true, in_flight_gen: 1, queued_gen: { Some: 2 }, applied_gen: 0, dropped_stale_count: 0 } },
        { action: 'worker_complete', args: [], state: { latest_gen: 2, worker_busy: true, in_flight_gen: 2, queued_gen: 'None', applied_gen: 1, dropped_stale_count: 0 } },
      ];
      const wFail = verify_trace('specs/worker_rpc_queue.spock', 'trace_runtime', badWorkerTrace, true);
      console.log(`✓ canfail worker trace mutation: ${wFail}`);

      const badCanvasTrace = [
        capturedCanvasTrace[0],
        { action: 'set_reduced_motion', args: [true], state: { reduced_motion: true, raf_running: true } },
      ];
      const cFail = verify_trace('specs/canvas_lifecycle_and_scroll.spock', 'safety', badCanvasTrace, true);
      console.log(`✓ canfail canvas trace mutation: ${cFail}`);

      const badPipelineTrace = [
        capturedPipelineModeTrace[0],
        {
          action: 'switch_pipeline_mode',
          args: ['Cuda'],
          state: { ledger_mode: 'Cuda', worker_mode: 'Metal4', accent_palette: 'Terracotta', switch_epoch: 1 },
        },
      ];
      const pFail = verify_trace('specs/pipeline_mode.spock', 'trace_runtime', badPipelineTrace, true);
      console.log(`✓ canfail pipeline_mode trace mutation: ${pFail}`);

      const badHandoffTrace = [
        capturedHandoffTrace[0],
        {
          action: 'run_video',
          args: [],
          state: { host: 'Host64', chat_loaded: true, image_loaded: false, video_loaded: true },
        },
      ];
      const hFail = verify_trace('specs/gpu_handoff_lab.spock', 'safety', badHandoffTrace, true);
      console.log(`✓ canfail gpu_handoff_lab trace mutation: ${hFail}`);
    }
  } finally {
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
