import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { root } from './validate.mjs';

const edgeCandidates = [
  'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
];
const browserBin = edgeCandidates.find(p => existsSync(p));
if (!browserBin) {
  console.error('FAIL: Neither Edge nor Chrome found.');
  process.exit(1);
}

const exportDir = resolve(root, 'reports/roadmap-exports');
rmSync(exportDir, { recursive: true, force: true });
mkdirSync(exportDir, { recursive: true });

const previewPort = 8984;
const cdpPort = 9264;
const preview = spawn(
  process.execPath,
  ['node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1', '--port', String(previewPort), '--strictPort'],
  { stdio: 'pipe', windowsHide: true }
);
const userDataDir = mkdtempSync(join(tmpdir(), 'agy-roadmap-export-27-'));
const browser = spawn(
  browserBin,
  [
    '--headless=new',
    '--disable-gpu',
    '--disable-extensions',
    '--no-first-run',
    '--no-default-browser-check',
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${userDataDir}`,
    'about:blank',
  ],
  { stdio: 'pipe', windowsHide: true }
);

async function waitUp(url) {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(url);
      if (r.ok) return r;
    } catch {}
    await new Promise(r => setTimeout(r, 150));
  }
  throw new Error('Timeout waiting for ' + url);
}

async function waitForFile(filePath, timeoutMs = 8000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (existsSync(filePath)) {
      const buf = readFileSync(filePath);
      if (buf.length > 0) return buf;
    }
    await new Promise(r => setTimeout(r, 100));
  }
  throw new Error(`Timeout waiting for exported file: ${filePath}`);
}

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
    this.ready = new Promise((res, rej) => {
      this.ws.onopen = res;
      this.ws.onerror = rej;
    });
    this.ws.onmessage = ev => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(JSON.stringify(msg.error)));
        else res(msg.result);
      }
    };
  }
  async send(method, params = {}) {
    await this.ready;
    const id = ++this.id;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((res, rej) => this.pending.set(id, { res, rej }));
  }
  async eval(expression) {
    const res = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (res.exceptionDetails) {
      throw new Error(`Eval error: ${JSON.stringify(res.exceptionDetails)}`);
    }
    return res.result?.value;
  }
  close() {
    this.ws.close();
  }
}

function parsePngDimensions(buf) {
  const magic = buf.subarray(0, 8).toString('hex');
  if (magic !== '89504e470d0a1a0a') return null;
  const width = buf.readUInt32BE(16);
  const height = buf.readUInt32BE(20);
  return { width, height };
}

async function run() {
  const results = [];
  const check = (name, ok, detail) => {
    results.push({ name, ok, detail });
    console.log(`${ok ? 'PASS' : 'FAIL'} [${name}]: ${detail}`);
  };

  try {
    await waitUp(`http://127.0.0.1:${previewPort}/ai-learning-hub/`);
    await waitUp(`http://127.0.0.1:${cdpPort}/json`);
    const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
    const pageTarget = targets.find(t => t.type === 'page') || targets[0];
    const cdp = new CDPClient(pageTarget.webSocketDebuggerUrl);

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 960, deviceScaleFactor: 1, mobile: false });
    await cdp.send('Browser.setDownloadBehavior', {
      behavior: 'allow',
      downloadPath: exportDir,
      eventsEnabled: false,
    });

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${previewPort}/ai-learning-hub/#roadmap` });
    await new Promise(r => setTimeout(r, 1200));

    // Helper to trigger export and verify both SVG and PNG
    async function verifyExportPair(label, expectedBase, extraChecks) {
      await cdp.eval(`document.getElementById('roadmap-export-svg-btn').click()`);
      const svgPath = resolve(exportDir, `${expectedBase}.svg`);
      const svgBuf = await waitForFile(svgPath);
      const svgStr = svgBuf.toString('utf8');

      await cdp.eval(`document.getElementById('roadmap-export-png-btn').click()`);
      const pngPath = resolve(exportDir, `${expectedBase}.png`);
      const pngBuf = await waitForFile(pngPath);
      const dims = parsePngDimensions(pngBuf);

      const svgOk =
        svgStr.startsWith('<?xml') &&
        svgStr.includes('<svg xmlns="http://www.w3.org/2000/svg"') &&
        svgStr.includes('system-ui') &&
        extraChecks(svgStr);
      const pngOk = dims !== null && dims.width >= 1000 && dims.height >= 300 && pngBuf.length > 15000;

      check(
        label,
        svgOk && pngOk,
        JSON.stringify({
          svgBytes: svgBuf.length,
          pngBytes: pngBuf.length,
          pngDims: dims,
          fileBase: expectedBase,
        })
      );
    }

    // 1. Full 40-chapter export AFTER zooming in twice and panning (proves zero viewport clipping)
    await cdp.eval(`
      document.querySelector('button[aria-label="Perbesar kanvas"]').click();
      document.querySelector('button[aria-label="Perbesar kanvas"]').click();
    `);
    await new Promise(r => setTimeout(r, 200));
    await cdp.eval(`
      document.getElementById('roadmap-export-scope').value = 'full';
      document.getElementById('roadmap-export-scope').dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('roadmap-export-theme').value = 'light';
      document.getElementById('roadmap-export-theme').dispatchEvent(new Event('change', { bubbles: true }));
    `);
    await new Promise(r => setTimeout(r, 150));
    await verifyExportPair('1. Full 40-Chapter Export (Light, Zoomed Canvas)', 'ai-roadmap-full-40ch-light', s =>
      s.includes('CH 01') && s.includes('CH 20') && s.includes('CH 40') && s.includes('<marker id="exp-arrow-default"')
    );

    // 2. Per-Level Export (Level 2, Dark)
    await cdp.eval(`
      document.getElementById('roadmap-export-scope').value = 'level-2';
      document.getElementById('roadmap-export-scope').dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('roadmap-export-theme').value = 'dark';
      document.getElementById('roadmap-export-theme').dispatchEvent(new Event('change', { bubbles: true }));
    `);
    await new Promise(r => setTimeout(r, 150));
    await verifyExportPair('2. Per-Level Export (Level 2, Dark)', 'ai-roadmap-level-2-dark', s =>
      s.includes('LEVEL 2') && s.includes('CH 11') && s.includes('CH 20') && !s.includes('CH 01')
    );

    // 3. Per-Track Export (Track A Computer Vision, Light)
    await cdp.eval(`
      document.getElementById('roadmap-export-scope').value = 'track-computer-vision';
      document.getElementById('roadmap-export-scope').dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('roadmap-export-theme').value = 'light';
      document.getElementById('roadmap-export-theme').dispatchEvent(new Event('change', { bubbles: true }));
    `);
    await new Promise(r => setTimeout(r, 150));
    await verifyExportPair('3. Per-Track Export (Track A Computer Vision, Light)', 'ai-roadmap-track-a-computer-vision-light', s =>
      s.includes('Track A') && s.includes('CH 26') && s.includes('T:A')
    );

    // 4. Enter Focus Mode on Chapter 35 -> Structured Learning Path (Light)
    await cdp.eval(`
      document.querySelector('button[aria-label="Reset posisi dan zoom kanvas"]').click();
      document.querySelector('g[aria-label*="CH 35:"]').dispatchEvent(new MouseEvent('click', { bubbles: true }));
    `);
    await new Promise(r => setTimeout(r, 300));
    await cdp.eval(`
      document.getElementById('roadmap-export-scope').value = 'auto';
      document.getElementById('roadmap-export-scope').dispatchEvent(new Event('change', { bubbles: true }));
      document.getElementById('roadmap-export-theme').value = 'light';
      document.getElementById('roadmap-export-theme').dispatchEvent(new Event('change', { bubbles: true }));
    `);
    await new Promise(r => setTimeout(r, 150));
    await verifyExportPair('4. Selected Structured Learning Path (CH 35, Light)', 'ai-roadmap-ch35-learning-path-light', s =>
      s.includes('CHAPTER 35') && s.includes('Alur Pembelajaran Terpilih') && s.includes('CH 34')
    );

    // 5. Switch to Detailed Graph Mode -> Detailed Graph Export (CH 35, Dark)
    await cdp.eval(`
      Array.from(document.querySelectorAll('.roadmap-scope-btn')).find(b => b.textContent.includes('Diagram Graf')).click();
    `);
    await new Promise(r => setTimeout(r, 300));
    await cdp.eval(`
      document.getElementById('roadmap-export-theme').value = 'dark';
      document.getElementById('roadmap-export-theme').dispatchEvent(new Event('change', { bubbles: true }));
    `);
    await new Promise(r => setTimeout(r, 150));
    await verifyExportPair('5. Selected Detailed Graph Export (CH 35, Dark)', 'ai-roadmap-ch35-detailed-graph-dark', s =>
      s.includes('Graf Detail Ketergantungan') && s.includes('CH 35') && s.includes('Target Terpilih') && s.includes('exp-arrow-focus')
    );

    cdp.close();
    const failed = results.filter(r => !r.ok);
    writeFileSync(resolve(exportDir, 'export-qa-report.json'), JSON.stringify({ timestamp: new Date().toISOString(), results }, null, 2));
    if (failed.length > 0) {
      console.error(`EXPORT QA FAILED: ${failed.length} checks failed.`);
      process.exitCode = 1;
    } else {
      console.log(`ALL ${results.length} ROADMAP EXPORT QA CHECKS PASSED! Files saved to reports/roadmap-exports/`);
    }
  } finally {
    try {
      browser.kill();
    } catch {}
    try {
      preview.kill();
    } catch {}
    try {
      rmSync(userDataDir, { recursive: true, force: true });
    } catch {}
  }
}

run().catch(err => {
  console.error(err);
  process.exit(1);
});
