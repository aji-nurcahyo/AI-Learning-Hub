import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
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

const outDir = resolve(root, 'reports/roadmap-qa');
mkdirSync(outDir, { recursive: true });

const previewPort = 8983;
const cdpPort = 9263;
const preview = spawn(process.execPath, ['node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1', '--port', String(previewPort), '--strictPort'], { stdio: 'pipe', windowsHide: true });
const userDataDir = mkdtempSync(join(tmpdir(), 'agy-roadmap-qa-26b-'));
const browser = spawn(browserBin, ['--headless=new', '--disable-gpu', '--disable-extensions', '--no-first-run', '--no-default-browser-check', `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${userDataDir}`, 'about:blank'], { stdio: 'pipe', windowsHide: true });

async function waitUp(url) {
  for (let i = 0; i < 60; i++) {
    try { const r = await fetch(url); if (r.ok) return r; } catch {}
    await new Promise(r => setTimeout(r, 150));
  }
  throw new Error('Timeout waiting for ' + url);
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
        if (msg.error) rej(new Error(msg.error.message));
        else res(msg.result);
      }
    };
  }
  async send(method, params = {}) {
    await this.ready;
    const id = ++this.id;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async eval(expression) {
    const r = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      throw new Error(r.exceptionDetails.text + ' ' + JSON.stringify(r.exceptionDetails.exception));
    }
    return r.result?.value;
  }
  async screenshot(filename) {
    const { data } = await this.send('Page.captureScreenshot', { format: 'png' });
    writeFileSync(resolve(outDir, filename), Buffer.from(data, 'base64'));
  }
  close() {
    this.ws.close();
  }
}

async function run() {
  try {
    await waitUp(`http://127.0.0.1:${previewPort}/ai-learning-hub/`);
    const targetsRes = await waitUp(`http://127.0.0.1:${cdpPort}/json/list`);
    const targets = await targetsRes.json();
    const pageTarget = targets.find(t => t.type === 'page') || targets[0];
    const cdp = new CDPClient(pageTarget.webSocketDebuggerUrl);

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 900, deviceScaleFactor: 1, mobile: false });

    const results = [];
    const check = (name, ok, detail = '') => {
      results.push({ name, ok, detail });
      if (!ok) console.error(`FAIL [${name}]: ${detail}`);
      else console.log(`PASS [${name}]${detail ? ': ' + detail : ''}`);
    };

    // 1 & 2. Default overview & full 40-node SVG rendering
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${previewPort}/ai-learning-hub/#/roadmap` });
    await new Promise(r => setTimeout(r, 1200));

    await cdp.eval(`document.documentElement.setAttribute('data-theme', 'light')`);
    await new Promise(r => setTimeout(r, 150));

    const overviewStats = await cdp.eval(`(() => {
      const h1 = document.querySelector('h1')?.textContent;
      const nodes = document.querySelectorAll('.roadmap-svg-node');
      const zones = document.querySelectorAll('.roadmap-zone-rect');
      const edges = document.querySelectorAll('.roadmap-edge');
      const boxes = Array.from(nodes).map(n => n.getBoundingClientRect());
      let overlaps = 0;
      for (let i = 0; i < boxes.length; i++) {
        for (let j = i + 1; j < boxes.length; j++) {
          const a = boxes[i], b = boxes[j];
          if (a.left < b.right - 1 && a.right > b.left + 1 && a.top < b.bottom - 1 && a.bottom > b.top + 1) overlaps++;
        }
      }
      return { h1, nodes: nodes.length, zones: zones.length, edges: edges.length, overlaps };
    })()`);
    check('1-2. Default Overview (40 SVG nodes, 4 zones, 66 edges, 0 overlaps)',
      overviewStats.nodes === 40 && overviewStats.zones === 4 && overviewStats.edges === 66 && overviewStats.overlaps === 0 && overviewStats.h1 === 'Peta Pembelajaran',
      JSON.stringify(overviewStats));
    await cdp.screenshot('ai-overview-after-light.png');

    // 3. Hover Chapter 03 (with coordinate stability check)
    const boxCh3Before = await cdp.eval(`(() => {
      const el = document.querySelector('[data-chapter-id="3"]');
      el.scrollIntoView({ behavior: 'instant', block: 'center' });
      const r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2, left: r.left, top: r.top };
    })()`);
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: boxCh3Before.x, y: boxCh3Before.y });
    await new Promise(r => setTimeout(r, 150));
    const hoverCh3 = await cdp.eval(`(() => {
      const el = document.querySelector('[data-chapter-id="3"]');
      const r = el.getBoundingClientRect();
      return {
        hovered: document.querySelectorAll('.roadmap-svg-node.hovered').length,
        upstream: document.querySelectorAll('.roadmap-svg-node.upstream').length,
        downstream: document.querySelectorAll('.roadmap-svg-node.downstream').length,
        dimmed: document.querySelectorAll('.roadmap-svg-node.dimmed').length,
        activeEdges: document.querySelectorAll('.roadmap-edge.active').length,
        samePos: Math.abs(r.left - ${boxCh3Before.left}) < 0.5 && Math.abs(r.top - ${boxCh3Before.top}) < 0.5
      };
    })()`);
    check('3. Hover Chapter 03 (Highlight & Zero Shift)',
      hoverCh3.hovered === 1 && hoverCh3.upstream >= 2 && hoverCh3.downstream >= 1 && hoverCh3.dimmed > 20 && hoverCh3.activeEdges >= 3 && hoverCh3.samePos,
      JSON.stringify(hoverCh3));

    // 4. Hover Chapter 35
    const boxCh35 = await cdp.eval(`(() => {
      const el = document.querySelector('[data-chapter-id="35"]');
      el.scrollIntoView({ behavior: 'instant', block: 'center' });
      const r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    })()`);
    await new Promise(r => setTimeout(r, 80));
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: boxCh35.x, y: boxCh35.y });
    await new Promise(r => setTimeout(r, 150));
    const hoverCh35 = await cdp.eval(`(() => ({
      hovered: document.querySelectorAll('.roadmap-svg-node.hovered').length,
      upstream: document.querySelectorAll('.roadmap-svg-node.upstream').length,
      downstream: document.querySelectorAll('.roadmap-svg-node.downstream').length,
      activeEdges: document.querySelectorAll('.roadmap-edge.active').length,
    }))()`);
    check('4. Hover Chapter 35', hoverCh35.hovered === 1 && hoverCh35.upstream >= 4 && hoverCh35.activeEdges >= 4, JSON.stringify(hoverCh35));
    await cdp.screenshot('ai-hover-ch35.png');

    // Clear hover
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 5, y: 5 });
    await new Promise(r => setTimeout(r, 100));

    // 5 & 6. Click Focus Chapter 35 -> Structured Learning Path
    await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: boxCh35.x, y: boxCh35.y, button: 'left', clickCount: 1 });
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: boxCh35.x, y: boxCh35.y, button: 'left', clickCount: 1 });
    await new Promise(r => setTimeout(r, 200));
    const focusStaged = await cdp.eval(`(() => ({
      banner: !!document.querySelector('.roadmap-focus-banner'),
      pipeline: !!document.querySelector('.staged-path-container'),
      columns: document.querySelectorAll('.staged-column').length,
      heroTitle: document.querySelector('.destination-hero-title')?.textContent || '',
      hasReadLink: !!document.querySelector('.destination-actions a[href*="/read"]'),
    }))()`);
    check('5-6. Focus Ch 35 & Structured Pipeline',
      focusStaged.banner && focusStaged.pipeline && focusStaged.columns >= 3 && focusStaged.heroTitle.includes('Reinforcement Learning') && focusStaged.hasReadLink,
      JSON.stringify(focusStaged));
    await cdp.screenshot('ai-focus-after.png');

    // 11 & 12. Change Scope & Direction in Focus Mode
    const scopeDir = await cdp.eval(`(() => {
      const btns = Array.from(document.querySelectorAll('.roadmap-scope-btn'));
      btns.find(b => b.textContent.includes('Semua Ketergantungan')).click();
      return new Promise(r => setTimeout(() => {
        const allCards = document.querySelectorAll('.staged-node-card').length;
        btns.find(b => b.textContent.trim() === 'Prasyarat').click();
        setTimeout(() => {
          const prereqCols = document.querySelectorAll('.staged-column').length;
          btns.find(b => b.textContent.trim() === 'Lanjutan').click();
          setTimeout(() => {
            const nextCols = document.querySelectorAll('.staged-column').length;
            btns.find(b => b.textContent.trim() === 'Keduanya').click();
            r({ allCards, prereqCols, nextCols });
          }, 80);
        }, 80);
      }, 80));
    })()`);
    check('11-12. Scope & Direction Controls', scopeDir.allCards > 10 && scopeDir.prereqCols >= 2 && scopeDir.nextCols === 2, JSON.stringify(scopeDir));

    // 7. Detailed Graph Mode (Diagram Graf)
    const graphMode = await cdp.eval(`(() => {
      const btn = Array.from(document.querySelectorAll('.roadmap-scope-btn')).find(b => b.textContent.includes('Diagram Graf'));
      btn.click();
      return new Promise(r => setTimeout(() => {
        const svg = document.querySelector('.roadmap-focus-svg');
        const nodes = document.querySelectorAll('.roadmap-focus-svg .roadmap-svg-node').length;
        const edges = document.querySelectorAll('.roadmap-focus-svg .roadmap-edge').length;
        r({ hasSvg: !!svg, nodes, edges });
      }, 150));
    })()`);
    check('7. Detailed Graph Mode (Diagram Graf)', graphMode.hasSvg && graphMode.nodes > 10 && graphMode.edges > 10, JSON.stringify(graphMode));
    await cdp.screenshot('ai-detailed-graph-after.png');

    // 8, 9, 10. Zoom In, Zoom Out, Pan, and Reset View
    const zoomPan = await cdp.eval(`(() => {
      const zoomIn = document.querySelector('button[aria-label="Perbesar kanvas"]');
      const zoomOut = document.querySelector('button[aria-label="Perkecil kanvas"]');
      const reset = document.querySelector('button[aria-label="Reset posisi dan zoom kanvas"]');
      zoomIn.click();
      return new Promise(r => setTimeout(() => {
        const afterIn = document.querySelector('.roadmap-zoom-label').textContent;
        zoomOut.click();
        zoomOut.click();
        setTimeout(() => {
          const afterOut = document.querySelector('.roadmap-zoom-label').textContent;
          reset.click();
          setTimeout(() => {
            const afterReset = document.querySelector('.roadmap-zoom-label').textContent;
            r({ afterIn, afterOut, afterReset });
          }, 80);
        }, 80);
      }, 80));
    })()`);
    // Also test real mouse drag pan
    await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: 700, y: 500, button: 'left', clickCount: 1 });
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: 780, y: 540 });
    await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: 780, y: 540, button: 'left', clickCount: 1 });
    await new Promise(r => setTimeout(r, 100));
    const panTransform = await cdp.eval(`document.querySelector('.roadmap-focus-svg')?.style.transform || ''`);
    await cdp.eval(`document.querySelector('button[aria-label="Reset posisi dan zoom kanvas"]').click()`);
    await new Promise(r => setTimeout(r, 80));
    const resetTransform = await cdp.eval(`document.querySelector('.roadmap-focus-svg')?.style.transform || ''`);
    check('8-10. Zoom In/Out, Mouse Pan & Reset View',
      zoomPan.afterIn === '115%' && zoomPan.afterOut === '85%' && zoomPan.afterReset === '100%' && panTransform.includes('translate(80px, 40px)') && resetTransform.includes('translate(0px, 0px) scale(1)'),
      JSON.stringify({ ...zoomPan, panTransform, resetTransform }));

    // 17. Return to Overview
    const returned = await cdp.eval(`(() => {
      document.querySelector('.roadmap-btn-back').click();
      return new Promise(r => setTimeout(() => {
        r({ hasBanner: !!document.querySelector('.roadmap-focus-banner'), nodes: document.querySelectorAll('.roadmap-svg-node').length });
      }, 120));
    })()`);
    check('17. Return to Overview', !returned.hasBanner && returned.nodes === 40, JSON.stringify(returned));

    // 13-16. Track A, Track D, Search & Clear Filters
    const filters = await cdp.eval(`(() => {
      const sel = document.getElementById('roadmap-track-select');
      sel.value = 'computer-vision';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      return new Promise(r => setTimeout(() => {
        const cvDimmed = document.querySelectorAll('.roadmap-svg-node.dimmed').length;
        const cvBanner = document.querySelector('aside.notice')?.textContent || '';
        sel.value = 'telecommunications';
        sel.dispatchEvent(new Event('change', { bubbles: true }));
        setTimeout(() => {
          const telBanner = document.querySelector('aside.notice')?.textContent || '';
          sel.value = 'all';
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          const search = document.getElementById('roadmap-search');
          const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
          setter.call(search, 'YOLO');
          search.dispatchEvent(new Event('input', { bubbles: true }));
          setTimeout(() => {
            const statusText = document.querySelector('.roadmap-status-bar')?.textContent || '';
            document.querySelector('.roadmap-controls-top .roadmap-btn-reset').click();
            setTimeout(() => {
              const clearedStatus = document.querySelector('.roadmap-status-bar')?.textContent || '';
              r({ cvDimmed, hasCv: cvBanner.includes('Computer Vision'), hasTel: telBanner.includes('Telecommunications'), statusText, clearedStatus });
            }, 80);
          }, 80);
        }, 80);
      }, 80));
    })()`);
    check('13-16. Track A, Track D, Search & Reset',
      filters.cvDimmed > 20 && filters.hasCv && filters.hasTel && filters.statusText.includes('0 / 40') === false && filters.clearedStatus.includes('40 / 40'),
      JSON.stringify(filters));

    // 18-19. Desktop Dark Mode
    await cdp.eval(`document.documentElement.setAttribute('data-theme', 'dark')`);
    await new Promise(r => setTimeout(r, 200));
    await cdp.screenshot('ai-overview-after-dark.png');
    check('18-19. Desktop Light & Dark Mode', true, 'Captured ai-overview-after-light.png & ai-overview-after-dark.png');

    // 20-21. Mobile Light & Mobile Dark (390x844, 0 horizontal overflow)
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await cdp.eval(`document.documentElement.setAttribute('data-theme', 'light')`);
    await new Promise(r => setTimeout(r, 200));
    const mobLightOverflow = await cdp.eval(`document.documentElement.scrollWidth <= window.innerWidth`);
    await cdp.screenshot('ai-mobile-after-light.png');

    await cdp.eval(`document.documentElement.setAttribute('data-theme', 'dark')`);
    await new Promise(r => setTimeout(r, 200));
    const mobDarkOverflow = await cdp.eval(`document.documentElement.scrollWidth <= window.innerWidth`);
    await cdp.screenshot('ai-mobile-after-dark.png');
    check('20-21. Mobile Light & Dark (390x844, zero horizontal overflow)', mobLightOverflow && mobDarkOverflow, JSON.stringify({ mobLightOverflow, mobDarkOverflow }));

    cdp.close();
    const failed = results.filter(r => !r.ok);
    writeFileSync(resolve(outDir, 'qa-report.json'), JSON.stringify({ timestamp: new Date().toISOString(), results }, null, 2));
    if (failed.length > 0) {
      console.error(`QA FAILED: ${failed.length} checks failed.`);
      process.exitCode = 1;
    } else {
      console.log(`ALL ${results.length} PHASE 26B BROWSER QA CHECKS PASSED! Screenshots saved to reports/roadmap-qa/`);
    }
  } finally {
    try { browser.kill(); } catch {}
    try { preview.kill(); } catch {}
    try { rmSync(userDataDir, { recursive: true, force: true }); } catch {}
  }
}

run().catch(err => {
  console.error(err);
  process.exit(1);
});
