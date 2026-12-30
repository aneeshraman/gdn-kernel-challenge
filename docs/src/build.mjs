// Print the pages of this folder to ../<name>.pdf:  node docs/src/build.mjs [name...]
// It needs Brave, Chrome or Chromium, and fails if a page doesn't fit on one sheet of A4.
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const src = path.dirname(fileURLToPath(import.meta.url)), sleep = ms => new Promise(r => setTimeout(r, ms));
const names = process.argv.length > 2 ? process.argv.slice(2) : readdirSync(src).filter(f => f.endsWith('.html')).map(f => f.slice(0, -5));
const browser = ['/opt/brave.com/brave/brave', '/usr/bin/google-chrome', '/usr/bin/chromium'].find(existsSync);
const profile = mkdtempSync(path.join(os.tmpdir(), 'print-')), port = path.join(profile, 'DevToolsActivePort');
const app = spawn(browser, ['--headless=new', '--disable-gpu', '--no-first-run', '--disable-extensions', '--disable-sync', '--disable-component-update',
  '--disable-background-networking', '--password-store=basic', '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'], { stdio: 'ignore' });
try {
  for (let i = 0; i < 100 && !existsSync(port); ++i) await sleep(100);
  const base = `http://127.0.0.1:${readFileSync(port, 'utf8').split('\n')[0]}`;
  for (const name of names) {
    const tab = await (await fetch(`${base}/json/new?${pathToFileURL(path.join(src, name + '.html'))}`, { method: 'PUT' })).json();
    const ws = new WebSocket(tab.webSocketDebuggerUrl), waiting = {};
    await new Promise(r => ws.onopen = r);
    ws.onmessage = m => { const d = JSON.parse(m.data); waiting[d.id]?.(d.result); };
    let id = 0;
    const call = (method, params) => new Promise(r => { waiting[++id] = r; ws.send(JSON.stringify({ id, method, params })); });
    const js = expression => call('Runtime.evaluate', { expression, awaitPromise: true });
    while ((await js('document.readyState')).result.value !== 'complete') await sleep(50);
    await js('document.fonts.ready.then(() => 1)');
    const pdf = Buffer.from((await call('Page.printToPDF', { preferCSSPageSize: true, printBackground: true })).data, 'base64');
    const pages = pdf.toString('latin1').match(/\/Type\s*\/Page\b/g).length;
    writeFileSync(path.join(src, '..', name + '.pdf'), pdf);
    console.log(`${name}.pdf: ${pages} page${pages > 1 ? 's, but only 1 is allowed' : ''}`);
    if (pages > 1) process.exitCode = 1;
    ws.close();
  }
} finally {
  app.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
}
