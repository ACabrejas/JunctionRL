'use strict';
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const { mkdir, mkdtemp, readdir, rm, writeFile } = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { createInterface } = require('node:readline');
// Shared test infrastructure only. Keep the evidence suite independent of Playwright.
const installed = process.env.JUNCTIONRL_GUI_INSTALLED;
const fromSource = process.env.JUNCTIONRL_GUI_SOURCE === '1';
const source = path.resolve(__dirname, '../src');
if (installed) {
  assert.ok(path.isAbsolute(installed), 'JUNCTIONRL_GUI_INSTALLED must be an absolute site-packages or wheel target directory');
  assert.ok(!fromSource, 'Choose installed or checkout mode, not both');
  const fs = require('node:fs');
  const entries = fs.readdirSync(installed);
  assert.ok(entries.some(name => /^junctionrl-.*\.dist-info$/i.test(name)), 'Missing installed JunctionRL metadata');
  assert.ok(fs.existsSync(path.join(installed, 'junctionrl/gui/workbench.html')), 'Missing installed Workbench');
}
const gui = path.join(installed || source, 'junctionrl/gui');

function pythonEnv() {
  if (installed) return {...process.env, PYTHONPATH: installed, PYTHONNOUSERSITE: '1'};
  if (fromSource) return {...process.env, PYTHONPATH: source};
  return {...process.env};
}

// Verify the import path in the actual fixture process, before its first product import.
function fixtureScript(script) {
  if (!installed) return script;
  return String.raw`
import os
from pathlib import Path
from importlib.util import find_spec
expected = Path(os.environ["JUNCTIONRL_GUI_INSTALLED"]) / "junctionrl" / "__init__.py"
if not expected.samefile(find_spec("junctionrl").origin):
    raise RuntimeError("Fixture did not resolve the selected installed JunctionRL")
` + script;
}

// This fixture only substitutes the external SUMO process. Keep real parsing,
// hash checks, input validation, persistence and fresh-workspace reads.
const junctionCheck = String.raw`
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from junctionrl import import_sumo

def simulated_check(bundle):
    print("SIMULATED_CHECK " + bundle["sha256"], file=sys.stderr, flush=True)
    with TemporaryDirectory() as folder:
        routes = Path(folder) / "input.rou.xml"
        due = import_sumo.write_routes(routes, bundle, 42, 30)
        return dict(ok=True, seconds=30, vehicles=due, seed=42,
                    routes_sha256=sha256(routes.read_bytes()).hexdigest())

import_sumo.check_import = simulated_check
`;

const serverScript = String.raw`
import sys

from junctionrl import study_catalog
from junctionrl.gui import main, execution, runner
from junctionrl.experiments import local_storage

def forbid(*args, **kwargs):
    print("Forbidden execution in the GUI test", file=sys.stderr, flush=True)
    raise RuntimeError("Execution is disabled in this test")

def guard(event, args):
    if event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "socket.connect", "socket.getaddrinfo"}:
        forbid()

runner.submit = runner.cancel = runner.recover = forbid
sys.addaudithook(guard)

# Prepare real YAML and validate the definition without depending on the test
# machine's disk space or on installation of a simulator or learning stack.
find_spec = execution.find_spec
optional_training = {"gymnasium", "torch", "stable_baselines3", "libsumo", "traci"}
execution.find_spec = lambda name: object() if name in optional_training else find_spec(name)
installed = study_catalog._installed
catalog_packages = {"gymnasium", "numpy", "torch", "stable-baselines3", "libsumo", "traci"}
study_catalog._installed = lambda name: "test" if name in catalog_packages else installed(name)
study_catalog._binary = lambda name: name == "sumo"
local_storage.check_run_headroom = lambda *args, **kwargs: None
main(["--no-browser", "--workspace", sys.argv[1]])
`;

async function startWorkbench(t, {width = 1280, height = 900, deviceScaleFactor = 1, nativeZoom = false, junction = false} = {}) {
  const workspace = await mkdtemp(path.join(os.tmpdir(), 'junctionrl-journey-'));
  const env = pythonEnv();
  const { chromium } = require('playwright');
  const server = spawn(env.PYTHON || 'python', ['-B', '-c', fixtureScript((junction ? junctionCheck : '') + serverScript), workspace], {
    cwd: workspace, env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
  });
  const closed = once(server, 'close');
  closed.catch(() => {});
  const lines = createInterface({ input: server.stdout });
  let serverLog = '';
  let browser;
  server.stderr.on('data', data => { serverLog += data; });
  t.after(async () => {
    try {
      if (browser) await browser.close();
    } finally {
      lines.close();
      server.kill();
      try {
        await closed;
      } finally {
        await rm(workspace, { recursive: true, force: true });
      }
    }
    assert.doesNotMatch(serverLog, /Forbidden execution/);
  });
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), 10000);
  let url;
  try {
    [url] = await Promise.race([
      once(lines, 'line', { signal: timeout.signal }),
      closed.then(([code]) => { throw Error('Workbench exited (' + code + ').\n' + serverLog); }),
    ]);
  } finally {
    clearTimeout(timer);
  }
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
  const origin = new URL(url).origin;
  let context;
  const channel=process.platform==='win32'?'msedge':undefined;
  if(nativeZoom){
    const extension=path.join(workspace,'local-zoom');
    await mkdir(extension);
    await writeFile(path.join(extension,'manifest.json'),JSON.stringify({
      manifest_version:3,name:'Isolated zoom test',version:'1',permissions:['tabs'],
      background:{service_worker:'worker.js'},
    }));
    await writeFile(path.join(extension,'worker.js'),'chrome.runtime.onInstalled.addListener(()=>{});');
    context=browser=await chromium.launchPersistentContext(path.join(workspace,'browser'),{
      channel,headless:true,viewport:null,reducedMotion:'reduce',
      ignoreDefaultArgs:['--disable-extensions','--headless'],
      args:['--headless=new','--disable-background-networking','--disable-gpu','--disable-sync',
        '--window-size=1306,893','--force-device-scale-factor=1',
        '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
        '--disable-extensions-except='+extension,'--load-extension='+extension],
    });
  }else{
    browser = await chromium.launch({
      channel, args: ['--disable-background-networking'],
    });
    context = await browser.newContext({
      serviceWorkers: 'block', locale: 'en-US', viewport: { width, height }, deviceScaleFactor,
    });
  }
  const errors = [], unexpectedRequests = [], prepares = [], submissions = [];
  const attempts={drafts:0,prepare:0,submit:0};
  const version=context.browser().version(),started=new Date();
  context.on('request',request=>{
    if(request.method()!=='POST')return;
    const endpoint=new URL(request.url()).pathname.slice(1);
    if(Object.hasOwn(attempts,endpoint))attempts[endpoint]++;
  });
  t.after(()=>t.diagnostic(JSON.stringify({version,started,viewport:nativeZoom?'native':{width,height},attempts})));
  const safePosts = new Set(['/network-preview', '/validate', '/validation-page', '/study/preview', '/drafts', '/prepare']);
  if (junction) {
    safePosts.add('/junction/controls');
    safePosts.add('/junction/review');
    safePosts.add('/junction/save');
  }
  let simulateSubmitFailure = false;
  await context.route('**/*', route => {
    const request = route.request();
    const target = new URL(request.url());
    const method = request.method();
    if (target.origin === origin) {
      if (method === 'GET') return route.continue();
      if (method === 'POST' && safePosts.has(target.pathname)) {
        if (target.pathname === '/prepare') prepares.push(request.postDataJSON());
        return route.continue();
      }
      if (method === 'POST' && target.pathname === '/submit' && simulateSubmitFailure) {
        submissions.push(request.postDataJSON());
        return route.fulfill({ status: 409, json: { error: 'Confirmation expired. Review the study again.' } });
      }
    }
    unexpectedRequests.push(method + ' ' + target.href);
    return route.abort();
  });
  context.on('page', page => page.on('pageerror', error => errors.push(error.message)));
  const page = await context.newPage();
  page.setDefaultTimeout(6000);
  async function assertNoExecution() {
    assert.deepEqual(unexpectedRequests, []);
    assert.deepEqual(errors, []);
    const response = await context.request.get(origin + '/jobs');
    assert.equal(response.ok(), true);
    assert.deepEqual(await response.json(), []);
    assert.deepEqual(await readdir(path.join(workspace, 'jobs')).catch(error => {
      if (error.code === 'ENOENT') return [];
      throw error;
    }), []);
  }
  return { context, page, url, prepares, submissions, assertNoExecution,
    junctionChecks: () => [...serverLog.matchAll(/SIMULATED_CHECK ([a-f0-9]{64})/g)].map(m=>m[1]),
    allowSimulatedSubmitFailure: () => { simulateSubmitFailure = true; } };
}

const field = (page, key) => page.locator('[data-field="' + key + '"]');
const navigate = (page, name) => page.getByRole('navigation', { name: 'Workbench' })
  .getByRole('button', { name, exact: true });
const reviewButton = page => page.locator('#studio').getByRole('button', { name: /Review & jobs/ });

async function assertReflow(page) {
  const widths = await page.evaluate(() => ({ viewport: innerWidth, document: document.documentElement.scrollWidth }));
  assert.ok(widths.document <= widths.viewport + 1, JSON.stringify(widths));
}

async function zoomEdge(page) {
  const dimensions=()=>page.evaluate(()=>[innerWidth,innerHeight,devicePixelRatio,visualViewport.scale]);
  const before=await dimensions(), context=page.context();
  const worker=context.serviceWorkers().find(w=>w.url().startsWith('chrome-extension:'))||
    await context.waitForEvent('serviceworker',{timeout:5000});
  const [id,initial,zoom]=await worker.evaluate(async url=>{
    const tab=(await chrome.tabs.query({})).find(tab=>tab.url===url);
    const initial=await chrome.tabs.getZoom(tab.id);
    await chrome.tabs.setZoom(tab.id,2);
    return [tab.id,initial,await chrome.tabs.getZoom(tab.id)];
  },page.url());
  assert.deepEqual([initial,zoom],[1,2]);
  const expected=[Math.ceil(before[0]/2),Math.ceil(before[1]/2),2,1];
  await page.waitForFunction(([w,h])=>innerWidth===w&&innerHeight===h,expected,{timeout:7500});
  assert.deepEqual(await dimensions(),expected);
  console.log(JSON.stringify({before,initial,zoom}));
  return {worker,id,before:before[0]};
}

// The ordinary Playwright viewport can return a flat background in native Edge
// zoom mode. Capture the foreground compositor surface and check decoded pixels.
async function captureFrame(page,name,zoom,anchor,block='center') {
  await page.bringToFront();
  if(anchor)await anchor.evaluate((el,block)=>el.scrollIntoView({block,behavior:'instant'}),block);
  await page.evaluate(async()=>{
    await document.fonts.ready;
    await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())));
  });
  await assertReflow(page);
  if(!process.env.JUNCTIONRL_SHOTS&&!zoom)return;
  const session=await page.context().newCDPSession(page);
  const {data}=await session.send('Page.captureScreenshot',{format:'png',fromSurface:true,captureBeyondViewport:false});
  await session.detach();
  const stats=await page.evaluate(async base64=>{
    const bytes=Uint8Array.from(atob(base64),c=>c.charCodeAt(0));
    const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
    const {width,height}=image;
    const ctx=new OffscreenCanvas(width,height).getContext('2d');
    ctx.drawImage(image,0,0);
    image.close();
    const rgba=ctx.getImageData(0,0,width,height).data;
    let dark=0,light=0;
    for(let i=0;i<rgba.length;i+=16){
      if(rgba[i]<100&&rgba[i+1]<110&&rgba[i+2]<130)dark++;
      if(rgba[i]>230&&rgba[i+1]>230&&rgba[i+2]>230)light++;
    }
    return {width,height,dark,light,visibility:document.visibilityState,
      cssWidth:innerWidth,cssHeight:innerHeight,dpr:devicePixelRatio,focus:document.activeElement?.id};
  },data);
  assert.equal(stats.visibility,'visible');
  assert.ok(stats.dark>100&&stats.light>100,JSON.stringify(stats));
  assert.equal(stats.width,stats.cssWidth*stats.dpr);
  if(zoom){
    stats.zoom=await zoom.worker.evaluate(id=>chrome.tabs.getZoom(id),zoom.id);
    assert.equal(stats.zoom,2);
    assert.equal(stats.dpr,2);
    assert.equal(stats.cssWidth,Math.ceil(zoom.before/2));
  }
  console.log(JSON.stringify({frame:name,...stats}));
  if(process.env.JUNCTIONRL_SHOTS)
    await writeFile(path.join(process.env.JUNCTIONRL_SHOTS,name+'.png'),Buffer.from(data,'base64'));
}

// Intercepted suites can share the process. Each test still owns its cookies,
// storage, routes and pages. Never share the persistent native-zoom profile.
function mockContexts() {
  let browser;
  require('node:test').after(async () => (await browser)?.close());
  return async (t, viewport) => {
    browser ??= require('playwright').chromium.launch({
      channel: process.platform === 'win32' ? 'msedge' : undefined,
      args: ['--disable-gpu', '--disable-background-networking']
    });
    const context = await (await browser).newContext({serviceWorkers:'block', viewport});
    t.after(() => context.close());
    return context;
  };
}

module.exports = {mockContexts, zoomEdge, captureFrame, gui, pythonEnv, fixtureScript, startWorkbench, field, navigate, reviewButton, assertReflow};
