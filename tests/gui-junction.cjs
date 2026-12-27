'use strict';
// Real parser, bundle, catalogue and separate-workspace readback. The GUI harness
// substitutes only check_import. Actual bounded SUMO verification belongs to QA.
const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const {readFile,writeFile} = require('node:fs/promises');
const {expect:baseExpect} = require('playwright/test');
const {startWorkbench,reviewButton,field,assertReflow} = require('./guiHarness.cjs');
const expect=baseExpect.configure({timeout:7500});
const limit={timeout:60000};
const examples=path.join(__dirname,'../examples/junctions');
const three=path.join(examples,'three.net.xml');
const fixed=path.join(examples,'three.rou.xml');
const four=path.join(examples,'skewed-four.net.xml');
const dialog=page=>page.locator('#junctionImport');
const control=(page,id)=>dialog(page).locator('#junction'+id);
const stage=(page,i)=>dialog(page).locator('[data-jm-stage="'+i+'"]');
const catalog=page=>page.locator('#junctionCatalog');
async function button(page,id){
  const el=control(page,id);
  await expect(el).toBeEnabled();
  await el.press('Enter');
}

async function start(t,options={}) {
  const h=await startWorkbench(t,{width:1440,height:1080,junction:true,...options});
  await h.page.goto(h.url+'#dashboard');
  await h.page.bringToFront();
  await h.page.locator('#importJunction').press('Enter');
  await expect(dialog(h.page)).toBeVisible();
  return h;
}

async function download(page,locator){
  const [file]=await Promise.all([page.waitForEvent('download'),locator.click()]);
  return JSON.parse(await readFile(await file.path(),'utf8'));
}

function portable(bundle){
  return {name:'junction.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(bundle))};
}

async function drop(page,files) {
  const contents=await Promise.all(files.map(async file=>({name:path.basename(file),text:await readFile(file,'utf8')})));
  await control(page,'Drop').evaluate((el,entries)=>{
    const dataTransfer=new DataTransfer();
    for(const {text,name} of entries)dataTransfer.items.add(new File([text],name,{type:'application/xml'}));
    el.dispatchEvent(new DragEvent('drop',{dataTransfer,bubbles:true,cancelable:true}));
  },contents);
}

async function verifyStage(page,index,expected){
  const selected=stage(page,index);
  await expect(selected).toHaveAttribute('aria-pressed','true');
  const map=dialog(page).locator('.jm-map');
  await expect(map.locator('svg').first()).toBeVisible();
  await expect(map.locator('[data-jm-stage][aria-pressed=true]')).toHaveCount(1);
  const actual=await map.locator('[data-jm-link][data-active=true]').evaluateAll(
    paths=>[...new Set(paths.map(p=>Number(p.dataset.jmLink)))].sort((a,b)=>a-b));
  assert.deepEqual(actual,expected);
}

// The ordinary Playwright viewport can return a flat background in native Edge
// zoom mode. Capture the foreground compositor surface and check decoded pixels.
async function capture(h,name,anchor,zoom) {
  const {page,context}=h;
  await page.bringToFront();
  if(anchor)await anchor.evaluate((el,zoom)=>el.scrollIntoView({block:zoom?'start':'center',behavior:'instant'}),!!zoom);
  await page.evaluate(async()=>{
    await document.fonts.ready;
    await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(()=>done())));
  });
  await assertReflow(page);
  if(await dialog(page).isVisible())
    assert(await dialog(page).evaluate(el=>el.scrollWidth<=el.clientWidth+1),'Wizard overflows');
  if(!process.env.JUNCTIONRL_SHOTS&&!zoom)return;
  const session=await context.newCDPSession(page);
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
    await writeFile(path.join(process.env.JUNCTIONRL_SHOTS,'junction-'+name+'.png'),Buffer.from(data,'base64'));
}

async function save(h,name,shot){
  const {page,junctionChecks}=h;
  if(name)await control(page,'Name').fill(name);
  await expect(control(page,'Save')).toBeDisabled();
  await control(page,'Confirm').press('Space');
  await expect(control(page,'Save')).toBeEnabled();
  assert.deepEqual(junctionChecks(),[]);
  await button(page,'Save');
  await expect(dialog(page)).toBeHidden();
  const exportAction=catalog(page).locator('[data-export-junction]');
  await expect(exportAction).toHaveCount(1);
  if(shot)await capture(h,shot,catalog(page));
  const bundle=await download(page,exportAction);
  assert.equal(bundle.format,'junctionrl.sumo-junction');
  assert.equal(bundle.version,1);
  assert.match(bundle.sha256,/^[0-9a-f]{64}$/);
  if(name)assert.equal(bundle.name,name);
  await expect(catalog(page)).toContainText(bundle.name);
  assert.deepEqual(junctionChecks(),[bundle.sha256]);
  return bundle;
}

async function study(h,bundle){
  const {page}=h;
  await catalog(page).locator('[data-use-junction]').click();
  await expect(page.locator('#studio')).toBeVisible();
  const generated=bundle.review.demand.mode==='generated';
  if(!generated)await expect(page.locator('#studio')).toContainText(/fixed schedule.*repeated traffic/i);
  await page.locator('[data-page="1"]').press('Enter');
  await expect(field(page,'environment.reward')).toBeVisible();
  await expect(page.locator('#networkCount')).toHaveText(/^[1-9][\d,]*$/);
  await page.locator('[data-page="2"]').press('Enter');
  if(generated)await expect(field(page,'seedPolicy.mode')).toHaveValue('automatic');
  await reviewButton(page).click();
  if(!generated)await expect(page.locator('#studio')).toContainText(/repeat/i);
  const definition=await download(page,page.locator('#exportDefinition'));
  const {environment}=definition.variants[0].config;
  assert.equal(environment.scenario,'imported');
  assert.equal(environment.demand,'imported');
  assert.deepEqual(environment.imported,bundle);
  assert.deepEqual(h.junctionChecks(),[bundle.sha256]);
  await h.assertNoExecution();
}

test('Junction journey: supplied routes, stage order and verified bundle in a clean catalogue',limit,async t=>{
  const original=await start(t);
  const {page}=original;
  await control(page,'Files').setInputFiles([three,fixed]);
  await button(page,'Review');
  await verifyStage(page,0,[0,1]);
  await expect(dialog(page).locator('[data-jm-stage]')).toHaveCount(3);
  await stage(page,0).press('ArrowRight');
  await expect(stage(page,1)).toBeFocused();
  await verifyStage(page,1,[2,3]);
  await expect(dialog(page).locator('.jm-current')).toContainText('ceramic-in');
  await capture(original,'review',dialog(page).locator('.jm-map'));
  const bundle=await save(original,'Three approaches · morning trips','saved');
  assert.equal(bundle.netXml,await readFile(three,'utf8'));
  assert.equal(bundle.routesXml,await readFile(fixed,'utf8'));
  assert.equal(bundle.review.demand.mode,'fixed');
  assert.deepEqual(bundle.review.stages.map(s=>s.phase),[0,3,6]);
  await study(original,bundle);

  const clean=await start(t);
  assert.notEqual(clean.url,original.url);
  const picker=control(clean.page,'Files');
  await picker.setInputFiles(portable({...bundle,name:'Changed after export'}));
  await button(clean.page,'Review');
  await expect(control(clean.page,'Error')).toBeVisible();
  assert.deepEqual(clean.junctionChecks(),[]);
  await button(clean.page,'Reset');
  await picker.setInputFiles(portable(bundle));
  await button(clean.page,'Review');
  await verifyStage(clean.page,0,[0,1]);
  assert.deepEqual(await save(clean),bundle);
  await study(clean,bundle);
});

test('Junction journey: drop a skewed network, change generated traffic and green timing',limit,async t=>{
  const h=await start(t);
  const {page}=h;
  await drop(page,[four]);
  await button(page,'Review');
  await verifyStage(page,0,[1,3]);
  await stage(page,0).press('End');
  await verifyStage(page,1,[0,2]);
  const volumes=control(page,'Demand').locator('input[data-volume]');
  await expect(volumes).toHaveCount(4);
  const rates=[180,240,300,360];
  for(const [i,n] of rates.entries())await volumes.nth(i).fill(String(n));
  const turn=control(page,'Demand').locator('input[data-turn]').first();
  await turn.fill('0.5');
  await button(page,'Review');
  const alert=control(page,'Error');
  await expect(alert).toContainText(/fractions.*1/i);
  await alert.getByRole('button').press('Enter');
  await expect(turn).toBeFocused();
  await expect(volumes.first()).toHaveValue(String(rates[0]));
  await turn.fill('1');
  await control(page,'Timing').locator('summary').press('Enter');
  await control(page,'FixedGreen').fill('18');
  await expect(control(page,'Confirm')).toBeDisabled();
  await button(page,'Review');
  await expect(control(page,'Confirm')).toBeEnabled();
  await page.setViewportSize({width:1440,height:1660});
  await capture(h,'generated',control(page,'Demand'));
  const bundle=await save(h,'Skewed crossing · generated demand');
  assert.equal(bundle.routesXml,null);
  assert.equal(bundle.netXml,await readFile(four,'utf8'));
  const {review}=bundle;
  assert.equal(review.demand.mode,'generated');
  assert.deepEqual(review.demand.approaches.map(a=>a.vehicles_per_hour),rates);
  assert.equal(review.fixed_green_s,18);
  assert.equal(review.timing.amber_s,3);
  assert.equal(review.timing.all_red_s,2);
  await study(h,bundle);
});

test('Junction journey: invalid traffic keeps the network for correction and blocks saving',limit,async t=>{
  const h=await start(t);
  const {page}=h;
  const routes=(await readFile(fixed,'utf8')).replace('ceramic-out','missing-exit');
  const files=control(page,'Files');
  await files.setInputFiles([three,fixed]);
  await files.setInputFiles({name:'invalid.rou.xml',mimeType:'application/xml',buffer:Buffer.from(routes)});
  await button(page,'Review');
  const alert=control(page,'Error');
  await expect(alert).toBeFocused();
  await expect(alert).toContainText(/route|edge|missing-exit/i);
  await capture(h,'error',alert);
  await files.setInputFiles(fixed);
  await button(page,'Review');
  await verifyStage(page,0,[0,1]);
  assert.deepEqual(h.junctionChecks(),[]);
  await h.assertNoExecution();
});

async function narrow(t,nativeZoom){
  const h=await start(t,{nativeZoom,width:320,height:850});
  const {page,context,url}=h;
  let zoom;
  if(nativeZoom){
    const before=await page.evaluate(()=>innerWidth);
    const worker=context.serviceWorkers().find(w=>w.url().startsWith('chrome-extension:'))||
      await context.waitForEvent('serviceworker',{timeout:5000});
    const id=await worker.evaluate(async origin=>{
      const tab=(await chrome.tabs.query({})).find(tab=>tab.url.startsWith(origin));
      await chrome.tabs.setZoom(tab.id,2);
      return tab.id;
    },url);
    await expect.poll(()=>page.evaluate(()=>innerWidth)).toBe(Math.ceil(before/2));
    zoom={worker,id,before};
  }
  await control(page,'Files').setInputFiles([three,fixed]);
  await button(page,'Review');
  await stage(page,0).press('End');
  await verifyStage(page,2,[4,5]);
  await expect(stage(page,2)).toBeFocused();
  await expect(stage(page,2)).toBeInViewport();
  assert.ok(await stage(page,2).evaluate(el=>el.matches(':focus-visible')&&getComputedStyle(el).outlineStyle!=='none'));
  await capture(h,nativeZoom?'zoom200':'mobile',stage(page,2),zoom);
  await page.keyboard.press('Escape');
  await expect(dialog(page)).toBeHidden();
  await expect(page.locator('#importJunction')).toBeFocused();
  assert.deepEqual(h.junctionChecks(),[]);
  await h.assertNoExecution();
}
test('Junction journey: stage keyboard navigation at 320 CSS pixels',limit,t=>narrow(t,false));
if(process.platform==='win32')
  test('Junction journey: stage keyboard navigation at native Edge 200%',limit,t=>narrow(t,true));
