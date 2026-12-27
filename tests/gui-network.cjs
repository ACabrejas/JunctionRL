'use strict';
// Uses the same isolated Workbench and package binding as the other Edge journeys.
const test = require('node:test');
const assert = require('node:assert/strict');
const { readFile } = require('node:fs/promises');
const { execFileSync } = require('node:child_process');
const { expect: baseExpect } = require('playwright/test');
const { zoomEdge, captureFrame, startWorkbench, field, reviewButton, assertReflow, fixtureScript, pythonEnv } = require('./guiHarness.cjs');
const expect = baseExpect.configure({timeout: 7000});
const limit = {timeout: 60000};
const section = (page,index) => page.locator('[data-page="'+index+'"]');
const stack = (page,key='shared') => page.locator('#networkEditor [data-stack="'+key+'"]');
const units = (page,index,key) => stack(page,key).locator('.net-row input[type=number]').nth(index);
const count = page => page.locator('#networkCount');
const preset = page => page.locator('#networkPreset');
const widths = (page,key) => stack(page,key).locator('.net-row input[type=number]').evaluateAll(rows=>rows.map(row=>row.valueAsNumber));

async function start(t,options={width:1366,height:1024}) {
  const fixture=await startWorkbench(t,options);
  await fixture.page.goto(fixture.url+'#designer/new-demo');
  await section(fixture.page,1).press('Enter');
  await expect(count(fixture.page)).toHaveText(/^[1-9][\d,]*$/);
  return fixture;
}

async function capture(page,name,selector,block='start',zoom) {
  await expect(page.locator('#d-aside')).not.toHaveAttribute('aria-busy','true');
  await assertReflow(page);
  if (!process.env.JUNCTIONRL_SHOTS&&!zoom) return;
  const anchor=page.locator(selector).first();
  await expect(anchor).toBeVisible();
  await captureFrame(page,'network-'+name,zoom,anchor,block);
}

async function download(page,selector) {
  const [file]=await Promise.all([page.waitForEvent('download'),page.locator(selector).click()]);
  return JSON.parse(await readFile(await file.path(),'utf8'));
}

async function draft(page) {
  await page.locator('.d-tools summary').press('Enter');
  return download(page,'#exportDraft');
}

async function importDraft(page,data) {
  await page.locator('.d-tools summary').press('Enter');
  const [chooser]=await Promise.all([page.waitForEvent('filechooser'),page.locator('#importDraft').click()]);
  await chooser.setFiles({name:'network.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify(data))});
}

function previews(variants) {
  // A second path to the same installed calculator avoids hard-coding junction dimensions.
  const script=fixtureScript('import json,sys\nfrom junctionrl.experiments.network_preview import network_preview\n'+
    'print(json.dumps([network_preview(c) for c in json.load(sys.stdin)]))');
  return JSON.parse(execFileSync(process.env.PYTHON||'python',['-B','-c',script],{
    input:JSON.stringify(variants.map(v=>v.config)),env:pythonEnv(),encoding:'utf8',windowsHide:true
  }));
}

test('Network journey: independent actor and value paths, relink decision, reset and persistence',limit,async t=>{
  const {page,assertNoExecution}=await start(t);
  await expect(preset(page)).toHaveValue('default');
  const original=await draft(page);
  assert.equal(original.config.algorithm.parameters.policy_kwargs?.net_arch,undefined);
  const before=await count(page).textContent();
  await expect(page.locator('#networkPreview')).not.toContainText(/8\s*8 actions/);
  await capture(page,'default','#networkEditor');
  await page.locator('#networkPreview summary').press('Enter');
  await expect(page.locator('#networkPreview details')).toContainText(/frozen target/i);
  await capture(page,'inline-help','#networkPreview');
  await page.locator('#networkPreview summary').press('Enter');
  await preset(page).selectOption('large');
  await expect(count(page)).not.toHaveText(before);
  const activation=page.locator('#networkActivation');
  const options=await activation.locator('option').evaluateAll(list=>list.map(o=>o.value));
  assert.deepEqual(options.sort(),['','elu','gelu','leaky_relu','relu','silu','tanh']);
  await activation.selectOption('tanh');
  const link=page.locator('#networkMatch');
  await link.press('Space');
  assert.deepEqual(await widths(page,'pi'),[128,128]);
  assert.deepEqual(await widths(page,'vf'),[128,128]);
  await units(page,1,'pi').fill('64');
  await units(page,0,'vf').fill('96');
  await expect(preset(page)).toHaveValue('custom');
  const split={pi:[128,64],vf:[96,128]};
  await expect(page.locator('#networkPreview')).toContainText('96');
  await capture(page,'split','#networkMatch','center');
  await link.press('Space');
  await expect(page.locator('#networkConfirm')).toBeDisabled();
  await page.locator('#networkRelink [value=pi]').check();
  await page.locator('#networkCancel').press('Enter');
  assert.deepEqual(await widths(page,'pi'),split.pi);
  assert.deepEqual(await widths(page,'vf'),split.vf);
  await page.locator('#saveDraft').click();
  await expect(page.locator('#d-saved')).toContainText('Saved locally');
  await reviewButton(page).press('Enter');
  const plan=await download(page,'#exportDefinition');
  const policy=plan.variants[0].config.algorithm.parameters.policy_kwargs;
  assert.deepEqual(policy.net_arch,split);
  assert.equal(policy.activation_fn,'tanh');
  const expected=previews(plan.variants)[0].total_trainable_parameters;
  await page.reload();
  await page.locator('[data-edit="algorithm.name"]').click();
  await expect(count(page)).toHaveText(expected.toLocaleString('en-US'));
  assert.deepEqual(await widths(page,'pi'),split.pi);
  assert.deepEqual(await widths(page,'vf'),split.vf);
  await link.press('Space');
  await page.locator('#networkRelink [value=vf]').check();
  await page.locator('#networkConfirm').press('Enter');
  assert.deepEqual(await widths(page),split.vf);
  await preset(page).selectOption('default');
  await expect(count(page)).toHaveText(before);
  await capture(page,'default-widths','#networkPreset','center');
  const reset=(await draft(page)).config.algorithm.parameters;
  assert.equal(reset.policy_kwargs.net_arch,undefined);
  assert.equal(reset.policy_kwargs.activation_fn,'tanh');
  assert.equal(reset.n_steps,original.config.algorithm.parameters.n_steps);
  await assertNoExecution();
});

async function keyboardLayout(t,nativeZoom) {
  const {page,assertNoExecution}=await start(t,{width:320,height:880,nativeZoom});
  const zoom=nativeZoom?await zoomEdge(page):null;
  const visibleFocus=async input=>{
    await expect(input).toBeFocused();
    await expect(input).toBeInViewport();
    assert.ok(await input.evaluate(el=>el.matches(':focus-visible')&&getComputedStyle(el).outlineStyle!=='none'));
    await assertReflow(page);
  };
  const row=i=>stack(page).locator('.net-row').nth(i);
  const move=(i,name)=>row(i).getByRole('button',{name});
  const first=units(page,0);
  await page.locator('#networkCustomize').press('Enter');
  await expect(first).toHaveAccessibleName(/units/i);
  await first.press('ControlOrMeta+A');
  await page.keyboard.press('Backspace');
  await expect(first).toHaveValue('');
  await expect(first).toHaveAttribute('aria-invalid','true');
  await expect(page.locator('#d-error-list button').first()).toBeVisible();
  await expect(page.locator('#runLocal')).toHaveCount(0);
  await page.locator('#d-error-list button').first().press('Enter');
  await visibleFocus(first);
  await capture(page,nativeZoom?'zoom-correction':'mobile-correction','#networkEditor .net-row input','center',zoom);
  await page.keyboard.type('128');
  await expect(page.locator('#d-error-list button')).toHaveCount(0);
  await expect(preset(page)).toHaveValue('custom');
  await move(0,/move down/i).press('Enter');
  await visibleFocus(units(page,1));
  assert.deepEqual(await widths(page),[64,128]);
  await move(1,/move up/i).press('Enter');
  assert.deepEqual(await widths(page),[128,64]);
  await stack(page).getByRole('button',{name:/add layer/i}).press('Enter');
  await expect(stack(page).locator('.net-row')).toHaveCount(3);
  await move(2,/remove/i).press('Enter');
  await visibleFocus(units(page,1));
  await capture(page,nativeZoom?'zoom-removed':'mobile-removed','#networkEditor input:focus','center',zoom);
  assert.deepEqual(await widths(page),[128,64]);
  if (!nativeZoom) await capture(page,'mobile','#networkPreview');
  await page.locator('#undoDraft').press('Enter');
  await expect(stack(page).locator('.net-row')).toHaveCount(3);
  await assertReflow(page);
  await assertNoExecution();
}

test('Network journey: keyboard-only layer edits and error recovery at 320 CSS pixels',limit,
  t=>keyboardLayout(t,false));
if(process.platform==='win32') test('Network journey: native Edge 200% keyboard corrections and undo',limit,
  t=>keyboardLayout(t,true));

test('Network journey: cancel controller replacement, value network and recurrent controls',limit,async t=>{
  const {page,assertNoExecution}=await start(t);
  const algo=field(page,'algorithm.name');
  const input=field(page,'algorithm.inputs');
  const before=await count(page).textContent();
  const encoding=await input.inputValue();
  await input.selectOption(encoding==='raw'?'traffic_v1':'raw');
  await expect.poll(async()=>/^[1-9][\d,]*$/.test(await count(page).textContent())&&
    await count(page).textContent()!==before).toBe(true);
  await input.selectOption(encoding);
  await expect(count(page)).toHaveText(before);
  await preset(page).selectOption('deep');
  page.once('dialog',dialog=>dialog.dismiss());
  await algo.selectOption('dqn');
  await expect(algo).toHaveValue('ppo');
  assert.deepEqual(await widths(page),[128,64,32]);
  page.on('dialog',dialog=>dialog.accept());
  await algo.selectOption('dqn');
  await expect(preset(page)).toHaveValue('default');
  await expect(page.locator('#networkMatch:enabled')).toHaveCount(0);
  await expect(page.locator('#networkOrtho:enabled')).toHaveCount(0);
  await expect(page.locator('#networkPreview')).toContainText(/Q[- (]|Qvalues/i);
  await preset(page).selectOption('small');
  const dqn=await draft(page);
  assert.deepEqual(dqn.config.algorithm.parameters.policy_kwargs.net_arch,[32,32]);
  await expect(count(page)).toHaveText(previews([dqn])[0].total_trainable_parameters.toLocaleString('en-US'));
  await algo.selectOption('recurrent_ppo');
  await expect(page.locator('#networkPreview')).toContainText(/LSTM/i);
  await preset(page).selectOption('medium');
  await page.locator('#networkActivation').selectOption('silu');
  await page.locator('#networkAdvanced summary').first().press('Enter');
  await page.locator('#networkOrtho').selectOption('false');
  await page.locator('#networkSize').fill('96');
  await page.locator('#networkLayers').fill('2');
  const recurrent=await draft(page);
  assert.deepEqual(recurrent.config.algorithm.parameters.policy_kwargs,
    {net_arch:[64,64],activation_fn:'silu',ortho_init:false,lstm_hidden_size:96,n_lstm_layers:2});
  await expect(count(page)).toHaveText(previews([recurrent])[0].total_trainable_parameters.toLocaleString('en-US'));
  await capture(page,'recurrent','#networkAdvanced','center');
  await page.locator('#networkReset').click();
  await expect(count(page)).toHaveText(/^[1-9][\d,]*$/);
  await capture(page,'all-defaults','#networkPreset','center');
  const cleared=await draft(page);
  assert.deepEqual(cleared.config.algorithm.parameters.policy_kwargs||{},{});
  await assertNoExecution();
});

test('Network journey: legacy branch import stays inspectable and exports without conversion',limit,async t=>{
  const {page,assertNoExecution}=await start(t);
  const imported=await draft(page);
  const original=page.url();
  imported.config.algorithm.parameters.policy_kwargs={net_arch:[32,false,1.5]};
  await importDraft(page,imported);
  const rejected=page.getByRole('dialog',{name:'Import stopped'});
  await expect(rejected.locator('pre')).toContainText('false');
  assert.deepEqual(await download(page,'.d-network-import a[download]'),imported);
  await rejected.getByRole('button',{name:'Close'}).press('Enter');
  await expect(page).toHaveURL(original);
  await expect(preset(page)).toHaveValue('default');
  const legacy={net_arch:[{pi:[64],vf:[32]}],activation_fn:'elu',normalize_images:false};
  imported.config.algorithm.parameters.policy_kwargs=legacy;
  await importDraft(page,imported);
  await expect(page).not.toHaveURL(original);
  await section(page,1).press('Enter');
  await page.locator('#networkEditor summary').filter({hasText:/original policy/i}).press('Enter');
  assert.deepEqual(JSON.parse(await page.locator('#networkOriginal').textContent()),legacy);
  assert.deepEqual(await download(page,'#networkExport'),legacy);
  await expect(page.locator('#networkPreset:enabled, #networkReset:enabled')).toHaveCount(0);
  await page.locator('#draftName').fill('Legacy actor and value');
  assert.deepEqual((await draft(page)).config.algorithm.parameters.policy_kwargs,legacy);
  await reviewButton(page).click();
  const definition=await download(page,'#exportDefinition');
  assert.deepEqual(definition.variants[0].config.algorithm.parameters.policy_kwargs,legacy);
  await assertNoExecution();
});

async function syntheticResults(page,url,variants,networks) {
  // Exercise Results using illustrative measurements. The QA sweep owns real training.
  const runs=variants.map(({config},index)=>{
    const seed=config.training.policy_seeds[0];
    const checkpoint='after-'+config.training.episodes;
    const measurements={scheduled:50,inserted:49,arrived:30+index,mean_queue_vehicles:4+index,
      vehicle_time_loss_s:110+index,routes_sha256:'a'.repeat(64)};
    const training=config.training.traffic_seeds.map((traffic_seed,i)=>({
      ...measurements,traffic_seed,episode:i+1,vehicle_time_loss_s:130+index-i
    }));
    const final=config.evaluation.traffic_seeds.map(traffic_seed=>({...measurements,checkpoint,traffic_seed,
      baselines:{fixed:{...measurements,vehicle_time_loss_s:121},queue:{...measurements,vehicle_time_loss_s:107}}
    }));
    return {index,name:'Synthetic shape '+(index+1),source:(index+1).toString().repeat(64),config,
      learner:{algorithm:config.algorithm.name,seed,checkpoint,episodes:training.length},
      learnerCount:1,report:true,training,final,validation:[],errors:[],network:networks[index],
      training_elapsed_s:12+index,resources:{training_elapsed_s:12+index}};
  });
  await page.route(url+'runs',route=>route.fulfill({json:runs.map(r=>r.name)}));
  for (const run of runs) {
    for (const path of ['catalog/','series/','data/'])
      await page.route(url+path+run.index,route=>route.fulfill({json:run}));
  }
  await page.goto(url+'?set='+runs.map(r=>r.source.slice(0,16)).join(',')+'#compare');
  const results=page.locator('#networkResults');
  await expect(results).toContainText('Matched architecture settings');
  for (const label of [/network architecture/i,/trainable parameters/i,/elapsed training/i,/time loss/i,/arrivals/i])
    await expect(results).toContainText(label);
  for (const preview of networks)
    await expect(results).toContainText(preview.total_trainable_parameters.toLocaleString('en-US'));
  await assertReflow(page);
  // Configuration settings must follow the first member of each arm, even with repeats.
  const labels=await page.evaluate(input=>{
    const repeated=input.slice(0,2).flatMap((run,index)=>[41,73].map(seed=>{
      const r=structuredClone(run);
      r.source=run.source+seed;
      r.config.training.policy_seeds=[41,73];
      r.learner.seed=seed;
      if(index===1)r.config.algorithm.parameters.policy_kwargs.activation_fn=r.network.activation_fn='elu';
      return r;
    }));
    const section=document.createElement('section');
    section.innerHTML=window.networkResults(repeated);
    return [...section.querySelectorAll('.network-grid > div')].map(card=>card.textContent);
  },runs);
  assert.equal(labels.length,2);
  assert.match(labels[0],/Tanh/);
  assert.match(labels[1],/ELU/);
  assert.doesNotMatch(labels[1],/Tanh/);
  const fixed=await page.evaluate(input=>{
    input.forEach(({config},i)=>config.environment.imported={sha256:String(i).repeat(64),
      netXml:'<net id="'+i+'"/>',routesXml:'<routes id="'+i+'"/>',review:{demand:{mode:'fixed'}}});
    const panel=document.createElement('section');
    window.renderComparison(panel,input);
    return {summary:window.networkResults(input),comparison:panel.textContent,
      changes:panel.querySelector('.cmp-config').textContent};
  },runs.slice(0,2));
  assert.match(fixed.summary,/Fixed schedule · repeated traffic/);
  assert.match(fixed.comparison,/Different junction bundles/);
  assert.doesNotMatch(fixed.comparison,/separate demand draws/);
  assert.match(fixed.changes,/Source XML 2/);
  assert.doesNotMatch(fixed.changes,/<net |<routes /);
}

test('Network journey: four matched shapes hold Tanh and all other settings fixed through Review and Results',limit,async t=>{
  const {page,url,prepares,submissions,assertNoExecution}=await start(t);
  await page.locator('#networkActivation').selectOption('elu');
  await section(page,2).press('Enter');
  await page.locator('#factor').selectOption('algorithm.parameters.policy_kwargs.net_arch');
  await page.locator('#compareShapes').press('Enter');
  await expect(page.locator('#confirmShapes')).toBeVisible();
  await page.locator('#confirmShapes').press('Enter');
  await expect(page.locator('#matrix tbody tr')).toHaveCount(4);
  await expect(page.locator('#matrix .network-plan').first()).toBeVisible();
  await capture(page,'study','#networkChoices','center');
  await page.locator('#saveDraft').click();
  await expect(page.locator('#d-saved')).toContainText('Saved locally');
  await reviewButton(page).press('Enter');
  const definition=await download(page,'#exportDefinition');
  const {variants}=definition;
  assert.equal(variants.length,4);
  const shapes=[[32,32],[64,64],[128,128],[128,64,32]];
  const networks=previews(variants);
  const common=structuredClone(variants[0].config);
  const review=page.locator('#d-panel');
  await expect(review.locator('.network-plan').first()).toBeVisible();
  await expect(review.locator('.network-plan').first()).toContainText('Tanh');
  for(const [i,{config}] of variants.entries()){
    const options=config.algorithm.parameters.policy_kwargs;
    assert.deepEqual(options.net_arch,shapes[i]);
    assert.equal(options.activation_fn,'tanh');
    // Compare the complete configs, including ordered training, validation and held-out seeds.
    common.algorithm.parameters.policy_kwargs.net_arch=shapes[i];
    assert.deepEqual(config,common);
    assert.ok(networks[i].exact);
    await expect(review).toContainText(networks[i].total_trainable_parameters.toLocaleString('en-US'));
  }
  await capture(page,'review','.network-plan','center');
  const dialog=page.getByRole('dialog',{name:'Run this study locally?'});
  await page.locator('#runLocal').click();
  await expect(dialog.getByRole('button',{name:'Confirm and run',exact:true})).toBeEnabled();
  assert.deepEqual(prepares[0].definition,definition);
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await page.locator('[data-edit="comparison.path"]').click();
  await page.locator('#networkChoices [data-widths]').first().fill('80, 48');
  await reviewButton(page).click();
  const changed=await download(page,'#exportDefinition');
  assert.notEqual(changed.definitionId,definition.definitionId);
  assert.deepEqual(changed.variants[1].config.algorithm.parameters.policy_kwargs.net_arch,[80,48]);
  assert.equal(prepares.length,1);
  assert.equal(submissions.length,0);
  await syntheticResults(page,url,variants,networks);
  await assertNoExecution();
});
