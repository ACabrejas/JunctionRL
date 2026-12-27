'use strict';
// Exercise the actual Workbench shell. All cloud/account requests are intercepted.
// The local fixture forbids training, child processes and outbound connections.
const test = require('node:test');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const path = require('node:path');
const {expect: baseExpect} = require('playwright/test');
const {execFileSync} = require('node:child_process');
const {startWorkbench, field, assertReflow, fixtureScript, pythonEnv} = require('./guiHarness.cjs');
const expect = baseExpect.configure({timeout:6000});
const settingsSession = 's'.repeat(43);
const account = 'researcher@example.invalid';
const target = {
  project:'junction-lab-demo', region:'us-central1', bucket:'junction-lab-demo-output',
  service_account:'worker@junction-lab-demo.iam.gserviceaccount.com',
  image:'us-central1-docker.pkg.dev/junction-lab-demo/workers/traffic@sha256:' + '8b4e'.repeat(16)
};
const digest = value => createHash('sha256').update(value).digest('hex');
const jobId = 'bbc9'.repeat(8);
const attemptId = 'jr-' + '36ae'.repeat(8);
const successor = 'jr-' + '0ab7'.repeat(8);
const archive = 'artifacts-' + '1ea5'.repeat(8) + '.tar.gz';
const generation = '9007199254740993';
const ids = {jobId, attemptId};
// The cancellation and retry illustrations are an independent run.
const cancelled = {jobId:'ab82'.repeat(8), attemptId:'jr-'+'474b'.repeat(8)};
const amount = '1.25';
const assumptions = 'One CPU worker for up to 3 hours, storage, logging and transfer before credits.';
const batch = (page, id) => page.locator('#batch'+id);
const click = (page, id) => batch(page,id).click();
const input = (page, name) => page.locator('#batchForm [name="'+name+'"]');
const time = '2026-12-01T10:10:00Z';

async function frame(page, name, anchor) {
  await page.evaluate(() => document.fonts.ready);
  if (anchor) await anchor.evaluate((el,block) => el.scrollIntoView({block}), ['permission','readiness'].includes(name)?'start':'center');
  await assertReflow(page);
  const body = page.locator('#batchDialog .job-body');
  if (await body.isVisible()){
    assert.ok(await body.evaluate(el => el.scrollWidth <= el.clientWidth+1), name+' overflowed');
    if (['running','reconnect','retry'].includes(name)) await body.evaluate(el=>el.scrollTop=0);
    if (['confirm','cancel'].includes(name)) await body.evaluate(el=>el.scrollTop=el.scrollHeight);
  }
  if (process.env.JUNCTIONRL_SHOTS)
    await page.screenshot({path:path.join(process.env.JUNCTIONRL_SHOTS,'cloud-'+name+'.png')});
}

function checks(destination, ready) {
  // Render the package's own decision and remedies against a fictional SDK.
  const script=fixtureScript(`
import json, os, sys
from types import SimpleNamespace
from junctionrl.deployment import readiness
for k in readiness._OVERRIDES:
    os.environ.pop("CLOUDSDK_AUTH_"+k.upper(), None)
user, target, visible = json.load(sys.stdin)
def sdk(argv, **kwargs):
    if argv[1:4] == ["config","get","auth/credential_file_override"]:
        return SimpleNamespace(stdout="")
    key = argv[2] if argv[1] == "compute" else argv[1]
    response = {
        "auth":[dict(account=user, status="ACTIVE")], "config":{},
        "billing":dict(projectId=target["project"],billingEnabled=True),
        "services":[dict(config=dict(name=n)) for n in readiness._SERVICES],
        "iam":dict(email=target["service_account"]), "storage":dict(name=target["bucket"]) if visible else {},
        "artifacts":dict(image_summary=dict(fully_qualified_digest=target["image"])),
        "regions":dict(name=target["region"],status="UP",quotas=[dict(metric="CPUS",limit=12,usage=2)]),
        "project-info":dict(quotas=[dict(metric="CPUS_ALL_REGIONS",limit=24,usage=4)])
    }[key]
    return SimpleNamespace(stdout=json.dumps(response))
print(json.dumps(readiness.check(target, run=sdk)))
`);
  const report=JSON.parse(execFileSync(process.env.PYTHON||'python',['-B','-c',script],
    {input:JSON.stringify([account,destination,ready]),encoding:'utf8',env:pythonEnv(),windowsHide:true}));
  assert.equal(report.ready,ready);
  return report;
}

// Keep scratch, transfer limits, cadence, job resources and workload tied to the
// selected package. build_plan only renders local text, with no provider access.
const renderPlan=fixtureScript(`
import json,sys
from junctionrl.deployment import build_plan
payload = json.load(sys.stdin)
print(json.dumps(build_plan(payload["config"], target="batch", **payload["resources"])))
`);

function prepared({definition,variant,target:destination,resources}, id=attemptId) {
  const config = definition.variants[variant-1].config;
  const files=JSON.parse(execFileSync(process.env.PYTHON||'python',['-B','-c',renderPlan],
    {input:JSON.stringify({config,resources}),encoding:'utf8',env:pythonEnv(),windowsHide:true}));
  const job=JSON.parse(files['job.json']);
  delete files['job.json'];
  const spec=job.taskGroups[0].taskSpec;
  spec.volumes[0].gcs.remotePath=destination.bucket;
  spec.runnables[0].container.imageUri=destination.image;
  job.allocationPolicy.serviceAccount.email=destination.service_account;
  const review = {
    project:destination.project, region:destination.region, bucket:destination.bucket,
    job_id:id===attemptId?jobId:cancelled.jobId, attempt:id,
    predecessor:id===successor?cancelled.attemptId:null, account_sha256:digest(account),
    definition_id:definition.definitionId, variant, files, job
  };
  return {review,review_sha256:digest(JSON.stringify(review)),state:'PREPARED',local_verified:false,updated:time};
}

async function fixture(t) {
  const harness = await startWorkbench(t, {width:1366,height:960});
  const {context,url,assertNoExecution} = harness;
  const starter = await (await context.request.get(url+'data/0')).json();
  const calls = [], failures = [], reservations = [];
  const state = {
    cloud:{session:settingsSession, connected:false, forcedOffline:false, target:null, account:null, readiness:null},
    budget:{enabled:false, currency:'EUR', limit:'0', revision:0, session:settingsSession},
    session:'a'.repeat(43), permitted:false, receipt:null, nextState:'RUNNING', imported:false,
    archives:[{archive:'artifacts-'+'d'.repeat(32)+'.tar.gz',size:512,generation:'101'},
      {archive,generation,size:850000}], transfers:[], quote:null
  };
  const rotate = () => {state.session = String.fromCharCode(state.session.charCodeAt(0)+1).repeat(43)};
  function budget() {
    const {session,...saved}=state.budget;
    const committed=reservations.reduce((total,r)=>total+Number(r.amount),0);
    const remaining=Number(saved.limit)-committed;
    const estimated=state.quote?.amount ?? null;
    const allowed=!!(estimated && saved.enabled && Number(estimated)<=remaining && state.receipt?.state==='PREPARED');
    return {...saved, estimated, assumptions:state.quote?.assumptions ?? null, allowed,
      approval:allowed?digest(JSON.stringify([state.receipt.review_sha256,state.quote,saved])):null,
      committed:String(committed),remaining:String(remaining),
      reason:allowed?null:!saved.enabled?'Cloud spending is off.':!estimated?'An estimate is required.':'No new approval.'};
  }
  const current = () => ({...state.receipt,budget:budget()});
  const count = action => calls.filter(c => c.action===action).length;
  const last = action => calls.filter(c => c.action===action).at(-1)?.payload;
  function result() {
    const sample=loss=>({vehicle_time_loss_s:loss,mean_queue_vehicles:2,scheduled:20,
      inserted:18,arrived:16,routes_sha256:'b'.repeat(64),teleports:0,colliding_vehicles:0});
    const final=[24,25].map(seed=>({traffic_seed:seed,...sample(seed*10),baselines:{fixed:sample(300),queue:sample(200)}}));
    const config=state.request.definition.variants[state.request.variant-1].config;
    const sparkline=[4.5,3.2,4.1,3.6,2.8,3.1];
    const training=sparkline.map((mean_queue_vehicles,i)=>({
      ...sample(310-i*10),mean_queue_vehicles,episode:i+1,traffic_seed:config.training.traffic_seeds[i]
    }));
    const checkpoint='episode-000006-ae71304c99';
    return {...starter,batchReceipt:ids,template:false,name:'Morning signal study',source:'e'.repeat(64),started_at:time,
      config,final,training,trainingCount:training.length,latestEpisode:training.length,sparkline,
      learner:{...starter.learner,episodes:training.length,decisions:108,checkpoint},
      validation:[{...sample(235),episode:6,checkpoint,traffic_seed:23}],validationCount:1,
      recording:{available:true,episodeCount:6,profile:'minimal',paged:true,bytes:37632},
      availableEpisodes:[1,2,3,4,5,6],errors:[]};
  }
  await context.route('**/*',async route=>{
    const req=route.request();
    const {pathname:p,origin}=new URL(req.url());
    if(origin!==new URL(url).origin)return route.fallback();
    const send=json=>route.fulfill({json});
    const reject=error=>route.fulfill({status:400,json:{error}});
    const cloud=state.cloud;
    if(state.imported && ['/catalog/0','/data/0','/series/0','/episode/0/0'].includes(p))return send(result());
    if(p==='/batch-capabilities')return send(cloud.connected?
      {enabled:true,live:true,simulated:false,session:state.session,connected:true,account:cloud.account,
        account_sha256:digest(cloud.account),target:cloud.target,readiness:cloud.readiness}:
      {enabled:false,live:false,simulated:false,connectable:true});
    if(!/^\/(cloud|budget|batch)\//.test(p))return route.fallback();
    try {
      assert.equal(req.method(),'POST');
      const payload=req.postDataJSON();
      const action=p.slice(p.lastIndexOf('/')+1);
      calls.push({action,payload});
      if(p.startsWith('/budget/')||p.startsWith('/cloud/')){
        if(action!=='read')assert.equal(req.headers()['x-junctionrl-settings-session'],settingsSession);
        if(p.startsWith('/budget/')){
          if(action==='save'){
            assert.equal(payload.revision,state.budget.revision);
            state.budget={...payload,revision:payload.revision+1,session:settingsSession};
          }else assert.equal(action,'read');
          return send(state.budget);
        }
        if(action==='connect'){
          Object.assign(cloud,{target:payload.target,connected:true,account,readiness:null});
          rotate();
        }else if(action==='disconnect'){
          Object.assign(cloud,{connected:false,account:null,readiness:null});
          rotate();
        }else if(action==='check'){
          assert.ok(cloud.connected);
          cloud.readiness=checks(cloud.target,state.permitted);
          rotate();
        }else assert.equal(action,'read');
        return send(cloud);
      }
      assert.equal(req.headers()['x-junctionrl-batch-session'],cloud.connected?state.session:undefined);
      const reply=data=>send({...data,live:cloud.connected});
      if(action==='prepare'){
        assert.deepEqual(payload.target,cloud.target);
        assert.ok(cloud.readiness?.ready);
        state.request=payload;
        state.receipt=prepared(payload);
        state.quote=null;
        return reply(current());
      }
      if(action==='list')return reply({jobs:state.receipt?[current()]:[]});
      assert.equal(payload.jobId,state.receipt.review.job_id);
      if(action==='current')return reply(current());
      if(action==='history')return reply({attempts:[current()]});
      assert.equal(payload.attemptId,state.receipt.review.attempt);
      switch(action){
        case 'quote':
          assert.equal(payload.review_sha256,state.receipt.review_sha256);
          state.quote=payload;
          break;
        case 'submit':
          assert.ok(budget().allowed);
          assert.equal(payload.approved_sha256,budget().approval);
          assert.equal(reservations.length,0);
          reservations.push({attemptId:payload.attemptId,amount:state.quote.amount});
          state.receipt.state='SUBMISSION_UNKNOWN';
          return route.abort();
        case 'refresh':
          const observed={RUNNING:'2026-12-01T10:11:00Z',SUCCEEDED:'2026-12-01T10:21:00Z',
            CANCELLED:'2026-12-02T09:15:00Z'}[state.nextState];
          Object.assign(state.receipt,{state:state.nextState,provider_state:state.nextState,
            provider_observed_at:observed,updated:observed});
          break;
        case 'cancel': state.receipt.state='CANCEL_REQUESTED'; break;
        case 'retry':
          assert.ok(state.budget.enabled);
          assert.equal(state.receipt.state,'CANCELLED');
          state.receipt=prepared(state.request,successor);
          state.quote=null;
          break;
        case 'archives':return reply({archives:state.archives});
        case 'retrieve': {
          assert.deepEqual(payload,{...ids,archive,generation});
          const failure=state.transfers.shift();
          if(failure==='offline')return route.abort();
          if(failure)return reject(failure);
          Object.assign(state.receipt,{local_verified:true,archive,archive_generation:generation,
            archive_size:state.archives.at(-1).size,archive_sha256:'62af'.repeat(16)});
          break;
        }
        case 'open':
          assert.deepEqual(payload,ids);
          assert.ok(state.receipt.local_verified);
          state.imported=true;
          return reply({indices:[0]});
        default:assert.fail('Unexpected '+p);
      }
      return reply(current());
    } catch(error) {
      failures.push(error.message);
      return reject(error.message);
    }
  });
  t.after(()=>assert.deepEqual(failures,[]));
  return {...harness,state,count,last,rotate,reservations,starter,assertNoExecution};
}


async function review(page, name) {
  await page.locator('[data-new-study="demo"]').first().click();
  await page.locator('#draftName').fill(name);
  await page.getByRole('navigation',{name:'Designer sections'}).getByRole('button',{name:/Study/}).click();
  await field(page,'comparison.values').fill('6');
  await page.locator('#studyNext').press('Enter');
  await expect(page.locator('#runLocal')).toBeVisible();
  await expect(page.locator('#deployPlan')).toBeVisible();
  await expect(batch(page,'Review')).toBeVisible();
}

async function estimate(page) {
  await click(page,'Estimate');
  await batch(page,'Amount').fill(amount);
  await batch(page,'Assumptions').fill(assumptions);
  await frame(page,'estimate',batch(page,'Amount'));
  await click(page,'SaveEstimate');
  await expect(batch(page,'Submit')).toBeEnabled();
}

async function consent(page, action, attempt) {
  await click(page,action);
  const confirm=batch(page,'Confirm');
  await expect(confirm).toBeDisabled();
  await expect(batch(page,'Cost')).not.toBeChecked();
  await batch(page,'Match').fill('jr-'+'9'.repeat(32));
  await batch(page,'Cost').check();
  await expect(confirm).toBeDisabled();
  await batch(page,'Match').fill(attempt);
  await expect(confirm).toBeEnabled();
}

async function history(page, url, selected=attemptId) {
  await page.goto(url+'#jobs');
  await click(page,'History');
  await expect(batch(page,'Current')).toContainText(selected);
}

test('Cloud journey: fresh profile to a recovered, verified Batch result without duplicate submission',
  {timeout:90000},async t=>{
  const {page,context,url,state,count,last,reservations,assertNoExecution}=await fixture(t);
  await page.goto(url);
  await review(page,'Morning signal study');
  const route=new URL(page.url()).hash;
  await expect(batch(page,'Review')).toHaveText('Set up Cloud');
  await click(page,'Review');
  await input(page,'variant').selectOption('2');
  await click(page,'Setup');
  await expect(page.locator('#cs-session')).toHaveText('Disconnected');
  await expect(page.locator('#cs-saved')).toHaveText(/Off/);
  await expect(page.locator('#allowCloudSpending')).not.toBeChecked();
  assert.equal(count('connect')+count('check')+count('prepare')+count('submit'),0);
  await page.locator('.cs-worker-guide summary').click();
  await expect(page.locator('.cs-worker-guide a')).toHaveAttribute('href','/guide#cloud');
  await frame(page,'worker',page.locator('#cs-connection'));
  await page.locator('.cs-worker-guide summary').click();
  const wrongProject='junction-lab-old';
  for(const [name,value] of Object.entries({...target, project:wrongProject})){
    const control=page.locator('#cs-'+(name==='service_account'?'worker':name));
    await expect(control).toHaveValue('');
    await control.fill(value);
  }
  await page.locator('#cs-connect').click();
  await expect(page.locator('#cs-account')).toHaveText(account);
  assert.equal(count('check')+count('save'),0);
  await page.locator('#cs-readiness').click();
  await expect(page.locator('#cs-checks')).toContainText('Bucket metadata unavailable.');
  await expect(page.locator('#cs-checks')).toContainText('Object access and transfer charges unverified.');
  await frame(page,'permission',page.locator('#cs-checks'));
  await page.locator('[data-remedy="bucket"]').first().click();
  await expect(page.locator('#cs-bucket')).toBeFocused();
  await page.locator('#cs-project').fill(target.project);
  await frame(page,'setup',page.locator('#cs-fields'));
  await page.locator('#cs-connect').click();
  await expect(page.locator('#cs-target')).toContainText(target.project);
  assert.deepEqual(last('connect'),{target});
  assert.equal(count('disconnect'),1);
  await expect(page.locator('#cs-checks')).toBeHidden();
  state.permitted=true;
  await page.locator('#cs-readiness').press('Enter');
  await expect(page.locator('#cs-checks')).toContainText('Bucket metadata visible.');
  await frame(page,'readiness',page.locator('#cs-checks'));
  await page.setViewportSize({width:390,height:844});
  await frame(page,'mobile',page.locator('#cs-target'));
  await page.setViewportSize({width:1366,height:960});
  assert.equal(count('connect'),2);
  assert.equal(count('check'),2);
  assert.equal(count('submit')+count('save')+count('prepare'),0);
  await expect(page.locator('#allowCloudSpending')).not.toBeChecked();
  await page.locator('#allowCloudSpending').check();
  await page.locator('#cs-limit').fill('5');
  await page.getByRole('button',{name:'Save changes',exact:true}).click();
  await expect(page.locator('#cs-saved')).toHaveText(/On/);
  await frame(page,'allowance',page.locator('#cs-budget'));
  await page.locator('#cs-return').click();
  await expect(input(page,'variant')).toHaveValue('2');
  assert.equal(new URL(page.url()).hash,route);
  await expect(batch(page,'Dialog')).toContainText(target.project);
  assert.ok(await batch(page,'Dialog').evaluate(el=>el.contains(document.activeElement)));
  assert.equal(count('submit')+count('prepare'),0);
  const duration=input(page,'wall_time_limit_seconds');
  await expect(duration).toHaveValue('900');
  await duration.fill('1209601');
  await click(page,'Prepare');
  assert.equal(count('prepare'),0);
  assert.ok(await duration.evaluate(el=>el.validity.rangeOverflow));
  await duration.fill('10800');
  await page.locator('#batchForm details summary').last().click();
  await input(page,'estimated_wall_seconds').fill('600');
  await input(page,'estimated_output_bytes').fill('1048576');
  await frame(page,'resources',duration);
  await click(page,'Prepare');
  await expect(batch(page,'Estimate')).toBeEnabled();
  const request=last('prepare');
  assert.equal(request.variant,2);
  assert.equal(request.resources.wall_time_limit_seconds,10800);
  assert.equal(request.resources.workers,1);
  const selected=request.definition.variants[1].config;
  assert.equal(selected.environment.decision_s,6);
  assert.deepEqual(selected.training.traffic_seeds,[101,102,103,104,105,106]);
  assert.deepEqual(selected.validation.history,{mode:'final'});
  await expect(batch(page,'Page')).toContainText(attemptId);
  await expect(batch(page,'Page')).toContainText(target.image);
  await expect(batch(page,'Page')).toContainText('Estimated scratch');
  await expect(batch(page,'Page')).toContainText('Max download');
  await expect(batch(page,'EditResources')).toBeEnabled();
  await frame(page,'review',page.locator('.batchResources'));
  await estimate(page);
  await expect(page.locator('.batchBudget')).toContainText('EUR 1.25');
  await consent(page,'Submit',attemptId);
  await frame(page,'confirm',batch(page,'Match'));
  assert.equal(count('submit'),0);
  await click(page,'Confirm');
  await expect(batch(page,'Dialog')).toContainText(/unknown|lost/i);
  assert.deepEqual(reservations,[{attemptId,amount}]);
  await page.close();

  const resumed=await context.newPage();
  resumed.setDefaultTimeout(6000);
  await history(resumed,url);
  assert.equal(count('submit'),1);
  assert.equal(count('refresh'),0);
  await expect(batch(resumed,'Submit')).toBeHidden();
  await expect(batch(resumed,'Retry')).toBeHidden();
  await frame(resumed,'reconnect',batch(resumed,'Current'));
  await click(resumed,'Reconnect');
  await expect(resumed.locator('.batchState')).toHaveText(/running/i);
  assert.deepEqual(last('refresh'),ids);
  await expect(batch(resumed,'Logs')).toHaveAttribute('href',/console\.cloud\.google\.com/);
  await frame(resumed,'running',resumed.locator('.batchState'));
  state.nextState='SUCCEEDED';
  await click(resumed,'Refresh');
  await expect(batch(resumed,'Find')).toBeEnabled();
  assert.equal(count('refresh'),2);
  assert.equal(count('archives')+count('retrieve'),0);
  await click(resumed,'Find');
  await expect(batch(resumed,'Archive').locator('option')).toHaveCount(3);
  await expect(batch(resumed,'Retrieve')).toBeDisabled();
  assert.deepEqual(last('archives'),ids);
  await batch(resumed,'Archive').selectOption(archive);
  await expect(batch(resumed,'Page')).toContainText(generation);
  await frame(resumed,'archives',batch(resumed,'Archive'));
  state.transfers=['offline','Archive integrity check failed.'];
  await click(resumed,'Retrieve');
  await expect(batch(resumed,'Retrieve')).toHaveText(/Retry transfer/);
  await expect(batch(resumed,'Open')).toBeHidden();
  await click(resumed,'Retrieve');
  await expect(batch(resumed,'Dialog')).toContainText('Archive integrity check failed.');
  await expect(batch(resumed,'Open')).toBeHidden();
  await frame(resumed,'transfer',batch(resumed,'Archive'));
  await click(resumed,'Retrieve');
  await expect(batch(resumed,'Open')).toBeEnabled();
  await frame(resumed,'verified',resumed.locator('#batchCurrent .job-path').first());
  assert.equal(count('retrieve'),3);
  assert.equal(count('archives'),1);
  assert.equal(count('retry'),0);
  assert.equal(count('submit'),1);
  assert.deepEqual(reservations,[{attemptId,amount}]);
  await expect(batch(resumed,'Page')).toContainText(generation);
  await expect(batch(resumed,'Page')).toContainText(state.receipt.archive_sha256);
  await click(resumed,'Open');
  await expect(batch(resumed,'Confirm')).toBeEnabled();
  await frame(resumed,'trust',batch(resumed,'Confirm'));
  assert.equal(count('open'),0);
  await click(resumed,'Confirm');
  await expect(resumed.locator('#cloudReceipt')).toBeVisible();
  await frame(resumed,'results',resumed.locator('#cloudReceipt'));
  assert.equal(count('open'),1);
  await resumed.locator('[data-open]').first().click();
  await resumed.locator('#draw').selectOption('24');
  await expect(resumed.locator('.result-service-scroll').first()).toContainText('240.00');
  await resumed.locator('#back-results').click();
  await resumed.locator('#cloudReceipt').click();
  await expect(batch(resumed,'Current')).toContainText(attemptId);
  assert.equal(count('open')+count('submit'),2);
  assert.equal(count('prepare'),1);
  t.diagnostic('2 explicit connections, 2 checks, 1 reservation and submit, 2 refreshes, 1 discovery, 3 transfer attempts, 1 import');
  await assertNoExecution();
});


function seedReview(f, status='PREPARED') {
  const {state,starter}=f;
  Object.assign(state.cloud,{connected:true,target,account,readiness:checks(target,true)});
  Object.assign(state.budget,{revision:1,enabled:true,limit:'5'});
  state.request={target,resources:{workers:1,wall_time_limit_seconds:10800},variant:1,
    definition:{definitionId:'5'.repeat(64),variants:[{config:starter.config}]}};
  state.receipt={...prepared(state.request),state:status};
  state.quote={amount,assumptions};
}

test('Cloud journey: account, project, session and estimate changes invalidate open approvals',
  {timeout:55000},async t=>{
  const f=await fixture(t);
  const {page,url,state,count,reservations,assertNoExecution}=f;
  for (const change of ['account','project','session','duration','estimate']){
    seedReview(f);
    await history(page,url);
    await consent(page,'Submit',attemptId);
    const reads=count('current');
    if(change==='account')state.cloud.account='second@example.invalid';
    if(change==='project')state.cloud.target={...target,project:'second-project'};
    if(change==='session')f.rotate();
    if(change==='duration'){
      state.request.resources.wall_time_limit_seconds++;
      state.receipt=prepared(state.request);
    }
    if(change==='estimate')state.quote={amount:'2.5',assumptions:'Updated gross cost'};
    await click(page,'Confirm');
    const alert=batch(page,'Dialog').locator('[role=alert]').first();
    await expect(alert).toContainText(['estimate','duration'].includes(change)?/changed|expired/i:/session changed/i);
    await expect(batch(page,'Confirm')).toBeHidden();
    assert.equal(count('current')-reads,['estimate','duration'].includes(change)?1:0);
    assert.equal(count('submit')+count('retry')+count('refresh'),0);
    assert.deepEqual(reservations,[]);
    await page.goto('about:blank');
  }
  await assertNoExecution();
});

test('Junction journey: Batch requires separate transfer consent on each confirmation',
  {timeout:30000},async t=>{
  const f=await fixture(t);
  const {page,url,state,count,last,reservations,assertNoExecution}=f;
  seedReview(f);
  // Inject only the reviewed import digest at the provider response boundary.
  // The bundle and provider are never uploaded by this fixture.
  const hash=digest('reviewed junction inputs');
  state.receipt.review.import_sha256=hash;
  state.receipt.review_sha256=digest(JSON.stringify(state.receipt.review));
  await history(page,url);
  const transfer=batch(page,'Transfer'), confirm=batch(page,'Confirm');
  for(const leave of [true,false]){
    await click(page,'Submit');
    await expect(transfer).not.toBeChecked();
    await expect(batch(page,'Dialog')).toContainText(target.project);
    await batch(page,'Match').fill(attemptId);
    await batch(page,'Cost').check();
    await expect(confirm).toBeDisabled();
    assert.equal(count('submit'),0);
    await transfer.check();
    await expect(confirm).toBeEnabled();
    if(leave)await click(page,'Back');
  }
  await click(page,'Confirm');
  await expect(batch(page,'Dialog')).toContainText(/unknown|lost/i);
  await expect.poll(()=>count('submit')).toBe(1);
  assert.equal(last('submit').transfer_sha256,hash);
  assert.deepEqual(reservations,[{attemptId,amount}]);
  await assertNoExecution();
});

test('Cloud journey: spending off still permits exact cancellation, retry requires a fresh review',
  {timeout:45000},async t=>{
  const f=await fixture(t);
  const {page,state,url,count,last,reservations,assertNoExecution}=f;
  seedReview(f,'RUNNING');
  state.receipt={...prepared(state.request,cancelled.attemptId),state:'RUNNING',
    updated:'2026-12-02T09:12:00Z',provider_state:'RUNNING',provider_observed_at:'2026-12-02T09:12:00Z'};
  state.budget.enabled=false;
  reservations.push({attemptId:cancelled.attemptId,amount});
  await history(page,url,cancelled.attemptId);
  await expect(page.locator('.batchBudget')).toContainText(/Off/);
  await expect(batch(page,'Cancel')).toBeEnabled();
  await consent(page,'Cancel',cancelled.attemptId);
  assert.equal(count('cancel'),0);
  await frame(page,'cancel',batch(page,'Match'));
  await click(page,'Confirm');
  await expect(page.locator('.batchState')).toContainText(/cancel requested/i);
  assert.deepEqual(last('cancel'),cancelled);
  state.nextState='CANCELLED';
  await click(page,'Refresh');
  await expect(page.locator('.batchState')).toContainText(/cancelled/i);
  await expect(batch(page,'Retry')).toBeHidden();
  assert.equal(count('cancel'),1);
  assert.equal(count('refresh'),1);
  assert.equal(count('submit')+count('retry'),0);
  Object.assign(state.budget,{enabled:true,revision:2});
  await click(page,'Reload');
  await click(page,'Retry');
  await expect(batch(page,'Dialog')).toContainText(/new attempt|from the beginning|from scratch/i);
  await frame(page,'retry',batch(page,'Confirm'));
  assert.equal(count('retry'),0);
  await click(page,'Confirm');
  await expect(batch(page,'Current')).toContainText(successor);
  await expect(batch(page,'Estimate')).toBeEnabled();
  await expect(batch(page,'Submit')).toBeHidden();
  assert.deepEqual(last('retry'),cancelled);
  assert.equal(count('retry'),1);
  assert.equal(count('submit'),0);
  assert.deepEqual(reservations,[{attemptId:cancelled.attemptId,amount}]);
  await assertNoExecution();
});


test('Cloud journey: no automatic download, including a single oversized or changed archive',
  {timeout:30000},async t=>{
  const f=await fixture(t);
  const {page,url,state,count,assertNoExecution}=f;
  seedReview(f,'SUCCEEDED');
  await history(page,url);
  state.archives=[];
  await click(page,'Find');
  await expect(batch(page,'Candidates')).toContainText('No archive found');
  state.archives=[{archive,generation,size:1000000001}];
  await click(page,'Find');
  await expect(batch(page,'Selection')).toContainText(/exceeds the transfer limit/);
  await expect(batch(page,'Retrieve')).toBeDisabled();
  state.receipt.archive=archive;
  state.receipt.archive_generation='9007199254740992';
  state.archives[0].size=512;
  await click(page,'Reload');
  await click(page,'Find');
  await expect(batch(page,'Selection')).toContainText(/differs from the recorded archive/);
  await expect(batch(page,'Retrieve')).toBeDisabled();
  assert.equal(count('archives'),3);
  assert.equal(count('retrieve')+count('submit')+count('retry')+count('open'),0);
  await assertNoExecution();
});
