'use strict';
// Receipts are workspace records. Only a deliberate action may contact a provider.
window.Batch = (() => {
  async function readMode() {
    try {
      const response = await fetch('/batch-capabilities', {cache:'no-store', redirect:'error'});
      if (!response.ok) return null;
      const flags = await response.json();
      if (flags?.connectable === true && flags.enabled === false && flags.live === false &&
          flags.simulated === false && !flags.connected && !('session' in flags))
        return {connectable:true,live:false,simulated:false};
      if (flags?.enabled !== true || typeof flags.live !== 'boolean' ||
          typeof flags.simulated !== 'boolean' || (flags.live && flags.simulated)) return null;
      if (flags.live) {
        if (typeof flags.session !== 'string' || !/^[A-Za-z0-9_-]{43}$/.test(flags.session)) return null;
      } else if ('session' in flags) return null;
      if (flags.connected === true) {
        if (!flags.live || !flags.account || !/^[0-9a-f]{64}$/.test(flags.account_sha256) ||
            !targetFields.every(key => typeof flags.target?.[key] === 'string' && flags.target[key])) return null;
        return flags;
      }
      return {live:flags.live, simulated:flags.simulated, session:flags.session};
    } catch {
      return null;
    }
  }
  const targetFields = ['project','region','bucket','service_account','image'];
  let capabilities = readMode();
  function invalidate() { capabilities = readMode(); }
  // Config objects cross Python and browser serializers. Only array order is significant.
  function sameData(a,b) {
    if (a===b) return true;
    if (!a || !b || typeof a!=='object' || typeof b!=='object' || Array.isArray(a)!==Array.isArray(b)) return false;
    const keys=Object.keys(a);
    return keys.length===Object.keys(b).length && keys.every(k=>Object.hasOwn(b,k) && sameData(a[k],b[k]));
  }
  const sameTarget = (a,b) => targetFields.every(key => a?.[key] === b?.[key]);
  function receiptTarget(review) {
    return {project:review.project,region:review.region,bucket:review.bucket,
      service_account:review.job?.allocationPolicy?.serviceAccount?.email,
      image:review.job?.taskGroups?.[0]?.taskSpec?.runnables?.[0]?.container?.imageUri};
  }

  async function historyButton(host) {
    const mode = await capabilities;
    if (!mode || !host?.isConnected || host.querySelector('#batchHistory')) return;
    const button = document.createElement('button');
    button.id = 'batchHistory';
    button.textContent = 'Batch history';
    button.onclick = () => show(mode);
    host.append(button);
    if (window.Workbench?.takeCloudVariant?.() === 0) {
      button.focus();
      show(mode);
    }
  }

  async function showAttempt(jobId) {
    const mode = await capabilities;
    if (mode) show(mode,null,null,null,jobId);
  }

  async function reviewButton(anchor, definition, valid) {
    const mode = await capabilities;
    if (!mode || !anchor?.isConnected || !valid()) return;
    const button = document.createElement('button');
    button.id = 'batchReview';
    button.textContent = mode.connectable && !mode.connected ? 'Set up Cloud' : 'Review Google Batch';
    button.onclick = () => { if (valid()) show(mode, definition, valid); };
    anchor.before(button);
    const returning = window.Workbench?.takeCloudVariant?.();
    if (returning > 0 && definition.variants[returning-1]) {
      button.focus();
      show(mode,definition,valid,returning);
    }
  }

  const field = (name, value) => `<div><dt>${esc(name)}</dt><dd>${esc(value ?? 'Unavailable')}</dd></div>`;
  const slot = number => 'Variant '+number+' in execution · '+(number===1?'Baseline':'Variant '+(number-1))+' in Designer';
  const status = state => state.replaceAll('_',' ').toLowerCase();
  const budgetKnown = b => ['EUR','GBP','USD'].includes(b?.currency) && typeof b.enabled === 'boolean'
    && (b.enabled || b.committed !== null || b.remaining !== null);
  const knownRevision = b => Number.isSafeInteger(b?.revision) && b.revision >= 0;
  const money = value => typeof value === 'string' && /^[0-9]{1,12}(?:\.[0-9]{1,6})?$/.test(value);
  const positive = value => money(value) && /[1-9]/.test(value);
  // Compare the six decimal places accepted by the ledger without binary rounding.
  function millionths(amount) {
    const [whole, fraction=''] = amount.split('.');
    return BigInt(whole + fraction.padEnd(6,'0'));
  }
  function canSubmit(b) {
    // The server binds the exact estimate, settings and commitments to this approval
    // and rechecks the allowance atomically before staging.
    return budgetKnown(b) && b.enabled && b.allowed === true && !b.reason &&
      positive(b.estimated) && positive(b.remaining) && positive(b.limit) && money(b.committed) &&
      millionths(b.estimated) <= millionths(b.remaining) &&
      millionths(b.committed) + millionths(b.remaining) === millionths(b.limit) &&
      knownRevision(b) && typeof b.assumptions === 'string' && b.assumptions.trim() &&
      typeof b.approval === 'string' && /^[a-f0-9]{64}$/.test(b.approval);
  }

  function spending(b, prepared) {
    if (!budgetKnown(b)) {
      return `<p class="batchRisk">Spending details unavailable. Submission blocked. ${esc(b?.reason || '')}</p>`;
    }
    const cost = amount => money(amount) ? b.currency + ' ' + amount : 'Unknown';
    const off = b.enabled !== true;
    const reason = prepared && !canSubmit(b) && !off ? b.reason || 'Review the spending settings and estimate.' : '';
    return `<section class="batchBudget">
      <h3>Cloud spending · ${off ? 'Off' : 'On'}</h3>
      <p>Saved settings revision · ${knownRevision(b) ? b.revision : 'Unknown'}</p>
      <dl class="batchGrid">${field('Gross estimate · this attempt',cost(b.estimated))}
        ${field('Committed · investigation',cost(b.committed))}
        ${field('Remaining of '+cost(b.limit),cost(b.remaining))}</dl>
      ${b.assumptions ? '<p><strong>Assumptions</strong> · '+esc(b.assumptions)+'</p>' : ''}
      ${off ? '<p class="batchRisk">New submissions and retries are off, including jobs paid with credits. Check Settings → Cloud. Existing jobs continue.</p>' : ''}
      ${reason ? '<p class="batchRisk">Submission blocked. '+esc(reason)+'</p>' : ''}
      <small>Estimates count before credits. Earlier attempts still count after cancellation or failure. Actual charges can exceed the limit.</small>
    </section>`;
  }
  function science(config) {
    const seeds = values => values?.length > 10 ?
      values.slice(0,3).join(', ')+' … '+values.at(-1)+' · '+values.length.toLocaleString()+' in reviewed YAML' : values?.join(', ');
    const schedule = config.validation.history;
    return `<dl class="batchGrid">
      ${field('Decision interval', (config.environment.decision_s ?? 3) + ' s')}
      ${field('Episodes per learner', config.training.episodes)}
      ${field('Learner seeds', seeds(config.training.policy_seeds))}
      ${field('Training traffic', seeds(config.training.traffic_seeds))}
      ${field('Save interval',config.training.checkpoint_every_episodes && config.training.checkpoint_every_episodes+' episodes')}
      ${field('Validation history',schedule?.mode==='periodic'?'Every '+schedule.every_episodes+' episodes plus final':
        schedule?.mode==='final'?'Final only':'Every saved checkpoint')}
      ${field('Validation traffic', seeds(config.validation.traffic_seeds))}
      ${field('Held-out traffic', seeds(config.evaluation.traffic_seeds))}</dl>`;
  }

  function show(mode, definition, valid, returning, jobId) {
    if (document.getElementById('batchDialog')) return;
    const {live, simulated, session} = mode;
    const {connected, target, readiness} = mode;
    const disconnected = !connected && (mode.connectable || (live && !!window.Workbench?.cloudSetup));
    const interactive = !disconnected && (live || simulated);
    let modeChanged = false;
    let preferredJob = jobId;
    let selectedVariant = returning || 1;
    let transferRetry;
    const openSettings = () => {
      close();
      if (window.Workbench?.cloudSetup) Workbench.cloudSetup(definition && !q('#batchCurrent') ? selectedVariant : undefined);
      else window.Workbench?.settings?.();
    };
    const dialog = document.createElement('dialog');
    dialog.id = 'batchDialog';
    dialog.dataset.mode = live ? 'live' : simulated ? 'simulated' : 'preview';
    dialog.className = 'job-modal';
    dialog.setAttribute('aria-labelledby','batchTitle');
    dialog.innerHTML = `<header>
      <div class="job-row"><small>GOOGLE CLOUD BATCH · EXPERIMENTAL · ${disconnected ? 'DISCONNECTED' : live ? 'LIVE' : simulated ? 'SIMULATION' : 'OFFLINE'}</small><button id="batchClose">Close</button></div>
      <h2 id="batchTitle" tabindex="-1">Batch history</h2>
      <p>${live && !disconnected ? 'Live mode. Submission can incur charges. Closing the Workbench does not stop a job.' :
        simulated ? 'Test mode uses a simulated transport. No cloud charges.' :
        disconnected ? 'The Workbench is offline. Connecting leaves cloud spending unchanged.' :
        'Offline preview only. Close to export a deployment plan. Live actions are unavailable.'}</p>
      </header>
      <div class="job-body" role="region" aria-labelledby="batchTitle" tabindex="0"><div id="batchPage"></div></div>
      <footer><div role="alert" tabindex="-1" class="job-error"></div><div role="status"></div>
      <div class="job-row"><button id="batchReload">Reopen history</button>
      <div class="job-actions" id="batchActions"></div></div></footer>`;
    document.body.append(dialog);
    const q = selector => dialog.querySelector(selector);
    const page = q('#batchPage'), actions = q('#batchActions');
    const error = q('[role=alert]'), notice = q('[role=status]');
    let busy = false;
    const close = () => dialog.close();
    q('#batchClose').onclick = close;
    page.addEventListener('click', event => {
      if (event.target.closest('#batchSettings') && !busy && dialog.open) openSettings();
    });
    window.addEventListener('popstate', close);
    dialog.onclose = () => {
      window.removeEventListener('popstate', close);
      dialog.remove();
    };
    dialog.showModal();

    function render(title, content) {
      transferRetry = null;
      q('#batchTitle').textContent = title;
      page.innerHTML = content;
      dialog.scrollTop = page.parentElement.scrollTop = 0;
      actions.replaceChildren();
      error.textContent = '';
      notice.textContent = '';
    }

    function button(id, name, click, primary = true) {
      const b = document.createElement('button');
      b.id = 'batch' + id;
      b.textContent = name;
      b.onclick = click;
      if (primary) b.className = 'primary';
      actions.append(b);
      return b;
    }

    async function post(action, data) {
      const current = await readMode();
      if (modeChanged || !current || current.live !== live ||
          current.simulated !== simulated || current.session !== session ||
          !!current.connected !== !!connected || !!current.connectable !== !!mode.connectable ||
          (connected && (current.account_sha256 !== mode.account_sha256 || current.account !== mode.account ||
            !sameTarget(current.target,target) || !sameData(current.readiness,readiness)))) {
        modeChanged = true;
        throw Error('Batch session changed or unavailable. Reload the Workbench.');
      }
      if (!dialog.open) throw Error('Dialog closed.');
      if (disconnected && !['list','history','current','open'].includes(action))
        throw Error('Connect Google Cloud to use this action.');
      if (connected && ['prepare','submit','retry'].includes(action) && readiness?.ready !== true)
        throw Error('Check readiness in Settings before preparing a job.');
      if (['prepare','submit','retry'].includes(action) && definition && !q('#batchCurrent') && !valid())
        throw Error('The study changed. Close Batch and review the draft again.');
      let response, body;
      try {
        const headers = {'Content-Type':'application/json'};
        if (live) headers['X-JunctionRL-Batch-Session'] = session;
        response = await fetch('/batch/' + action, {
          method:'POST', redirect:'error', headers,
          body:JSON.stringify(data)
        });
        body = await response.json();
      } catch {
        throw Error('Connection lost. The outcome is unknown.');
      }
      if (response.status === 409 && /session/i.test(body?.error)) modeChanged = true;
      if (!response.ok || body.error) throw Error(body.error || 'Batch request unavailable.');
      if (body.live !== live || ('simulated' in body && body.simulated !== simulated)) {
        modeChanged = true;
        throw Error('Batch mode changed. Check the attempt after reloading the Workbench.');
      }
      return body;
    }

    async function run(message, task) {
      if (busy || !dialog.open) return;
      busy = true;
      error.textContent = '';
      notice.textContent = message;
      page.inert = actions.inert = q('#batchReload').disabled = true;
      try {
        await task();
      } catch (e) {
        if (!dialog.open) return;
        notice.textContent = '';
        const help = transferRetry ? ' Check the selected object and local storage. Retry transfer checks the receipt again and never resubmits training.' :
          q('#batchForm') ? ' Check the selected variant and deployment identifiers before preparing again.' :
          ' Reopen history to check the saved state before trying again.';
        error.textContent = modeChanged ? e.message : e.message + help;
        actions.replaceChildren();
        if (modeChanged) {
          q('#batchReload').hidden = true;
          page.replaceChildren();
        } else if (q('#batchForm')) prepareButton();
        else if (transferRetry) button('Retrieve','Retry transfer',transferRetry);
      } finally {
        busy = false;
        page.inert = actions.inert = q('#batchReload').disabled = false;
        if (dialog.open) {
          if (error.textContent) error.focus();
          else if (!dialog.contains(document.activeElement)) q('#batchTitle').focus();
        }
      }
    }

    function prepareButton() {
      button('Prepare', 'Prepare review', () => q('#batchForm').requestSubmit());
    }

    function setup(existing) {
      const input = (key, label, example) => `<label>${label}<input name="${key}" required
        placeholder="${example}" spellcheck="false"></label>`;
      const values = existing ? JSON.parse(existing.files['plan.json']).resources : {};
      const initial = existing ? receiptTarget(existing) : {};
      const needsSetup = disconnected || (connected && readiness?.ready !== true);
      const hint = disconnected ? 'Choose a variant, then connect your Google Cloud project. Return here after checking readiness.' :
        'This session needs a successful readiness check. Open Settings to resolve failed checks and verify access.';
      render('Review one variant', `<form id="batchForm" autocomplete="off">
        <details><summary>Study identifier</summary><code>${esc(definition.definitionId)}</code></details>
        <label>Study variant<select name="variant"></select></label>
        <section id="batchScience"></section>
        ${connected ? `<h3>Connected target</h3><dl class="batchGrid">
          ${field('Paying project',target.project)}${field('Region',target.region)}${field('Bucket',target.bucket)}</dl>
          <dl class="batchFull">${field('Signed in as',mode.account)}${field('Worker',target.service_account)}${field('Image',target.image)}</dl>
          ${!needsSetup?'<button type="button" id="batchSettings">Change project</button>':''}` : ''}
        ${needsSetup ? `<p class="batchNotice">${hint}</p>` : `
          ${connected ? '' : `<h3>Deployment target</h3><p>Use the project that will pay for the job. Enter a bucket name without gs:// and the full image address ending in @sha256: followed by its digest. Never enter passwords, tokens or keys.</p>
          <div class="batchInputs">
          ${input('project','Project ID','example-study')}
          ${input('region','Region','us-central1')}
          ${input('bucket','Bucket name','example-results')}
          ${input('service_account','Service account email','worker@example-study.iam.gserviceaccount.com')}
          ${input('image','Container image pinned by digest','…pkg.dev/project/repository/image@sha256:…')}
          </div>`}
          <h3>Execution resources</h3>
          <div class="batchInputs">
            <label>Learner workers<input type="number" min="1" max="8" required name="workers" value="${esc(values?.allocation?.cpus ?? 1)}" aria-describedby="batchWorkerHelp"></label>
            <label>Task limit (seconds)<input name="wall_time_limit_seconds" type="number" required min="1" max="1209600" value="${esc(values?.wall_time_limit_seconds ?? 900)}" aria-describedby="batchDurationHelp"></label>
          </div>
          <p id="batchWorkerHelp"></p>
          <p id="batchDurationHelp">The limit includes training, validation, held-out evaluation, reporting and upload. Use elapsed time from a comparable run. The default 900 seconds may be too short. Maximum 14 days.</p>
          <details><summary>Estimates and free space</summary>
            <p>Supply measured estimates if available. The free-space reserve protects the worker during execution.</p>
            <div class="batchInputs">
              <label>Estimated elapsed seconds<input type="number" min="1" name="estimated_wall_seconds" value="${esc(values?.estimated_wall_seconds ?? '')}"></label>
              <label>Estimated output bytes<input type="number" min="0" name="estimated_output_bytes" value="${esc(values?.estimated_output_bytes ?? '')}"></label>
              <label>Minimum free bytes<input type="number" min="0" name="minimum_free_bytes" placeholder="67108864" value="${esc(values?.minimum_free_bytes ?? '')}"></label>
            </div>
          </details>
          <p>Preparation saves a review in this workspace without uploading anything. Check resources and gross spending before confirming.</p>`}
        </form>`);
      const form = q('#batchForm'), select = form.elements.variant;
      definition.variants.forEach((v,i) => select.add(new Option(v.label || 'Variant ' + (i+1), String(i+1))));
      select.value = String(selectedVariant);
      select.onchange = () => {
        selectedVariant = Number(select.value);
        const config = definition.variants[select.selectedIndex].config;
        q('#batchScience').innerHTML = '<strong>'+esc(slot(selectedVariant))+' · '+
          esc(config.algorithm.name.toUpperCase())+' · '+esc(config.environment.scenario)+'</strong>'+science(config);
        if (!needsSetup) {
          const max = Math.min(8,config.training.policy_seeds.length);
          form.elements.workers.max = String(max);
          q('#batchWorkerHelp').textContent = 'Up to '+max+' concurrent learner'+(max===1?'':'s')+
            ' for this variant. Workers share one CPU machine. Each learner keeps its episode order.';
        }
      };
      select.onchange();
      if (needsSetup) {
        form.onsubmit = event => event.preventDefault();
        button('Setup', disconnected ? 'Set up Cloud' : 'Check readiness',openSettings);
        return;
      }
      if (!connected && existing) for (const key of targetFields) form.elements[key].value = initial[key];
      form.onsubmit = event => {
        event.preventDefault();
        run('Preparing review…', async () => {
          if (!valid()) throw Error('The study changed. Review the draft again.');
          const {variant,...fields} = Object.fromEntries(new FormData(form));
          const destination = connected ? target : Object.fromEntries(targetFields.map(key=>[key,fields[key].trim()]));
          const resources = {};
          for (const key of ['workers','wall_time_limit_seconds','estimated_wall_seconds','estimated_output_bytes','minimum_free_bytes']) {
            if (!fields[key]) continue;
            const value = Number(fields[key]);
            if (!Number.isSafeInteger(value)) throw Error('Enter whole numbers within the supported resource range.');
            resources[key] = value;
          }
          const payload = {definition,variant:Number(variant),target:destination};
          if (connected || resources.workers!==1 || resources.wall_time_limit_seconds!==900 ||
              Object.keys(resources).length>2) payload.resources = resources;
          const receipt = await post('prepare',payload);
          const r = receipt.review;
          if (!valid() || r.definition_id !== definition.definitionId || r.variant !== Number(variant))
            throw Error('Study or variant mismatch.');
          if (!sameTarget(receiptTarget(r),destination) || (connected && r.account_sha256 !== mode.account_sha256))
            throw Error('The saved account or destination differs from the selected deployment target.');
          const plan = JSON.parse(r.files['plan.json']);
          if (connected && (plan.target!=='batch' || !sameData(plan.resolved,definition.variants[Number(variant)-1].config) ||
              plan.workers!==resources.workers || r.job.taskGroups[0].taskSpec.maxRunDuration!==resources.wall_time_limit_seconds+'s' ||
              r.job.taskGroups[0].taskSpec.computeResource.cpuMilli!==resources.workers*1000))
            throw Error('The saved experiment, duration or worker allocation differs. Review the selected variant again.');
          if (payload.resources && Object.entries(resources).some(([key,value]) =>
            (key==='workers' ? (plan.resources?.allocation?.cpus ?? plan.workers) : plan.resources?.[key]) !== value))
            throw Error('The saved resources differ from your request. Review the inputs again.');
          if (dialog.open) detail(receipt);
        });
      };
      prepareButton();
    }

    function jobLabel({review:r,state}) {
      return r.project + ' · variant ' + r.variant + ' · ' + status(state) + ' · ' + r.job_id.slice(0,10);
    }

    function history() {
      transferRetry = null;
      run('Reading workspace…', async () => {
        const {jobs, unreadable} = await post('list', {});
        if (!dialog.open) return;
        const warning = unreadable ? '<p role="alert">Some saved reviews could not be read. Check the workspace before preparing another job.</p>' : '';
        if (!jobs.length) {
          render('Batch history', warning || '<p>No saved Batch jobs. Open a study in Review &amp; jobs to prepare one variant.</p>');
          if (disconnected) button('Setup','Set up Cloud',openSettings);
          return;
        }
        render('Batch history', warning + '<label>Saved job<select id="batchJobs"></select></label><section id="batchCurrent"></section>');
        const select = q('#batchJobs');
        jobs.forEach(job => select.add(new Option(jobLabel(job), job.review.job_id)));
        if (preferredJob) select.value=preferredJob;
        select.onchange = async () => {
          await run('Reading saved attempt…', () => load(select.value));
          if (dialog.open && !error.textContent) select.focus();
        };
        if (!select.value) {
          q('#batchCurrent').textContent='The selected receipt is unavailable. Choose another saved job or check this workspace.';
          return;
        }
        await load(select.value);
      });
    }

    async function load(jobId) {
      transferRetry = null;
      preferredJob = jobId;
      actions.replaceChildren();
      q('#batchCurrent').replaceChildren();
      const {attempts} = await post('history', {jobId});
      const receipt = await post('current', {jobId});
      if (receipt.review.job_id !== jobId) throw Error('Saved job mismatch.');
      if (dialog.open) detail(receipt, attempts);
    }
    q('#batchReload').onclick = history;

    function detail(receipt, attempts = []) {
      const {review:r, review_sha256:digest, state, budget} = receipt;
      transferRetry = null;
      preferredJob = r.job_id;
      const matched = !connected || (sameTarget(receiptTarget(r),target) &&
        (!r.account_sha256 || r.account_sha256 === mode.account_sha256));
      const canContact = interactive && matched;
      const bound = !connected || (r.account_sha256 === mode.account_sha256 && readiness?.ready === true);
      const canPrepare = canContact && bound;
      const plan = JSON.parse(r.files['plan.json']);
      const config = plan.resolved;
      const limits = plan.resources;
      const workload = limits?.workload;
      const retrieval = workload?.retrieval;
      const guarded = Number.isSafeInteger(limits?.minimum_free_bytes) && limits.minimum_free_bytes >= 0;
      const canReconcile = state === 'PREPARED' && budget?.can_reconcile_locally === true;
      const measure = (value,unit) => typeof value === 'number' && Number.isFinite(value) && value >= 0
        ? value.toLocaleString() + ' ' + unit : 'Unknown';
      const spec = r.job.taskGroups[0].taskSpec, policy = r.job.allocationPolicy;
      const active = ['RUNNING','QUEUED','SCHEDULED'].includes(state);
      const pending = ['SUBMISSION_UNKNOWN','CANCEL_REQUESTED','CANCELLATION_IN_PROGRESS',
        'CANCEL_FAILED','CANCEL_UNCERTAIN'].includes(state);
      const generation=receipt.archive_generation;
      const knownGeneration=typeof generation==='string' && /^[1-9][0-9]{0,19}$/.test(generation);
      const verified = (generation==null || knownGeneration) && state === 'SUCCEEDED' && receipt.local_verified === true &&
        /^artifacts-[a-f0-9]{32}\.tar\.gz$/.test(receipt.archive) && /^[a-f0-9]{64}$/.test(receipt.archive_sha256);
      const interrupted = state==='STAGING' && receipt.staging_interrupted===true;
      const retryable = interrupted || ['FAILED','CANCELLED'].includes(state);
      const spendingBlocked = !budgetKnown(budget) || !budget.enabled ||
        (state === 'PREPARED' && !canSubmit(budget)) || (retryable && !positive(budget.remaining));
      const guidance = {
        PREPARED:canReconcile ? 'An interrupted reservation can be released locally. Reopen this receipt after reconciliation before seeking approval again.' :
          !interactive ? 'Review saved locally. Nothing has been uploaded.' :
          spendingBlocked || !guarded ? 'Submission blocked. Check the spending and storage details below.' :
          'Review the exact inputs before confirming. No upload has started.',
        STAGING:interrupted ? 'Upload interrupted. The reservation stays in place. Inspect staged files before reviewing a new attempt. A retry requires separate approval.' : 'Staging may still be in progress. Reopen history to check for a new status. If the uploader stopped, keep this receipt and its reservation. Inspect the staged files before any new attempt.',
        SUBMISSION_UNKNOWN:'Submission outcome unknown. Refresh this attempt to reconcile it. Do not resubmit.',
        CANCEL_UNCERTAIN:'Cancellation outcome unknown. Refresh before acting again.',
        CANCEL_FAILED:'Cancellation failed. Refresh to check whether the job is still active.',
        CANCEL_REQUESTED:'Cancellation requested. Refresh to confirm the final state.',
        CANCELLATION_IN_PROGRESS:'Cancellation is pending. Refresh to confirm the final state.',
        FAILED:'Check the failed attempt before preparing a replacement.',
        CANCELLED:'Cancellation confirmed. A new attempt starts from the beginning.',
        SUCCEEDED:verified ? 'Verified locally. Import only evidence from a source you trust.' :
          'Scheduler finished. Retrieve the archive to verify the results locally.'
      };
      const resources = `<dl class="batchGrid">${field('Project',r.project)}${field('Region',r.region)}${field('Bucket',r.bucket)}
          ${field('Machine',policy.instances[0].policy.machineType)}
          ${field('Task resources',spec.computeResource.cpuMilli/1000+' CPU · '+spec.computeResource.memoryMib+' MiB')}
          ${field('Task limit',spec.maxRunDuration)}
          ${field('Learner workers',limits?.allocation?.cpus ?? plan.workers)}</dl>
        <dl class="batchFull">${field('Service account',policy.serviceAccount.email)}
          ${field('Image',spec.runnables[0].container.imageUri)}</dl>
        <details class="batchResources" open><summary>Runtime and storage review</summary>
          ${guarded ? `<dl class="batchGrid">
            ${field('Estimated elapsed time',measure(limits.estimated_wall_seconds,'s'))}
            ${field('Estimated output',measure(limits.estimated_output_bytes,'B'))}
            ${field('Minimum free space',measure(limits.minimum_free_bytes,'B'))}
            ${field('Job storage ceiling',measure(limits.max_job_storage_bytes,'B'))}</dl>
            ${workload ? `<h4>Workload and retrieval limits</h4>
              <dl class="batchGrid">
                ${field('Learners',workload.learners)}
                ${field('Saves per learner',workload.saved_checkpoints_per_learner)}
                ${field('Validation scores',workload.validation_pairs)}
                ${field('Reused final scores',workload.reused_final_pairs)}
                ${field('Additional validation runs',workload.additional_validation_pairs)}
                ${field('Held-out runs',workload.evaluation_episodes)}
                ${field('Simulated traffic time',measure(workload.total_simulated_seconds,'s'))}
                ${field('Estimated scratch',measure(workload.estimated_scratch_bytes,'B'))}
                ${workload.staged_scratch_bytes!=null?field('With staging copy',measure(workload.staged_scratch_bytes,'B')):''}
                ${workload.metadata_sensitivity_bytes!=null?field('Metadata at 2,500 B per record',measure(workload.metadata_sensitivity_bytes,'B')):''}
                ${workload.replay_files?field('Replay files',workload.replay_files):''}
                ${workload.training_calls!=null?field('Training calls',workload.training_calls):''}
                ${field('Max download',measure(retrieval?.max_download_bytes,'B'))}
                ${field('Max expanded',measure(retrieval?.max_expanded_bytes,'B'))}
                ${field('Max members',retrieval?.max_members)}
                ${field('Max parsed metadata',measure(retrieval?.max_metadata_bytes,'B'))}
              </dl>
              <p>Traffic time is simulated. Estimate elapsed time separately. Check free space for the archive and expanded results before transfer.</p>` : ''}
            ${[...new Set([...(limits.warnings??[]),...(workload?.warnings??[])])].map(w => '<p>'+esc(w)+'</p>').join('')}` :
            '<p>This legacy receipt has no reviewed runtime storage guard. Use a newly prepared review for future work.</p>'}
        </details>`;
      const identity = `<div class="batchPlan">
        <strong>${esc(r.project)} · ${esc(r.region)}</strong>
        <span>${esc(slot(r.variant))}</span>
        <span>${esc(config.algorithm.name.toUpperCase())} · ${esc(config.environment.scenario)}</span>
        ${connected ? '<span>Signed in as '+esc(mode.account)+'</span>' : ''}
        <span>Attempt · Batch job ID <code>${esc(r.attempt)}</code></span></div>`;
      const content = `
        <div class="job-row"><h3>Saved deployment</h3>
          <b class="batchState" data-warning="${pending || state==='FAILED' || state==='STAGING'}">Saved status · ${esc(status(state))}</b></div>
        ${identity}
        ${connected && !matched ? '<p class="batchRisk">This receipt belongs to a different deployment target. Connect its original project and worker in Settings.</p>' : ''}
        ${connected && matched && !bound && (state==='PREPARED'||retryable) ?
          '<p class="batchRisk">Check readiness and prepare a fresh review under the account that will submit this job.</p>':''}
        ${state!=='PREPARED'?`<dl class="batchFull">${field('Last provider observation',receipt.provider_observed_at ?
          receipt.provider_state+' · '+receipt.provider_observed_at : 'None recorded')}
          ${field('Updated',receipt.updated)}</dl>`:''}
        ${canContact && connected && state!=='PREPARED' && /^jr-[a-f0-9]{32}$/.test(r.attempt) ?
          `<p><a id="batchLogs" href="https://console.cloud.google.com/logs/query?project=${encodeURIComponent(r.project)}" rel="noreferrer noopener" target="_blank">View logs</a> · Opens Google Cloud Logs Explorer. Use the Batch job ID above to locate the attempt.</p>` : ''}
        <p class="batchNotice">${esc(!interactive && !verified && state !== 'PREPARED' ? 'Saved state only. Reopen history to see updates recorded in this workspace.' : guidance[state] || (active ?
          'Closing this window leaves the job running. Refresh to check progress.' : 'Actions unavailable for this state.'))}</p>
        ${canContact && connected && state === 'SUCCEEDED' && !verified ?
          '<section id="batchTransfer"><h3>Verified transfer</h3><p>Find archives for this attempt in its approved bucket. Listing and downloading objects may incur charges even with spending off. No training job will be started.</p><div id="batchCandidates"></div></section>':''}
        ${canContact && !connected && state === 'SUCCEEDED' && !verified ? `<label>Archive basename from the attempt log
          <input id="batchArchive" aria-describedby="batchArchiveHelp" autocomplete="off" spellcheck="false" placeholder="artifacts-…tar.gz" value="${esc(receipt.archive || '')}"></label>
          <small id="batchArchiveHelp">Use artifacts- followed by 32 lowercase hexadecimal digits and .tar.gz. Omit the folder. Retrieving results may incur transfer charges even when cloud spending is off.</small>` : ''}
        ${verified ? '<code class="job-path">'+esc(receipt.archive)+'<br>Storage generation · '+(knownGeneration?esc(generation):'Unknown (not recorded)')+'<br>Size · '+measure(receipt.archive_size,'B')+'<br>SHA-256 '+esc(receipt.archive_sha256)+'</code>' : ''}
        ${spending(budget,state === 'PREPARED')}
        ${retryable && budget?.enabled && !positive(budget.remaining) ? '<p class="batchRisk">Retry blocked. No verified allowance remains for this investigation.</p>' : ''}
        ${!disconnected && (spendingBlocked || !matched || !bound) && window.Workbench?.settings ? '<button id="batchSettings" type="button">Open cloud settings</button>' : ''}
        ${resources}
        ${science(config)}
        <dl class="batchFull">${field('Review SHA-256',digest)}</dl>
        <details><summary>Study and attempt history</summary>
          <dl class="batchFull">${field('Study',r.definition_id)}${field('Workspace job',r.job_id)}
          ${field('Predecessor',r.predecessor ?? 'First attempt')}${field('Receipt updated',receipt.updated)}</dl>
          ${attempts.map(a=>'<p>'+esc(a.review.attempt)+' · '+esc(status(a.state))+'</p>').join('')}</details>
        <details><summary>Reviewed YAML and deployment files</summary>
          ${Object.entries({...r.files,'job.json':JSON.stringify(r.job,null,2)}).map(([name,text]) =>
            '<h4>'+esc(name)+'</h4><pre tabindex="0">'+esc(text)+'</pre>').join('')}</details>`;
      if (q('#batchCurrent')) {
        const selected = q('#batchJobs').selectedOptions[0];
        selected.textContent = jobLabel(receipt);
        q('#batchCurrent').innerHTML = content;
        actions.replaceChildren();
        error.textContent = '';
        notice.textContent = '';
        dialog.scrollTop = page.parentElement.scrollTop = 0;
      } else render('Batch review', content);

      function findArchives() {
        transferRetry = null;
        run('Looking for archives in the approved attempt…',async () => {
          const result = await post('archives',{jobId:r.job_id,attemptId:r.attempt});
          if (!dialog.open) return;
          const rows = result.archives;
          if (!Array.isArray(rows) || rows.some(item =>
              !/^artifacts-[a-f0-9]{32}\.tar\.gz$/.test(item?.archive) ||
              typeof item?.generation!=='string' || !/^[1-9][0-9]{0,19}$/.test(item.generation) ||
              !Number.isSafeInteger(item.size) || item.size < 0) ||
              new Set(rows.map(item=>item.archive)).size!==rows.length)
            throw Error('Archive listing is invalid or ambiguous. Check object names and access.');
          notice.textContent = '';
          const host = q('#batchCandidates');
          actions.replaceChildren();
          button('Find','Find archive',findArchives,false);
          if (!rows.length) {
            host.textContent = 'No archive found yet. Check upload logs and storage access, then search again.';
            return;
          }
          host.innerHTML = `<label>Archive<select id="batchArchive" aria-describedby="batchSelection"></select></label>
            <div id="batchSelection" aria-live="polite"></div>`;
          const select = q('#batchArchive');
          if (rows.length>1) select.add(new Option('Choose one of '+rows.length+' archives',''));
          for (const item of rows) select.add(new Option(item.archive,item.archive));
          const chosen = () => rows.find(item=>item.archive===select.value);
          const eligible = item => !!item && item.size>0 &&
            item.size <= (retrieval?.max_download_bytes ?? 1000000000) &&
            (!receipt.archive || receipt.archive===item.archive) &&
            (!generation || generation===item.generation);
          const download = () => {
            const item = chosen();
            if (!eligible(item)) return;
            transferRetry = download;
            execute('retrieve',{archive:item.archive,generation:item.generation},item.size);
          };
          button('Retrieve','Retrieve and verify',download);
          select.onchange = () => {
            const item = chosen();
            q('#batchRetrieve').disabled = !eligible(item);
            q('#batchSelection').innerHTML = !item ? '<p>Select a file after checking its name against this attempt.</p>' :
              `<dl class="batchFull">${field('File',item.archive)}${field('Object generation',item.generation)}
              ${field('Transfer size',measure(item.size,'B'))}</dl>
              <p class="batchRisk">${eligible(item) ?
                'Retrieving authorizes this download. Network and storage charges may apply. Verification checks the archive before you decide whether to trust it.' :
                'This object has an invalid size, exceeds the transfer limit or differs from the recorded archive. Keep the remote job and verify its files in storage.'}</p>`;
          };
          select.onchange();
          q('#batchTransfer').scrollIntoView({block:'start'});
        });
      }

      function execute(action, extra = {}, expectedSize) {
        run(action==='retrieve' ? 'Downloading and verifying this generation…' : 'Checking attempt…', async () => {
          if (['submit','reconcile','retry','retrieve','cancel','open'].includes(action)) {
            const latest = await post('current', {jobId:r.job_id});
            if (latest.state !== state || latest.review_sha256 !== digest ||
                !sameData(latest.review,r))
              throw Error('The reviewed attempt has changed. No action sent.');
            if (action === 'open' && (latest.local_verified !== true || latest.archive !== receipt.archive ||
                latest.archive_sha256 !== receipt.archive_sha256 || latest.archive_size !== receipt.archive_size ||
                (latest.archive_generation??null) !== (receipt.archive_generation??null)))
              throw Error('The verified archive changed. Check the local files before importing.');
            if (action === 'retrieve' && connected && latest.archive) {
              if (latest.archive!==extra.archive || latest.archive_generation!==extra.generation) {
                transferRetry = null;
                throw Error('The approved archive changed. Reopen history and find the saved generation again.');
              }
              // Another tab (or a request with a lost reply) already completed this transfer.
              if (latest.local_verified===true) {
                if (dialog.open) detail(latest,attempts);
                return;
              }
            }
            if (action === 'submit' && (!canSubmit(latest.budget) ||
                ['currency','estimated','assumptions','limit','committed','remaining','approval','revision']
                  .some(key=>latest.budget[key]!==budget[key]))) {
              // Remove stale consent and show only the newly checked allowance.
              const section = q('#batchCurrent') || page;
              section.innerHTML = `<h3>Spending review expired</h3>${identity}${spending(latest.budget,true)}`;
              dialog.scrollTop = page.parentElement.scrollTop = 0;
              const changed = knownRevision(latest.budget) && latest.budget.revision !== budget.revision;
              throw Error(changed ?
                'Saved settings changed from revision '+budget.revision+' to '+latest.budget.revision+'. No submission sent.' :
                'Spending settings, estimate or commitments changed. No submission sent.');
            }
            if (action === 'reconcile' && latest.budget?.can_reconcile_locally !== true)
              throw Error('The receipt no longer permits local reconciliation.');
            if (action === 'retry' && ((interrupted && latest.staging_interrupted!==true) || latest.budget?.enabled !== true || !positive(latest.budget.remaining) ||
                latest.budget.revision!==budget.revision || latest.budget.remaining!==budget.remaining))
              throw Error('A new review requires enabled spending and remaining verified allowance.');
          }
          const result = await post(action, {jobId:r.job_id, attemptId:r.attempt, ...extra});
          if (!dialog.open) return;
          if (action === 'open') {
            if (!Array.isArray(result.indices) || !result.indices.length ||
                result.indices.some(i => !Number.isSafeInteger(i) || i < 0))
              throw Error('No readable experiments were imported.');
            if (window.Workbench?.cloudReceipt) Workbench.cloudReceipt(r.job_id,r.attempt,result.indices);
            else window.history.replaceState(null,'','/#library');
            location.reload();
            return;
          }
          if (result.review.job_id !== r.job_id || (action === 'retry' ?
              result.review.predecessor !== r.attempt || result.review.attempt === r.attempt :
              result.review.attempt !== r.attempt || result.review_sha256 !== digest || !sameData(result.review,r)))
            throw Error('Unexpected attempt returned.');
          if (action==='retrieve' && connected && (!result.local_verified || result.archive!==extra.archive ||
              result.archive_generation!==extra.generation || result.archive_size!==expectedSize || !/^[a-f0-9]{64}$/.test(result.archive_sha256)))
            throw Error('Downloaded evidence does not match the selected archive. Check the generation and try again.');
          const prior = attempts.filter(a => a.review.attempt !== r.attempt);
          if (result.review.attempt !== r.attempt) prior.push(receipt);
          detail(result, [...prior, result]);
        });
      }
      function back() {
        detail(receipt,attempts);
        q('#batchTitle').focus();
      }
      function editEstimate() {
        actions.replaceChildren();
        const section = q('#batchCurrent') || page;
        section.innerHTML = `<h3>Estimate gross cost · Variant ${esc(r.variant)}</h3>
          ${identity}
          <p>Save a local estimate for this attempt before credits. This never submits a job or grants approval.</p>
          <form id="batchQuote">
            <label>Gross cost (${esc(budget.currency)})
              <input id="batchAmount" inputmode="decimal" required autocomplete="off" placeholder="1.25"></label>
            <label>Pricing assumptions
              <textarea id="batchAssumptions" required maxlength="2000" rows="4"
                placeholder="Include rate source, runtime, storage, logs and data transfer."></textarea></label>
          </form>
          ${resources}
          <dl class="batchFull">${field('Attempt / Batch job ID',r.attempt)}</dl>`;
        dialog.scrollTop = page.parentElement.scrollTop = 0;
        const form = q('#batchQuote'), amount = q('#batchAmount'), assumptions = q('#batchAssumptions');
        amount.value = budget.estimated ?? '';
        assumptions.value = budget.assumptions ?? '';
        amount.oninput = () => amount.setCustomValidity(positive(amount.value) ? '' :
          'Enter a positive amount with up to 12 whole digits and 6 decimal places. Use a decimal point.');
        assumptions.oninput = () => assumptions.setCustomValidity(assumptions.value.trim() ? '' : 'Describe your estimate.');
        form.onsubmit = e => {
          e.preventDefault();
          amount.oninput();
          assumptions.oninput();
          if (form.reportValidity()) execute('quote',{review_sha256:digest, currency:budget.currency,
            amount:amount.value, assumptions:assumptions.value.trim()});
        };
        button('Back','Back', back,false);
        button('SaveEstimate','Save estimate', () => form.requestSubmit());
        amount.focus();
      }
      function confirmLive(action) {
        const submit = action === 'submit';
        const section = q('#batchCurrent') || page;
        actions.replaceChildren();
        section.innerHTML = `<h3>${submit ? 'Submit a live job' : 'Cancel a live job'} · Variant ${esc(r.variant)}</h3>
          ${identity}
          <p class="batchRisk">${submit ?
            'This uploads the reviewed files and requests paid compute. Check your budget for compute, storage, logs and data transfer. The task timeout does not cap charges.' :
            'Cancellation can discard unfinished work. Charges can continue until the job stops and retained storage may still cost money.'}</p>
          ${submit ? spending(budget,true) : ''}
          ${resources}
          <dl class="batchFull">${field('Review SHA-256',digest)}${field('Attempt / Batch job ID',r.attempt)}</dl>
          <p class="batchNotice"><strong>${esc(r.project)} · ${esc(r.region)}</strong> · ${esc(spec.computeResource.cpuMilli/1000)} CPU · ${esc(spec.computeResource.memoryMib)} MiB · ${esc(spec.maxRunDuration)}
            ${submit?' · Gross estimate '+esc(budget.currency)+' '+esc(budget.estimated)+' before credits · Remaining allowance '+esc(budget.currency)+' '+esc(budget.remaining):''}</p>
          ${submit&&r.import_sha256?`<label class="batchConsent"><input type="checkbox" id="batchTransfer" autocomplete="off">
            I authorise uploading the imported network, routes, mappings and settings to ${esc(r.project)} in ${esc(r.region)} for this attempt.
            Original XML may contain private data. Junction SHA-256 <code>${esc(r.import_sha256)}</code></label>`:''}
          <label>Enter the exact attempt ID to ${submit ? 'submit' : 'cancel'}
            <input id="batchMatch" autocomplete="off" autocapitalize="none" spellcheck="false"></label>
          <label class="batchConsent"><input type="checkbox" id="batchCost" autocomplete="off">
            ${submit ? 'I have spending approval for this project, resource allocation and attempt.' :
              'I am authorized to cancel this attempt and understand the potential costs and loss of work.'}</label>`;
        dialog.scrollTop = page.parentElement.scrollTop = 0;
        const match = q('#batchMatch'), cost = q('#batchCost');
        section.querySelector('h3').tabIndex = -1;
        section.querySelector('h3').focus();
        const transfer=q('#batchTransfer');
        const ready = () => match.value === r.attempt && cost.checked && (!transfer||transfer.checked);
        button('Back','Back to review', back, false);
        const confirm = button('Confirm',submit ? 'Confirm and submit' : 'Confirm cancellation', () => {
          if (ready()) execute(action, submit ? {approved_sha256:budget.approval,
            ...(transfer?{transfer_sha256:r.import_sha256}:{})} : {});
        });
        confirm.disabled = true;
        const reason = document.createElement('small');
        reason.id = 'batchConsentHelp';
        reason.setAttribute('role','status');
        section.append(reason);
        match.setAttribute('aria-describedby',reason.id);
        if(transfer)transfer.onchange=()=>match.oninput();
        match.oninput = cost.onchange = () => {
          confirm.disabled = !ready();
          reason.textContent = match.value !== r.attempt ?
            (match.value ? 'The ID must match exactly, including the jr- prefix.' : 'Enter the attempt ID shown above.') :
            transfer&&!transfer.checked ? 'Check the transfer permission after reviewing the original files.' :
            cost.checked ? 'ID matched and approval recorded for this form.' : 'ID matched. Check the consent box to continue.';
        };
        match.oninput();
      }

      function confirmAction(action, text, label, extra) {
        actions.replaceChildren();
        notice.textContent = text + ' ' + r.attempt + ' · ' + r.project + ' · Variant ' + r.variant;
        button('Back','Back', back, false).focus();
        button('Confirm',label, () => execute(action,extra));
      }
      if (verified) {
        button('Open','Open verified results', () => confirmAction('open',
          'Do you trust this source? Import recorded evidence without loading models and reopen Results. Save any draft first. Attempt',
          'Trust and import'));
      }
      if (disconnected) {
        button('Setup','Set up Cloud',openSettings,!verified);
        return;
      }
      if (state==='PREPARED' && definition && !q('#batchCurrent') && valid())
        button('EditResources','Edit resources',()=>setup(r),false);
      if (state === 'PREPARED' && matched && bound && budgetKnown(budget)) {
        button('Estimate','Update estimate',editEstimate,!canSubmit(budget));
      }
      if (canReconcile && matched) {
        button('Reconcile','Reconcile local reservation…', () => confirmAction('reconcile',
          'Release this reservation only if the journal still confirms staging never started. This action uses the local journal and needs fresh approval before any submission. Attempt',
          'Confirm local reconciliation'),false);
      }
      if (!canContact) return;
      if (live && (!/^jr-[a-f0-9]{32}$/.test(r.attempt) || !/^[a-f0-9]{64}$/.test(digest) ||
          !/^[a-f0-9]{32}$/.test(r.job_id) || !r.project || !r.region || !r.bucket ||
          !policy.instances[0].policy.machineType || !policy.serviceAccount.email ||
          !spec.runnables[0].container.imageUri || !spec.computeResource.cpuMilli ||
          !spec.computeResource.memoryMib || !spec.maxRunDuration))
        throw Error('Incomplete Batch review. Live actions disabled.');
      if (state === 'PREPARED' && canPrepare && guarded && !canReconcile && canSubmit(budget)) {
        if (live) button('Submit','Review submission', () => confirmLive('submit'));
        else button('Submit','Simulate submission', () => confirmAction('submit',
          'Confirm this simulated submission. No spending is authorized. Attempt', 'Confirm submission',
          {approved_sha256:budget.approval}));
      }
      if (active || pending) {
        if (connected && (pending || q('#batchCurrent'))) button('Reconnect','Reconnect',() => execute('refresh'),pending);
        button('Refresh','Refresh status', () => execute('refresh'),!pending || !connected);
      }
      if (active && live) button('Cancel','Cancel job', () => confirmLive('cancel'), false);
      else if (active) button('Cancel','Cancel attempt', () => confirmAction('cancel',
        'Request cancellation of this attempt?', 'Confirm cancellation'), false);
      if (retryable && canPrepare && guarded && budgetKnown(budget) && budget.enabled && positive(budget.remaining)) {
        button('Retry','Review retry', () => confirmAction('retry',
          'Start a new review from scratch? A new attempt requires separate approval. Previous attempt',
          'Prepare new review'));
      }
      if (state === 'SUCCEEDED' && !verified) {
        if (connected) {
          button('Find','Find archive',findArchives);
          return;
        }
        const input = q('#batchArchive');
        const retrieve = button('Retrieve','Retrieve and verify', () => execute('retrieve',{archive:input.value}));
        input.oninput = () => {
          retrieve.disabled = !/^artifacts-[a-f0-9]{32}\.tar\.gz$/.test(input.value);
          input.setAttribute('aria-invalid',String(Boolean(input.value) && retrieve.disabled));
        };
        input.oninput();
      }
    }
    if (definition) setup();
    else history();
  }

  return {historyButton, reviewButton, invalidate, showAttempt};
})();
