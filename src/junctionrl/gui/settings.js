window.WorkspaceSettings=(()=>{
  let pendingSave=null,unsaved=null;
  async function request(action,body={},session){
    const headers={'Content-Type':'application/json'};
    if(session)headers['X-JunctionRL-Settings-Session']=session;
    const response=await fetch('/budget/'+action,{method:'POST',headers,body:JSON.stringify(body)});
    const data=await response.json();
    if(!response.ok)throw Error(data.error||'Could not check workspace settings.');
    if(typeof data.enabled!=='boolean'||!Number.isSafeInteger(data.revision)||
       !['EUR','GBP','USD'].includes(data.currency)||typeof data.limit!=='string'||
       !data.session||(session&&session!==data.session))throw Error('Workspace settings unavailable.');
    return data;
  }
  const targetFields=[
    ['project','Billing project ID','example-study'],
    ['region','Region','us-central1'],
    ['bucket','Bucket name','example-results'],
    ['service_account','Worker service account email','worker@example-study.iam.gserviceaccount.com'],
    ['image','Worker image pinned by digest','…pkg.dev/project/repository/image@sha256:…']
  ];
  const inputId=key=>'cs-'+(key==='service_account'?'worker':key);
  const connectionPanel=()=>`
    <section class="box cs-connection" aria-labelledby="cs-connection">
      <div class="cs-session-row">
        <h2 id="cs-connection" tabindex="-1">Google Cloud Batch</h2>
        <button id="cs-return" type="button" hidden></button>
      </div>
      <p id="cs-cloud-help">Connect for this Workbench session using the Google Cloud CLI account on this machine. Connecting never starts a job or changes your spending settings.</p>
      <details class="cs-worker-guide">
        <summary>Sign-in and worker setup</summary>
        <p>In a terminal, use <code>gcloud auth list</code> to check the active account. If needed, sign in with <code>gcloud auth login</code>. Never paste credentials here.</p>
        <p>Use a Linux x86-64 CPU worker built for this JunctionRL release. Building, storing and transferring an image can incur charges outside the Workbench allowance.</p>
        <a href="/guide#cloud" target="_blank" rel="noopener">Open worker setup in the guide ↗</a>
      </details>
      <fieldset id="cs-fields" hidden>
        <legend>Project and worker</legend>
        <p id="cs-pref-help">Use the project that will pay for the job. Connecting saves these target details in this workspace. The signed-in account stays in memory.</p>
        <div class="cs-target-grid">${targetFields.map(([key,label,example])=>`
          <label class="cs-field" for="${inputId(key)}">${label}
            <input id="${inputId(key)}" type="text" spellcheck="false" autocomplete="off" autocapitalize="none" required
              placeholder="${example}" aria-describedby="cs-cloud-feedback${key==='image'||key==='bucket'?' cs-'+key+'-hint':''}">
            ${key==='image'?'<small id="cs-image-hint">Use the full pkg.dev path ending in @sha256: and a 64-character digest.</small>':''}
            ${key==='bucket'?'<small id="cs-bucket-hint">Omit gs:// and any folder path.</small>':''}
          </label>`).join('')}</div>
      </fieldset>
      <dl class="cs-target-grid cs-definition" id="cs-target" hidden></dl>
      <div class="cs-session-row cs-actions">
        <strong role="status" id="cs-session">Checking local session…</strong>
        <button type="button" class="primary" id="cs-connect" hidden>Connect Google Cloud</button>
        <button type="button" class="primary" id="cs-readiness" hidden>Check readiness</button>
        <button type="button" id="cs-change" hidden>Change project</button>
        <button type="button" id="cs-disconnect" hidden>Disconnect</button>
        <button type="button" id="cs-reload" hidden>Check local session</button>
      </div>
      <p id="cs-cloud-feedback" tabindex="-1" role="status"></p>
      <p id="cs-connected-help" hidden>Checking readiness contacts Google Cloud. Changing project or disconnecting ends this connection for all tabs. Existing jobs may keep running and accruing charges.</p>
      <div id="cs-checks" hidden></div>
    </section>`;

  let pendingCloud;
  async function cloudRequest(action,body,session){
    const headers={'Content-Type':'application/json'};
    if(session)headers['X-JunctionRL-Settings-Session']=session;
    const response=await fetch('/cloud/'+action,{method:'POST',headers,body:JSON.stringify(body)});
    const data=await response.json();
    if(!response.ok)throw Error(data.error||'Cloud session could not be confirmed.');
    if(typeof data.session!=='string'||!data.session||typeof data.connected!=='boolean'||
       typeof data.forcedOffline!=='boolean'||(data.connected&&(data.forcedOffline||!data.account||
       !targetFields.every(([key])=>typeof data.target?.[key]==='string'&&data.target[key]))))
      throw Error('Cloud session changed. Check the local session before continuing.');
    return data;
  }

  function connection(root){
    const find=s=>root.querySelector(s);
    const session=find('#cs-session'),feedback=find('#cs-cloud-feedback'),fields=find('#cs-fields');
    const connect=find('#cs-connect'),check=find('#cs-readiness'),change=find('#cs-change');
    const disconnect=find('#cs-disconnect'),reload=find('#cs-reload'),back=find('#cs-return');
    const target=find('#cs-target'),checks=find('#cs-checks'),input=key=>find('#'+inputId(key));
    let current,busy=false;
    function describe(tag,message){
      const element=document.createElement(tag);
      element.textContent=message;
      return element;
    }
    function report(result){
      checks.replaceChildren();
      checks.hidden=!result;
      if(!result)return;
      const ready=result.ready===true;
      const labels={apis:'Required APIs',iam:'Permissions',runtime:'Worker compatibility',global_quota:'Global CPU quota',
        region:'Regional capacity',image:'Image digest',worker:'Worker identity',storage:'Storage access',credits:'Credits and charges'};
      const manual=result.checks.filter(row=>row.status!=='pass'&&!row.blocking);
      const title=describe('h3',!ready?'Resolve before submitting':manual.length?'Required checks passed · Review unknowns':'Required checks passed');
      const list=document.createElement('ul');
      checks.append(title,list);
      const rank=row=>row.status==='pass'?2:row.blocking?0:1;
      const ordered=[...result.checks].sort((a,b)=>rank(a)-rank(b));
      for(const row of ordered){
        const item=document.createElement('li');
        const name=labels[row.id]||String(row.id).replaceAll('_',' ');
        const status={pass:'Passed',fail:'Failed',unknown:'Unknown'}[row.status]||'Unknown';
        item.dataset.status=row.status;
        item.append(describe('strong',name.charAt(0).toUpperCase()+name.slice(1)+' · '+status+
          (row.status==='pass'?'':row.blocking?' · Blocks submission':' · Verify separately')),
          describe('p',row.message));
        if(row.status!=='pass'){
          if(row.remedy)item.append(describe('p',row.remedy));
          const link=targetFields.find(([key])=>key===row.field);
          if(link){
            const fix=describe('button','Disconnect to edit '+link[1].toLowerCase());
            fix.type='button';
            fix.dataset.remedy=row.field;
            fix.setAttribute('aria-label',fix.textContent+' for '+name);
            fix.onclick=()=>act('disconnect',{},row.field);
            item.append(fix);
          }else{
            const guide=describe('a','Open setup guidance ↗');
            guide.href='/guide#cloud';guide.target='_blank';guide.rel='noopener';
            item.append(guide);
          }
        }
        list.append(item);
      }
    }
    function render(data,action){
      current=data;
      const {connected,forcedOffline,account,target:saved,readiness}=data;
      connect.hidden=fields.hidden=forcedOffline||connected;
      check.hidden=change.hidden=disconnect.hidden=target.hidden=find('#cs-connected-help').hidden=!connected;
      reload.hidden=true;
      session.textContent=forcedOffline?'Offline preview only':connected?'Connected':'Disconnected';
      session.classList.toggle('cs-connected',connected);
      target.replaceChildren();
      if(connected){
        for(const [key,label] of [['account','Active account'],...targetFields]){
          const pair=document.createElement('div');
          const value=describe('dd',key==='account'?account:saved[key]);
          if(key==='account')value.id='cs-account';
          pair.append(describe('dt',label),value);target.append(pair);
        }
      }
      for(const [key] of targetFields){
        input(key).value=saved?.[key]||'';
        input(key).removeAttribute('aria-invalid');
      }
      report(connected&&readiness);
      feedback.textContent=forcedOffline?'This session is restricted to offline review. Choose Export deployment plan in Review, or open a normal Workbench session without --batch-preview to connect.':
        connected?(readiness?(readiness.ready?'Check any unknowns below. Review the estimate and spending allowance before each attempt.':'Review the checks below before submitting.'):
          'Check readiness before reviewing a new attempt. You can monitor or cancel existing jobs while spending is off.'):
        action==='disconnect'?'Disconnected. Running jobs and saved spending settings are unchanged.':'';
    }
    async function act(action,body={},edit){
      if(busy)return;
      busy=true;
      const active=document.activeElement;
      const buttons=[...root.querySelectorAll('.cs-connection button')];
      buttons.forEach(b=>b.disabled=true);
      fields.disabled=true;
      feedback.textContent={read:'Reading the local session…',connect:'Checking your active Google Cloud CLI account…',
        check:'Checking project and worker access. This may take a moment…',disconnect:'Disconnecting…'}[action];
      let next=feedback;
      try{
        if(action==='read'&&pendingCloud)await pendingCloud.catch(()=>{});
        if(!root.isConnected)return;
        const request=cloudRequest(action,body,action==='read'?undefined:current?.session);
        if(action!=='read')pendingCloud=request;
        const data=await request;
        if(!root.isConnected)return;
        render(data,action);
        next=edit?input(edit):action==='connect'?check:action==='disconnect'?connect:feedback;
      }catch(error){
        if(!root.isConnected)return;
        const reason=error instanceof TypeError?'Connection interrupted.':error.message;
        try{
          if(action==='read')throw error;
          const state=await cloudRequest('read',{});
          if(!root.isConnected)return;
          render(state,'read');
          feedback.textContent=reason+' Review the current session before continuing.';
          if(action==='connect'&&!state.connected&&!state.forcedOffline){
            for(const [key] of targetFields)input(key).value=body.target[key];
            const invalid=Object.entries({
              project:'project ID',region:'region',bucket:'bucket',service_account:'service account',image:'image digest'
            }).find(([,label])=>reason.includes('Invalid '+label));
            if(invalid){
              next=input(invalid[0]);
              next.setAttribute('aria-invalid','true');
              feedback.textContent=reason+'. Check the expected format, for example '+next.placeholder+'.';
            }
          }
        }catch{
          feedback.textContent=reason+' Check the local session before trying again.';
          reload.hidden=false;
          current=null;
          session.textContent='Session unconfirmed';
          session.classList.remove('cs-connected');
          fields.hidden=connect.hidden=check.hidden=change.hidden=disconnect.hidden=target.hidden=checks.hidden=true;
          find('#cs-connected-help').hidden=true;
        }
      }finally{
        if(action!=='read')pendingCloud=null;
        busy=false;
        fields.disabled=false;
        buttons.forEach(b=>b.disabled=false);
        if((action!=='read'||active===reload)&&root.isConnected&&(document.activeElement===active||document.activeElement===document.body))next.focus();
        if(action!=='read')window.Batch?.invalidate?.();
      }
    }
    connect.onclick=()=>{
      const values={};
      for(const [key,label] of targetFields){
        const el=input(key);
        values[key]=el.value.trim();
        if(!values[key]){
          feedback.textContent='Enter '+label.toLowerCase()+' to connect.';
          el.setAttribute('aria-invalid','true');
          el.focus();
          return;
        }
      }
      return act('connect',{target:values});
    };
    fields.oninput=event=>event.target.removeAttribute('aria-invalid');
    check.onclick=()=>act('check');
    change.onclick=()=>act('disconnect',{},'project');
    disconnect.onclick=()=>act('disconnect');
    reload.onclick=()=>act('read');
    if(window.Workbench.hasCloudReturn?.()){
      back.hidden=false;
      back.textContent=window.Workbench.cloudReturnLabel?.()||'Return to review';
      back.onclick=()=>window.Workbench.cloudReturn();
      find('#cs-connection').focus();
    }
    return act('read');
  }

  async function show(){
    const root=document.createElement('section');
    root.className='cloud-settings';
    $('#view').replaceChildren(root);
    root.innerHTML=`<h1>Settings</h1><p>Display changes apply immediately in this browser. Cloud spending changes apply to this workspace when you save.</p>
      <nav aria-label="Settings sections" class="cs-links">
        <button data-jump="cs-layout">Display</button><button data-jump="cs-resources">Local resources</button><button data-jump="cs-connection">Cloud</button><button data-jump="cs-cloud">Cloud spending</button>
      </nav>
      <div class="cs-local-grid">
        <section class="box cs-display" aria-labelledby="cs-layout"><h2 id="cs-layout">Display</h2>
          <label class="cs-display-option"><input type="checkbox" id="cs-compact"> Compact experiment rows</label>
          <label class="cs-display-option"><input type="checkbox" id="cs-keys"> Single-key shortcuts (/ for search, ? for help)</label>
          <label for="cs-rail">Sidebar width on wide screens <output id="cs-rail-width" for="cs-rail"></output></label>
          <input id="cs-rail" type="range" min="192" max="270" step="1">
          <p>Display preferences are saved in this browser.</p>
        </section>
        <section class="box" aria-labelledby="cs-resources"><h2 id="cs-resources">Local resources</h2>
          <dl class="cs-definition"><div><dt>Workers</dt><dd>Set the worker limit in Designer → Study. Each worker can train a separate learner. More workers do not split one learner across processes.</dd></div>
          <div><dt>Disk headroom</dt><dd>Checked on the job output and simulator temporary volumes. Set the free-space reserve before starting the server with <code>JUNCTIONRL_<wbr>LOCAL_<wbr>RESERVE_<wbr>BYTES</code>.</dd></div>
          <div><dt>Recording</dt><dd>Choose the recording profile, frequency and optional limit under Study. The limit applies to each learner’s recorded decisions. Models, logs and temporary files need additional space.</dd></div></dl>
          <button id="cs-studies" type="button">Open Studies →</button>
        </section>
      </div>
      ${connectionPanel()}
      <div class="cs-layout"><form class="box">
      <header><h2 id="cs-cloud">Cloud spending</h2><strong id="cs-saved">Checking…</strong></header>
      <fieldset disabled>
        <label class="cs-toggle"><input type="checkbox" role="switch" id="allowCloudSpending"
          aria-describedby="cs-impact">Allow cloud spending</label>
        <p id="cs-impact">Off blocks new cloud submissions and retries, including jobs funded by credits. Existing jobs may keep running and accruing charges.</p>
        <div id="cs-budget">
          <b>Maximum cloud spend per investigation</b>
          <div class="cs-amount">
            <label>Currency<select id="cs-currency"><option>EUR</option><option>GBP</option><option>USD</option></select></label>
            <label>Limit<input inputmode="decimal" id="cs-limit" maxlength="19" aria-describedby="cs-limit-help cs-feedback"></label>
          </div>
          <p id="cs-limit-help">You can save a limit while spending is off. Use up to six decimal places. Zero blocks submissions. This limit checks estimates. Actual charges can exceed it.</p>
        </div>
      </fieldset>
      <footer><button class="primary" disabled>Save changes</button><button type="button">Reload</button></footer>
      <p role="status" id="cs-feedback"></p></form>
      <aside class="box"><h3>Before a cloud run</h3>
        <p>Saving applies to Workbench, CLI and Python in this workspace. It never starts or approves a job.</p>
        <p>After checking readiness above, choose <strong>Review Google Batch</strong> in Designer. Compare the gross estimate before credits with the remaining allowance. Approve each attempt separately.</p>
        <h3>While spending is off</h3>
        <p>Local studies, offline previews and history remain available. Use a live session to monitor or cancel existing jobs.</p>
      </aside></div>`;
    const find=s=>root.querySelector(s);
    find('#cs-studies').onclick=()=>Workbench.studies();
    root.querySelectorAll('[data-jump]').forEach(b=>b.onclick=()=>{
      const heading=find('#'+b.dataset.jump);
      heading.tabIndex=-1;heading.focus({preventScroll:true});
      heading.scrollIntoView({block:'start'});
    });
    const layout=Workbench.layout();
    const keys=find('#cs-keys');
    keys.checked=Workbench.shortcuts();
    keys.onchange=()=>Workbench.shortcuts(keys.checked);
    const compact=find('#cs-compact'),rail=find('#cs-rail'),width=find('#cs-rail-width');
    compact.checked=layout.compact;
    rail.value=layout.width;
    width.value=layout.width+' px';
    const saveLayout=()=>{
      const applied=Workbench.layout(compact.checked,Number(rail.value));
      width.value=applied.width+' px';
    };
    compact.onchange=saveLayout;
    rail.oninput=saveLayout;
    const form=find('form'),fields=form.querySelector('fieldset'),save=form.querySelector('.primary'),reload=form.querySelector('[type=button]');
    const toggle=find('#allowCloudSpending'),currency=find('#cs-currency'),limit=find('#cs-limit');
    const status=find('#cs-feedback'),badge=find('#cs-saved');
    let saved;
    function render(data,message){
      saved=data;
      toggle.checked=data.enabled;
      currency.value=data.currency;
      limit.value=data.limit;
      fields.disabled=false;
      badge.textContent=data.enabled?'Saved · On':'Saved · Off';
      badge.classList.toggle('cs-on',data.enabled);
      const restore=unsaved;
      unsaved=null;
      if(restore?.revision===data.revision && restore.session===data.session){
        toggle.checked=restore.enabled;
        currency.value=restore.currency;
        limit.value=restore.limit;
        update();
        status.textContent='Restored unsaved changes in this tab. Save to apply or Reload to discard.';
      }else{
        update();
        status.textContent=restore?'The saved revision changed. Review the current workspace values before editing again.':message;
      }
    }
    function update(){
      limit.removeAttribute('aria-invalid');
      save.disabled=toggle.checked===saved.enabled&&currency.value===saved.currency&&limit.value===saved.limit;
      unsaved=save.disabled?null:{revision:saved.revision,session:saved.session,
        enabled:toggle.checked,currency:currency.value,limit:limit.value};
      status.textContent=save.disabled?'':'Unsaved changes in this tab. The saved setting still applies. Reload discards edits.';
    }
    function failed(error){
      badge.textContent='Check required';
      badge.classList.remove('cs-on');
      fields.disabled=save.disabled=true;
      const reason=error instanceof TypeError?'The workspace did not confirm the request.':error.message;
      status.textContent=/reload/i.test(reason)?reason:reason+' Select Reload to check the saved setting.';
    }
    async function readSettings(discard=false){
      if(discard)unsaved=null;
      fields.disabled=save.disabled=true;
      reload.setAttribute('aria-disabled','true');
      badge.textContent='Checking…';
      badge.classList.remove('cs-on');
      status.textContent=pendingSave?'Waiting for the pending save before reading the workspace…':'Checking the saved setting…';
      try{
        if(pendingSave)await pendingSave.catch(()=>{});
        if(!root.isConnected)return;
        const data=await request('read');
        if(root.isConnected)render(data,discard?'Saved settings loaded.':'');
      }catch(error){failed(error)}
      finally{reload.removeAttribute('aria-disabled')}
    }
    reload.onclick=()=>{if(!reload.hasAttribute('aria-disabled'))return readSettings(true)};
    form.oninput=update;
    form.onsubmit=async event=>{
      event.preventDefault();
      if(save.disabled||fields.disabled)return;
      const enabled=toggle.checked;
      let value=limit.value.trim();
      if(!/^(0|[1-9]\d{0,11})(\.\d{1,6})?$/.test(value)){
        if(!enabled&&saved.enabled){
          value=saved.limit;
          currency.value=saved.currency;
        }else{
          limit.setAttribute('aria-invalid','true');
          status.textContent='Enter a limit of zero or more, with up to six decimal places. For example, enter 5.25 without a currency symbol.';
          limit.focus();
          return;
        }
      }
      const fromForm=form.contains(document.activeElement);
      fields.disabled=save.disabled=reload.disabled=true;
      status.textContent='Saving…';
      try{
        pendingSave=request('save',{enabled,limit:value,currency:currency.value,
          revision:saved.revision},saved.session);
        const next=await pendingSave;
        unsaved=null;
        window.Batch?.invalidate?.();
        if(root.isConnected)render(next,'Saved. Reopen any pending reviews before approving a job.');
      }catch(error){failed(error)}
      finally{
        pendingSave=null;
        reload.disabled=false;
        if(fromForm&&root.isConnected&&document.activeElement===document.body){
          if(fields.disabled)reload.focus();
          else{status.tabIndex=-1;status.focus()}
        }
      }
    };
    await Promise.all([connection(root),readSettings()]);
  }
  return {show};
})();
