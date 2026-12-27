'use strict';
window.Planner=(()=>{
  const networkPath='algorithm.parameters.policy_kwargs.net_arch';
  function shapeLabel(shape){
    const stack=a=>a.length?a.join(' → '):'No hidden layers';
    if(shape==null)return 'Algorithm default';
    if(Array.isArray(shape)&&shape.every(Number.isInteger))return stack(shape);
    if(typeof shape==='object'&&(shape.pi||shape.vf)&&[shape.pi??[],shape.vf??[]].every(Array.isArray))
      return 'Actor '+stack(shape.pi??[])+' · Value '+stack(shape.vf??[]);
    return JSON.stringify(shape);
  }
  function networkLabel(network,config){
    return shapeLabel(network?.net_arch??at(config,networkPath));
  }
  function shapeKey(shape){
    if(shape==null)return null;
    return JSON.stringify(Array.isArray(shape)?[shape,shape]:[shape.pi??[],shape.vf??[]]);
  }
  function checkNetworkShapes(networks){
    const seen=new Set();
    for(const [i,n] of (networks??[]).entries()){
      const key=shapeKey(n?.net_arch);
      if(key===null)continue;
      if(seen.has(key))throw Object.assign(Error('Variant '+i+' repeats the effective widths of another variant or the baseline. Change or remove it.'),{path:'comparison.values'});
      seen.add(key);
    }
  }
  function networkSettings(n){
    const activation={relu:'ReLU',leaky_relu:'Leaky ReLU',tanh:'Tanh',silu:'SiLU',elu:'ELU',gelu:'GELU'}[n?.activation_fn];
    return [activation??'Activation unknown',
      n?.ortho_init!=null?'Orthogonal initialisation '+(n.ortho_init?'on':'off'):'',
      n?.recurrent?'LSTM · '+n.recurrent.layers+' × '+n.recurrent.hidden_size:'',
      n?.input_dim!=null?n.input_dim+' encoded inputs':'',
      n?.action_space?n.action_space.total_outputs+' action choices':''
    ].filter(Boolean).join(' · ');
  }
  function networkCount(n){
    return n?.exact&&Number.isSafeInteger(n.total_trainable_parameters)?
      num(n.total_trainable_parameters):'Unknown · '+(n?.reason||'Open Controller to check the network.');
  }
  function networkPlan(variants,networks){
    if(!networks?.length)return '';
    const repeated=networks.every(n=>networkSettings(n)===networkSettings(networks[0]));
    return `<section class="network-plan" aria-label="Network architecture">
      <h3>Network architecture</h3>
      ${repeated?`<p>${esc(networkSettings(networks[0]))}</p>`:''}
      <div class="network-grid">${variants.map(({label,config},i)=>{
        const n=networks[i];
        return `<div><b>${esc(label)}</b>
          <strong>${esc(networkLabel(n,config))}</strong>
          <span>${at(config,networkPath)==null?'Default widths':'Explicit widths'}</span>
          <span>Trainable parameters<b>${esc(networkCount(n))}</b></span>
          ${repeated?'':'<span>'+esc(networkSettings(n))+'</span>'}
        </div>`;
      }).join('')}</div>
      <p class="sub">Calculated per learner. Shared weights count once. Frozen target copies are excluded.${variants.length>1?' Identical learner seeds do not guarantee identical initial weights across shapes.':''}</p>
    </section>`;
  }
  function networkOptions(api){
    const {draft:d,config,caps}=api;
    const {values}=d.comparison;
    const capability=caps.architecture?.[config.algorithm.name];
    if(!capability||!window.NetworkEditor?.isEditable(caps,config.algorithm))
      return `<div class="d-callout" data-field="comparison.values" tabindex="-1">This imported network is read-only. Inspect the original settings or edit a copy outside Workbench.
        <button data-edit="algorithm.name">Inspect Controller</button>
        ${values.length?'<pre>'+esc(JSON.stringify(values,null,2))+'</pre>':''}</div>`;
    const text=a=>a.length?a.join(', '):'[]';
    const input=(i,a,branch='')=>`<label>Variant ${i+1} · ${branch==='pi'?'actor ':branch==='vf'?'value ':''}widths
      <input data-widths="${i}" data-branch="${branch}" aria-describedby="widthGuide" value="${esc(text(a))}"></label>`;
    return `<section id="networkChoices" data-field="comparison.values" tabindex="-1" aria-label="Network alternatives">
      <p class="d-field-hint" id="widthGuide">Enter hidden widths from input to output, separated by commas. Use [] for no hidden layers. Set activation and the baseline in Controller. All variants keep the same training schedule, traffic and learner seeds.</p>
      ${values.map((a,i)=>`<div class="network-choice">
        ${Array.isArray(a)?input(i,a):input(i,a.pi??[],'pi')+input(i,a.vf??[],'vf')}
        <button data-remove-shape="${i}" aria-label="Remove variant ${i+1}">Remove</button></div>`).join('')}
      <div class="d-actions">
        ${values.length<5?`<button id="addShape">Add shape</button>
          ${capability?.split?'<button id="addSplit">Add actor and value shape</button>':''}`:''}
        ${capability?.activations.includes('tanh')?'<button id="compareShapes" aria-expanded="false" aria-controls="shapeExample">Compare four shapes with Tanh</button>':''}
      </div>
      <div class="d-callout" id="shapeExample" hidden>
        <strong>Replace the baseline widths, activation and all alternatives?</strong>
        <p>Current widths · ${esc(shapeLabel(at(config,networkPath)))}. Current activation · ${esc(config.algorithm.parameters?.policy_kwargs?.activation_fn??'Provider default')}. ${values.length} alternatives.</p>
        <p>Use 32 → 32 as the baseline. Compare 64 → 64, 128 → 128 and 128 → 64 → 32. All four use Tanh. Other controller settings stay unchanged.</p>
        <div class="d-actions"><button id="confirmShapes" class="primary">Apply four shapes</button><button id="cancelShapes">Cancel</button></div>
      </div>
    </section>`;
  }
  function bindNetworkOptions(container,api,rerender){
    const box=container.querySelector('#networkChoices');
    if(!box)return;
    const add=split=>{
      const {values}=api.draft.comparison;
      api.change('comparison.values',[...values,split?{pi:[128,64],vf:[64,64]}:[128,64]]);
      rerender('[data-widths="'+values.length+'"]');
    };
    box.querySelector('#addShape')?.addEventListener('click',()=>add(false));
    box.querySelector('#addSplit')?.addEventListener('click',()=>add(true));
    box.querySelectorAll('[data-remove-shape]').forEach(button=>button.onclick=()=>{
      const {values}=api.draft.comparison;
      const i=Number(button.dataset.removeShape);
      api.change('comparison.values',values.filter((_,j)=>i!==j));
      rerender(values.length===1?'#addShape':'[data-widths="'+Math.min(i,values.length-2)+'"]');
    });
    box.querySelectorAll('[data-widths]').forEach(input=>input.oninput=()=>{
      const next=structuredClone(api.draft.comparison.values);
      const {widths:i,branch}=input.dataset;
      const widths=input.value.trim()==='[]'?[]:input.value.split(',').map(s=>/^\s*\d+\s*$/.test(s)&&Number.isSafeInteger(Number(s))?Number(s):s.trim());
      if(branch)next[i][branch]=widths;
      else next[i]=widths;
      input.setAttribute('aria-invalid',String(widths.some(n=>!Number.isSafeInteger(n)||n<1)));
      api.change('comparison.values',next);
      container.querySelector('#matrix').textContent='Checking network settings…';
    });
    const open=box.querySelector('#compareShapes');
    if(!open)return;
    const confirmation=box.querySelector('#shapeExample');
    const toggle=show=>{
      open.setAttribute('aria-expanded',String(show));
      confirmation.hidden=!show;
      (show?box.querySelector('#cancelShapes'):open).focus();
    };
    open.onclick=()=>toggle(confirmation.hidden);
    box.querySelector('#cancelShapes').onclick=()=>toggle(false);
    box.querySelector('#confirmShapes').onclick=()=>{
      const parameters=structuredClone(api.config.algorithm.parameters??{});
      parameters.policy_kwargs={...parameters.policy_kwargs,activation_fn:'tanh',net_arch:[32,32]};
      api.update({'algorithm.parameters':parameters,'comparison.values':[[64,64],[128,128],[128,64,32]]});
      rerender('#compareShapes');
    };
  }
  const factors={
    'environment.decision_s':'Decision interval (s)',
    'environment.duration_s':'Episode duration (s)',
    'training.episodes':'Training episodes',
    'environment.reward':'Reward',
    'environment.demand':'Demand',
    'algorithm.inputs':'Input encoding',
    [networkPath]:'Network architecture'
  };
  const num=n=>Number.isFinite(n)?n.toLocaleString('en-US'):'—';
  const value=v=>v===undefined?'Unset':typeof v==='object'?JSON.stringify(v):String(v);
  const at=(obj,path)=>path.split('.').reduce((o,k)=>o?.[k],obj)??({
    'environment.decision_s':3,'environment.reward':'queue_sum','environment.demand':'balanced','algorithm.inputs':'traffic_v1'
  })[path];
  const bytes=n=>n>=1e9?num(n/1e9)+' GB':n>=1e6?num(n/1e6)+' MB':num(n)+' B';
  const cell=(label,note)=>'<div><strong>'+esc(label)+'</strong><small>'+esc(note)+'</small></div>';
  const line=(label,amount)=>'<div class="d-line"><span>'+esc(label)+'</span><b>'+esc(amount)+'</b></div>';
  const referenceNames={fixed:'Fixed',queue:'Queue',webster:'Webster',
    detector_actuated:'Detector-actuated',max_pressure:'Max-pressure'};
  const inputName=id=>id==='traffic_v1'?'Scaled traffic and stage indicators (traffic_v1)':id==='raw'?'Raw observation (raw)':id;
  const rewardName=id=>id==='queue_sum'?'Negative accumulated queue (queue_sum)':id==='queue_squared'?'Negative accumulated squared queues (queue_squared)':id?.replaceAll('_',' ');
  const referenceName=id=>referenceNames[id]??id;
  const seedNames={
    'training.policy_seeds':'Learner seeds','training.traffic_seeds':'Training traffic',
    'validation.traffic_seeds':'Validation traffic','evaluation.traffic_seeds':'Held-out traffic'
  };
  const seedCounts={
    'training.policy_seeds':'learners','training.traffic_seeds':'repeat_every',
    'validation.traffic_seeds':'validation','evaluation.traffic_seeds':'evaluation'
  };
  const historyNames={final:'Final only',periodic:'Periodic',all:'Every saved checkpoint'};
  const seedMode=d=>d.seedPolicy?.mode??'explicit';
  const fixedRoutes=env=>env.imported?.review?.demand?.mode==='fixed';
  const fixedTraffic=d=>d.config.environment.demand==='tempe_observed'||fixedRoutes(d.config.environment);
  const repeatWarning='Training, validation and held-out evaluation repeat the same supplied schedule. Distinct seed IDs do not create independent traffic. Use generated demand to assess new traffic.';
  const importName=b=>b.name+' · '+String(b.sha256).slice(0,12);
  const trafficName=env=>fixedRoutes(env)?'Fixed schedule · repeated traffic':'Generated demand · seeded traffic';
  function importedSummary(env){
    const bundle=env.imported;
    if(!bundle)return '';
    const {review:r}=bundle;
    return `<div class="d-import-summary">
      <strong>${esc(bundle.name)} · ${trafficName(env)}</strong>
      <p>${fixedRoutes(env)?repeatWarning:'Traffic follows the reviewed approach volumes and turn fractions. All variants use the same ordered seeds.'}</p>
      ${fixedRoutes(env)&&r.demand.last_depart_s>=env.duration_s?'<p>Departures at or after the episode ends are excluded. Increase the episode duration in Scenario to include later vehicles.</p>':''}
      <details><summary>Review junction identity and control order</summary>
        <p>SHA-256 · <code>${esc(bundle.sha256)}</code></p>
        <p>Signal ${esc(r.tls)} · programme ${esc(r.program)}</p>
        <p>Incoming lane order · ${esc(r.lanes.join(' → '))}</p>
        <p>${r.stage_indices.map((index,action)=>'Action '+action+' → SUMO phase '+esc(r.stages[index].phase)).join(' · ')}</p>
        <p>Green ${num(r.timing.minimum_green_s)}–${num(r.timing.maximum_green_s)} s · fixed reference threshold ${num(r.fixed_green_s)} s (checked at decision boundaries) · amber ${num(r.timing.amber_s)} s · all red ${num(r.timing.all_red_s)} s</p>
      </details></div>`;
  }
  function reviewJSON(value){
    // The portable definition and YAML keep the original bytes. Keep the on-screen
    // copy compact even when a single source is repeated across six variants.
    return JSON.stringify(value,(key,v)=>key==='imported'&&v?.format==='junctionrl.sumo-junction'?
      {format:v.format,version:v.version,name:v.name,sha256:v.sha256,settings:v.settings,
        source:'Original XML and reviewed mapping included in the exported definition.'}:v,2);
  }
  function compactDiff(rows){
    return rows.map(row=>{
      if(!/(^|\.)environment\.imported($|\.)/.test(row.path))return row;
      const brief=v=>v==null?v:v.sha256&&v.name?importName(v):typeof v==='object'||/Xml$/.test(row.path)?'Included in junction bundle':v;
      return {...row,before:brief(row.before),after:brief(row.after)};
    });
  }
  const options=(labels,current)=>Object.entries(labels).map(([id,label])=>
    `<option value="${esc(id)}" ${id===current?'selected':''}>${esc(label)}</option>`).join('');
  const countLabel=(n,label)=>num(n)+' '+label+(n===1?'':'s');
  const sameOrder=(a,b)=>a.length===b.length&&a.every((value,i)=>value===b[i]);
  const numericValue=input=>Number.isFinite(input.valueAsNumber)?input.valueAsNumber:null;
  const write=(config,path,value)=>{
    const [group,key]=path.split('.');
    config[group][key]=value;
  };

  function seedFields(d,field){
    const mode=seedMode(d),fixed=fixedTraffic(d);
    const supplied=fixedRoutes(d.config.environment);
    const description=supplied?repeatWarning:fixed?'Traffic comes from fixed source windows. Training reuses eligible windows in order. Validation and held-out windows are separate.':
      mode==='explicit'?'This study preserves its saved seed order. Each variant uses the same training sequence. Validation and held-out traffic are separate.':
      mode==='repeat'?'Each learner cycles through the same set of training traffic in order. Validation and held-out traffic are separate.':
      'Traffic varies each requested episode. All variants face the same sequence, and shorter variants use its prefix. Validation and held-out traffic are separate.';
    const policy=d.seedPolicy??{};
    return `<section class="d-block box" aria-labelledby="d-seeds-title">
      <h2 id="d-seeds-title" tabindex="-1">Learners and traffic</h2><p class="sub" id="d-seeds-note">${description}</p>
      <div class="d-pair d-study-fields">
        <div><label for="plan-seedPolicy.mode">Training traffic</label>
          <select id="plan-seedPolicy.mode" data-field="seedPolicy.mode" aria-describedby="d-seeds-note" ${fixed?'disabled':''}>
            ${supplied?'<option>Fixed schedule · repeated traffic</option>':fixed?'<option>Fixed source windows</option>':options({automatic:'Vary traffic',repeat:'Repeat a fixed set',...(mode==='explicit'?{explicit:'Use exact seed order'}:{})},mode)}
          </select></div>
        ${mode==='repeat'&&!fixed?field('seedPolicy.repeat_every','Repeat every (episodes)',policy.repeat_every):''}
        ${mode!=='explicit'?[
          ['learners','Learner repeats','training.policy_seeds'],
          ['validation','Validation draws','validation.traffic_seeds'],
          ['evaluation','Held-out draws','evaluation.traffic_seeds']
        ].filter(([key])=>!fixed||key==='learners').map(([key,label,path])=>
          field('seedPolicy.'+key,label,policy[key]??at(d.config,path).length)).join(''):''}
      </div>
      <div id="d-seed-preview" aria-live="polite"></div>
      <details class="d-seed-advanced" id="seedAdvanced"><summary>Advanced seeds</summary>
        <p class="sub">${supplied?'Edit learner seeds for independent training repeats. Traffic seeds identify runs of the same schedule.':'Reuse a seed order with the same scenario and demand to reproduce the traffic assignment. Exact lists cycle if they are shorter than the requested run.'}</p>
        <div class="d-pair d-study-fields">
          <div><label for="seedAction">Edit method</label><select id="seedAction">
            ${options({position:'Change one seed by position',paste:'Paste an ordered list',range:'Generate a range',saved:'Reuse a saved draft’s order',keep:'Keep the resolved seed order'},'position')}</select></div>
          <div id="seedGroupField"><label for="seedGroup">Seed group</label><select id="seedGroup">${options(seedNames,'training.traffic_seeds')}</select></div>
        </div>
        <p id="seedOrder" class="sub" hidden></p>
        <div id="seedEditFields"></div>
        <div class="d-actions d-pad"><button type="button" id="previewSeeds">Preview seed changes</button>
          <button type="button" id="applySeeds" disabled>Apply seed changes</button></div>
        <div id="seedEditStatus" class="d-seed-status" role="status"></div>
      </details></section>`;
  }

  function updateSeeds(host,d,result){
    const variants=result?.variants;
    const desired=host.parentElement.querySelector('#seedGroup');
    showSeedOrder(host.parentElement.querySelector('#seedOrder'),desired.value,variants?.[0]?.config);
    if(result?.errors.length||!variants?.length){
      host.textContent='';
      return;
    }
    let html='';
    if(seedMode(d)==='repeat'&&!fixedTraffic(d)){
      html='<ul class="d-seed-cycles">'+variants.map(({label,config})=>{
        const size=config.training.traffic_seeds.length;
        const episodes=config.training.episodes;
        const whole=Math.floor(episodes/size),tail=episodes%size;
        return `<li>${variants.length>1?'<b>'+esc(label)+'</b> · ':''}${countLabel(size,'schedule')} · ${countLabel(whole,'full cycle')}${tail?' · '+countLabel(tail,'episode')+' from the start of the set':''}</li>`;
      }).join('')+'</ul>';
    }
    if(seedMode(d)==='explicit'||fixedTraffic(d)){
      const c=variants[0].config;
      html=`<p class="sub d-pad">${countLabel(c.training.policy_seeds.length,'learner')} · ${countLabel(c.validation.traffic_seeds.length,fixedRoutes(c.environment)?'validation run':'validation draw')} · ${countLabel(c.evaluation.traffic_seeds.length,fixedRoutes(c.environment)?'held-out run':'held-out draw')}</p>`;
    }
    if(host.innerHTML!==html)host.innerHTML=html;
  }

  function showSeedOrder(host,path,config){
    const values=config&&at(config,path);
    host.hidden=!values?.length||host.closest('details').querySelector('#seedGroupField').hidden;
    if(host.hidden)return;
    const shown=values.slice(0,10).map(num).join(', ');
    host.textContent=(values.length>10?'First 10 of '+num(values.length)+' seeds · ':'Current order · ')+shown;
  }

  function bindSeeds(container,api,rerender){
    const d=api.draft;
    const find=id=>container.querySelector('#'+id);
    const mode=container.querySelector('[data-field="seedPolicy.mode"]');
    mode.onchange=()=>{
      const {repeat_every,...counts}=d.seedPolicy??{};
      const next=mode.value==='repeat'?{
        ...counts,mode:'repeat',repeat_every:d.config.training.traffic_seeds.length
      }:{...counts,mode:'automatic'};
      api.change('seedPolicy',next);
      rerender('[data-field="seedPolicy.mode"]');
    };
    const action=find('seedAction'),group=find('seedGroup'),editor=find('seedEditFields');
    const preview=find('previewSeeds'),apply=find('applySeeds'),status=find('seedEditStatus');
    let request,staged,saved=[],listRevision=0;
    function clear(){
      request?.abort();
      staged=null;
      apply.disabled=true;
      preview.disabled=false;
      preview.removeAttribute('aria-busy');
      status.textContent='';
    }
    function numberField(id,label,min){
      return `<div><label for="${id}">${label}</label><input id="${id}" type="number" min="${min}" step="1"></div>`;
    }
    async function showEditor(){
      clear();
      const revision=++listRevision;
      find('seedGroupField').hidden=['saved','keep'].includes(action.value);
      showSeedOrder(find('seedOrder'),group.value,api.checked()?.variants[0]?.config);
      if(action.value==='saved'){
        editor.innerHTML='<p class="sub">Looking for saved drafts…</p>';
        preview.disabled=true;
        try{
          const studies=await api.savedSeedStudies();
          if(!editor.isConnected||revision!==listRevision)return;
          saved=studies;
          editor.innerHTML=saved.length?`<label for="seedSaved">Saved draft</label><select id="seedSaved">${options(Object.fromEntries(saved.map((draft,i)=>[i,draft.name+' · '+draft.scenario+' · revision '+draft.revision])),'0')}</select>`:
            '<p class="sub">Save a draft to reuse its ordered seeds here.</p>';
          preview.disabled=!saved.length;
        }catch{
          if(editor.isConnected&&revision===listRevision)editor.textContent='Could not read saved drafts. Choose the edit method again to retry.';
        }
      }else if(action.value==='keep'){
        editor.innerHTML='<p class="sub">Copy the resolved lists into an exact seed order for this draft.</p>';
      }else if(action.value==='paste'){
        editor.innerHTML='<label for="seedPaste">Ordered seeds</label><textarea id="seedPaste" rows="3" placeholder="11, 12, 13" aria-describedby="seedPasteHint"></textarea><p class="d-field-hint" id="seedPasteHint">Separate whole numbers with commas or whitespace.</p>';
      }else{
        editor.innerHTML='<div class="d-pair d-study-fields">'+(action.value==='range'?
          numberField('seedStart','First seed',0)+numberField('seedCount','Number of seeds',1):
          numberField('seedPosition','Position (starts at 1)',1)+numberField('seedReplacement','New seed',0))+'</div>';
      }
    }
    function integer(id,min,max=Number.MAX_SAFE_INTEGER){
      const field=find(id),n=numericValue(field);
      if(Number.isSafeInteger(n)&&n>=min&&n<=max)return n;
      field.focus();
      throw Error('Enter a whole number from '+num(min)+' to '+num(max)+' for '+field.labels[0].textContent.toLowerCase()+'.');
    }
    function proposed(original){
      if(action.value==='paste'){
        const list=find('seedPaste').value.trim().split(/[,\s]+/);
        const invalid=list.findIndex(text=>!/^\d+$/.test(text)||!Number.isSafeInteger(Number(text)));
        if(invalid!==-1){
          find('seedPaste').focus();
          throw Error('Enter a whole seed at position '+num(invalid+1)+'.');
        }
        return list.map(Number);
      }
      if(action.value==='range'){
        const start=integer('seedStart',0,2147483647);
        const count=integer('seedCount',1);
        if(count>128*1024)throw Error('This range exceeds the 256 KiB Workbench request limit. Choose a smaller range.');
        if(start+count-1>2147483647)throw Error('The last seed must be at most 2,147,483,647. Reduce the start or count.');
        return Array.from({length:count},(_,i)=>start+i);
      }
      const index=integer('seedPosition',1,original.length)-1;
      return original.with(index,integer('seedReplacement',0,2147483647));
    }
    function describe(before,after){
      return Object.entries(seedNames).map(([path,name])=>{
        const old=at(before,path),next=at(after,path),positions=[];
        let changed=0;
        for(let i=0;i<Math.max(old.length,next.length);i++){
          if(old[i]===next[i])continue;
          changed++;
          if(positions.length<8)positions.push('Position '+num(i+1)+' · '+num(old[i])+' → '+num(next[i]));
        }
        return changed?`<div><b>${esc(name)}</b> · ${num(old.length)} → ${num(next.length)} seeds
          <ul>${positions.map(text=>'<li>'+esc(text)+'</li>').join('')}${changed>positions.length?'<li>'+num(changed-positions.length)+' more changed positions</li>':''}</ul></div>`:'';
      }).join('');
    }
    async function resolve(draft,signal){
      const result=draft===d?api.checked():null;
      const checked=result??await api.checkSeeds(draft,signal);
      if(checked.errors.length)throw Error(checked.errors[0].message);
      return checked.variants[0].config;
    }
    preview.onclick=async()=>{
      clear();
      const controller=new AbortController(),revision=d.revision;
      request=controller;
      const live=()=>editor.isConnected&&!controller.signal.aborted&&d.revision===revision;
      preview.setAttribute('aria-busy','true');
      status.textContent='Checking the proposed seed order…';
      try{
        const current=seedMode(d)==='explicit'?d.config:await resolve(d,controller.signal);
        if(!live())return;
        const candidate=structuredClone(d);
        const reuse=action.value==='saved';
        const source=reuse?await resolve(await api.draftForSeeds(saved[Number(find('seedSaved').value)]),controller.signal):current;
        if(!live())return;
        const changeList=!reuse&&action.value!=='keep';
        const path=group.value;
        const repeats=seedMode(d)==='repeat'&&changeList;
        if(!repeats)for(const field of Object.keys(seedNames))write(candidate.config,field,[...at(source,field)]);
        if(changeList)write(candidate.config,path,proposed(at(current,path)));
        candidate.seedPolicy=repeats?{...d.seedPolicy,[seedCounts[path]]:at(candidate.config,path).length}:{mode:'explicit'};
        const checked=await api.checkSeeds(candidate,controller.signal);
        if(!live())return;
        if(checked.errors.length){
          const issue=checked.errors[0];
          const detail=action.value==='position'?seedNames[path]+' position '+find('seedPosition').value+' · ':'';
          throw Error(detail+(seedNames[issue.path]?seedNames[issue.path]+' · ':'')+issue.message);
        }
        const exact=checked.variants[0].config;
        if(changeList&&!sameOrder(at(candidate.config,path),at(exact,path))||
           repeats&&Object.keys(seedNames).some(field=>field!==path&&!sameOrder(at(current,field),at(exact,field))))
          throw Error('The proposed values conflict with the resolved seed order. Choose values outside the other traffic splits.');
        const difference=describe(current,exact);
        if(!difference&&seedMode(d)===candidate.seedPolicy.mode){
          status.textContent='The ordered seed lists match. There are no changes to apply.';
          return;
        }
        staged={revision,changes:{seedPolicy:candidate.seedPolicy,
          ...Object.fromEntries((repeats?[path]:Object.keys(seedNames)).map(field=>[field,at(exact,field)]))}};
        status.innerHTML=(difference||'<p>The ordered seed lists match.</p>')+'<p>'+
          (repeats?'The training set keeps repeating in this order.':'The draft will use exact seed lists.')+'</p>';
        apply.disabled=false;
      }catch(error){
        if(live())status.textContent=error.message;
      }finally{
        if(editor.isConnected&&request===controller)preview.removeAttribute('aria-busy');
        if(!live()&&request===controller&&editor.isConnected)status.textContent='The draft changed. Preview the seed changes again.';
      }
    };
    apply.onclick=()=>{
      if(!staged||d.revision!==staged.revision){
        clear();status.textContent='The draft changed. Preview the seed changes again.';
        return;
      }
      api.applySeeds(staged.changes);
      rerender('#previewSeeds');
      find('seedEditStatus').textContent='Seed changes applied. Use Undo to restore the previous order.';
    };
    group.onchange=()=>{
      clear();
      showSeedOrder(find('seedOrder'),group.value,api.checked()?.variants[0]?.config);
    };
    editor.oninput=clear;
    action.onchange=showEditor;
    showEditor();
  }
  const dropoutFields={lane_id:'Incoming queue lane',seed:'Fault seed',start_s:'Window start (s)',
    end_s:'Window end (s)',duration_s:'Dropout duration (s)'};
  const dropoutHelp={
    lane_id:'The SUMO ID of the lane whose queue reading will be set to zero during the fault.',
    seed:'Chooses a repeatable start time inside the window. Keep it the same when comparing controllers.',
    start_s:'Earliest time the fault can begin, in seconds from the start of the episode.',
    end_s:'Latest time the fault can end, in seconds from the start of the episode.',
    duration_s:'How long the faulty reading lasts. It must fit inside the window.'
  };
  function evaluationFields(api){
    const catalogue=api.caps.evaluationControls;
    if(!catalogue)return '';
    const {evaluation,environment}=api.config;
    if(environment.imported)return `<section class="d-block box" data-field="evaluation.reference_controllers" tabindex="-1">
      <h2>Held-out evaluation</h2>
      <p>Fixed and Queue use the reviewed junction and green timings. Additional reference controllers and detector dropout are unavailable for imported junctions.</p>
      ${fixedRoutes(environment)?'<p class="sub">These evaluations repeat the supplied traffic schedule.</p>':''}
      ${evaluation.detector_dropout||evaluation.reference_controllers?'<button type="button" id="clearImportedReferences">Remove unsupported evaluation options</button>':''}
    </section>`;
    const selected=evaluation.reference_controllers??{};
    const preset=catalogue.benchmark?.config;
    const sameBenchmark=preset?.environment.scenario===environment.scenario;
    const defaults=sameBenchmark?preset.evaluation.reference_controllers??{}:{};
    const references=Object.entries(catalogue.referenceControllers??{}).map(([id,info])=>{
      const available=Object.hasOwn(selected,id)||Object.hasOwn(defaults,id)||info.defaults||api.restoreEvaluation('reference:'+id);
      return `<label><input type="checkbox" data-reference="${esc(id)}" data-field="evaluation.reference_controllers.${esc(id)}" ${Object.hasOwn(selected,id)?'checked':''}
        ${available?'':'disabled'}> ${esc(info.label??referenceName(id))}
        <small>${esc(available?info.description:'Select the benchmark preset for its reviewed geometry and settings.')}</small></label>`;
    }).join('');
    const fault=evaluation.detector_dropout;
    const lanes=api.caps.scenarios[environment.scenario]?.incoming_lanes;
    const controls=fault?`<div class="d-pair">${Object.entries(dropoutFields).map(([key,label])=>
      `<div><label for="dropout-${key}">${esc(label)}</label> ${help(dropoutHelp[key])}
        ${key==='lane_id'&&lanes?.length?`<select id="dropout-lane_id" data-dropout="lane_id" data-field="evaluation.detector_dropout.lane_id">
          <option value="">Choose a lane…</option>
          ${[...new Set([...lanes,...(fault.lane_id?[fault.lane_id]:[])])].map(lane=>`<option ${lane===fault.lane_id?'selected':''} value="${esc(lane)}">${esc(lane)}</option>`).join('')}</select>`:
        `<input id="dropout-${key}" data-dropout="${key}" data-field="evaluation.detector_dropout.${key}"
        ${key==='lane_id'?'type="text"':'type="number" step="1" min="'+(['duration_s','end_s'].includes(key)?1:0)+'"'}
        value="${esc(fault[key])}">`}</div>`).join('')}</div>`:'';
    return `<div class="d-block box"><h2>Held-out evaluation ${help('Tests the finished controller on traffic it did not train on. The clean run and the sensor fault run use the same saved controller and traffic.')}</h2>
      <fieldset class="d-evaluation-options" data-field="evaluation.reference_controllers" tabindex="-1">
        <legend>Reference controllers</legend><p class="sub">Fixed and Queue are included in every evaluation. Additional references require vehicle-only traffic, one-second decisions in every variant and a finite maximum green.</p>${references}
      </fieldset>
      <fieldset data-field="evaluation.detector_dropout" tabindex="-1"><legend>Observation stress test</legend>
        <label><input type="checkbox" id="detectorDropout" ${fault?'checked':''}> ${esc(catalogue.detectorDropout?.label??'Detector dropout')}</label>
        <p class="sub">${esc(catalogue.detectorDropout?.description??'Replay a seeded dropout of one incoming-lane queue observation, paired with a clean evaluation.')}</p>
        ${controls}${fault?'<p class="sub">Times start at zero. The window includes the start and excludes the end. The seed determines where the dropout begins inside the window. The affected queue observation receives 0.</p>':''}
      </fieldset><div id="d-evaluation-preview" aria-live="polite"></div></div>`;
  }
  function bindEvaluation(container,api,rerender){
    const catalogue=api.caps.evaluationControls;
    if(!catalogue)return;
    if(api.config.environment.imported){
      const clear=container.querySelector('#clearImportedReferences');
      if(clear)clear.onclick=()=>{
        api.update({'evaluation.detector_dropout':undefined,'evaluation.reference_controllers':undefined});
        rerender('[data-field="evaluation.reference_controllers"]');
      };
      return;
    }
    for(const input of container.querySelectorAll('[data-reference]')){
      const id=input.dataset.reference;
      input.onchange=()=>{
        const current=api.config.evaluation.reference_controllers??{};
        const next={...current};
        if(input.checked){
          const preset=catalogue.benchmark?.config;
          const defaults=preset?.environment.scenario===api.config.environment.scenario?
            preset.evaluation.reference_controllers?.[id]:undefined;
          next[id]=api.restoreEvaluation('reference:'+id)??defaults??catalogue.referenceControllers[id].defaults;
        }else{
          api.keepEvaluation('reference:'+id,current[id]);
          delete next[id];
        }
        api.change('evaluation.reference_controllers',Object.keys(next).length?next:undefined);
      };
    }
    const toggle=container.querySelector('#detectorDropout');
    toggle.onchange=()=>{
      const previous=api.config.evaluation.detector_dropout;
      if(previous)api.keepEvaluation('dropout',previous);
      const preset=catalogue.benchmark?.config;
      const settings=preset?.environment.scenario===api.config.environment.scenario?preset.evaluation.detector_dropout:undefined;
      const end=api.config.environment.duration_s;
      api.change('evaluation.detector_dropout',toggle.checked?api.restoreEvaluation('dropout')??settings??{
        lane_id:'',seed:1,start_s:0,end_s:end,duration_s:Math.min(end,api.config.environment.decision_s??3),fallback:0
      }:undefined);
      rerender('#detectorDropout');
    };
    for(const input of container.querySelectorAll('[data-dropout]')){
      input.oninput=()=>api.change(input.dataset.field,input.type!=='number'?input.value:
        Number.isFinite(input.valueAsNumber)?input.valueAsNumber:null);
    }
  }
  function fields(container,api){
    const d=api.draft, config=d.config, training=config.training, rec=training.recording;
    const field=(path,label,raw,desc='',min=1)=>{
      return `<div><label for="plan-${path}">${esc(label)}</label>
        ${desc?`<p class="d-field-hint" id="hint-${path}">${esc(desc)}</p>`:''}
        <input id="plan-${path}" data-field="${path}" type="number" min="${min}" step="1"
        ${desc?`aria-describedby="hint-${path}"`:''}
        value="${esc(raw??'')}" ${path.endsWith('.byte_limit')?'placeholder="No explicit limit"':''}></div>`;
    };
    const benchmark=api.caps.evaluationControls?.benchmark?.config;
    const onBenchmark=config.environment.scenario===benchmark?.environment.scenario;
    const imported=config.environment.imported;
    const demandOptions=imported?[]:onBenchmark?['tempe_observed']:api.caps.demands.filter(v=>v!==benchmark?.environment.demand);
    const choices={'environment.reward':api.caps.rewards,'environment.demand':demandOptions,'algorithm.inputs':api.caps.inputs};
    const {path,values}=d.comparison,base=path?at(config,path):null;
    const alternatives=choices[path];
    const history=config.validation.history;
    container.innerHTML=`<nav class="d-jump" aria-label="Study settings">
      <button data-edit="comparison.path">Alternatives</button>
      <button data-edit="training.episodes">Training</button>
      <button data-edit="seedPolicy.mode">Learners and traffic</button>
      <button data-edit="validation.history.mode">Saves and validation</button>
      ${api.caps.evaluationControls?'<button data-edit="evaluation.reference_controllers">Evaluation</button>':''}
      <button data-edit="training.recording.profile">Recording</button>
      <button data-edit="workers">Workers</button>
    </nav><div class="d-block box">
      <div class="head"><h2>Compare one factor ${help('Try different values for one setting. The rest of the draft stays the same, including the traffic and learner seeds.')}</h2>
      <span class="tag" id="variantCount"></span></div>
      <p class="sub">Leave alternatives empty for a single study. Changing the setting clears its alternatives.</p>
      ${imported?`<p class="sub">The imported bundle fixes demand and signal timings. To change them, review and save a new junction.</p>
      ${path==='environment.reward'?'<p class="sub">Pedestrian and demand-normalised rewards require data unavailable for imported traffic.</p>':''}`:''}
      <div class="d-pair">
        <div><label for="factor">Setting to compare</label> ${help('Pick the one setting you want to change between runs.')}
          <select id="factor" data-field="comparison.path">${Object.entries(factors).filter(([k])=>!(onBenchmark||imported)||k!=='environment.demand'||k===path).map(([k,v])=>'<option value="'+k+'" '+(path===k?'selected':'')+'>'+v+'</option>').join('')}</select></div>
        <div><b>Baseline</b><div class="d-static">${esc(path===networkPath?shapeLabel(base):value(base))}</div></div>
      </div>
      ${path===networkPath?networkOptions(api):alternatives?`<fieldset class="d-options" data-field="comparison.values" tabindex="-1"><legend>Alternatives</legend>${[...new Set([...alternatives,...values])].filter(v=>v!==base||values.includes(v)).map(v=>`<label><input type="checkbox" value="${esc(v)}" ${values.includes(v)?'checked':''}> ${esc(v)}${v===base?' (now the baseline)':''}</label>`).join('')}</fieldset>`:
        `<div class="d-alt"><label for="alternatives">Alternative values for ${esc(factors[path]??'selected setting')}</label>
          <p class="d-field-hint" id="hint-alternatives">Enter up to five different whole numbers separated by commas. Each value adds a variant with the same seeds.</p>
          <input data-field="comparison.values" id="alternatives" aria-describedby="hint-alternatives" placeholder="${path==='environment.decision_s'?'e.g. 6, 12':'Enter values'}" value="${esc(values.join(', '))}"></div>`}
      <div id="matrix"></div>
      </div>
      <div class="d-block box"><h2>Training</h2><div class="d-pair d-study-fields">
        ${field('training.episodes','Episodes per learner',training.episodes,'The learner can finish slightly later to complete its current update group.')}
      </div></div>
      ${seedFields(d,field)}
      <section class="d-block box" aria-labelledby="d-cadence-title"><h2 id="d-cadence-title">Saves and validation</h2>
        <p class="sub">Saves keep models for recovery. Final validation, held-out evaluation and the report run for every history option.</p>
        <div class="d-pair d-study-fields">
          ${field('training.checkpoint_every_episodes','Save every (episodes)',training.checkpoint_every_episodes,'The current update group finishes before saving.')}
          <div><label for="historyMode">Validation history</label>
            <p class="d-field-hint" id="historyHelp">${history?.mode==='final'?'Skip intermediate scoring.':history?.mode==='periodic'?'Score the first save at or after each interval, plus the last model.':'Score each saved model on validation traffic.'}</p>
            <select id="historyMode" data-field="validation.history.mode" aria-describedby="historyHelp">${options(historyNames,history?.mode??'all')}</select>
          </div>
          ${history?.mode==='periodic'?field('validation.history.every_episodes','Validate every (episodes), plus the last',history.every_episodes,'Use a whole-number multiple of Save every.') : ''}
        </div>
        ${!history?'<p class="sub">This study uses its original every-save schedule.</p>':''}
        <div id="d-validation-preview"></div>
      </section>
      ${evaluationFields(api)}
      <div class="d-block box"><h2>Recording</h2>
      ${imported?'<p class="sub">Imported recordings do not support exact replay, counterfactual branching, observation projection or offline batch learning.</p>':''}
      <div class="d-pair d-study-fields">
        <div><label for="profile">Recording detail</label> ${help('Off skips decision recordings. Minimal saves actions and signals. Research adds measurements for the Inspector. Diagnostic saves more detail and takes more space.')}
          <select data-field="training.recording.profile" id="profile">${['off','minimal','research','diagnostic'].map(v=>'<option '+((rec?(rec.profile??'research'):'off')===v?'selected':'')+'>'+v+'</option>').join('')}</select></div>
        ${rec?field('training.recording.every_episodes','Record every (episodes)',rec.every_episodes??1,'Use 1 to record every episode, or 5 to record every fifth episode. Inspector needs the research profile and native observations.')+field('training.recording.byte_limit','Recording cap per learner (bytes)',rec.byte_limit,'Training stops before a recording exceeds this cap. Enter at least 65,536 bytes or leave blank for free-space protection only.',65536):''}
      </div></div>
      <div class="d-block box"><h2>Local execution</h2>
      <div class="d-pair d-study-fields">${field('workers','Worker limit',d.workers,'Maximum number of learners to run at once on this computer. Each variant finishes before the next starts. Start with 1 if memory is tight.')}
      <div><b>Deployment target</b><div class="d-static">Local CPU</div></div></div>
      <div class="d-actions d-pad"><button class="primary" id="studyNext">Review study →</button><span class="sub">Check the plan before launch. Proposals are optional.</span></div></div>`;
    container.querySelector('#studyNext').onclick=api.requestReview;
    const rerender=selector=>{
      const advanced=container.querySelector('#seedAdvanced').open;
      fields(container,api);
      container.querySelector('#seedAdvanced').open=advanced;
      container.querySelector(selector)?.focus({preventScroll:true});
    };
    bindNetworkOptions(container,api,rerender);
    bindSeeds(container,api,rerender);
    const checked=api.checked();
    updateSeeds(container.querySelector('#d-seed-preview'),d,checked);
    if(checked)refreshValidationPreview(container.querySelector('#d-validation-preview'),checked,api.validationPage);
    container.querySelector('#historyMode').onchange=event=>{
      const mode=event.target.value;
      api.change('validation.history',mode==='periodic'?{mode,every_episodes:training.checkpoint_every_episodes}:{mode});
      rerender('#historyMode');
    };
    container.querySelector('#factor').onchange=e=>{
      api.change('comparison',{path:e.target.value,values:[]});
      rerender('#factor');
    };
    const profile=container.querySelector('#profile');
    profile.onchange=()=>{
      const previous=config.training.recording;
      if(previous)api.keepRecording(previous);
      api.change('training.recording',profile.value==='off'?undefined:{every_episodes:1,
        ...(previous||api.getRecording()),profile:profile.value});
      rerender('#profile');
    };
    container.querySelectorAll('.d-options input').forEach(input=>input.onchange=()=>{
      api.change('comparison.values',[...container.querySelectorAll('.d-options input:checked')].map(el=>el.value));
    });
    container.querySelectorAll('input[data-field]:not([data-dropout],[data-reference])').forEach(input=>input.oninput=()=>{
      const key=input.dataset.field;
      const v=input.type==='number'?
        input.value===''&&key.endsWith('.byte_limit')&&!input.validity.badInput?undefined:
          Number.isFinite(input.valueAsNumber)?input.valueAsNumber:null:
        input.value.trim()===''?[]:input.value.split(',').map(s=>/^\s*-?\d+\s*$/.test(s)?Number(s):s.trim());
      api.change(key,v);
    });
    bindEvaluation(container,api,rerender);
  }
  function matrix(d,variants,summary,result={}){
    const timing=variants.length>1&&d.comparison.path==='environment.decision_s';
    const duration=n=>Number.isFinite(n)?num(n)+' s':'Unavailable';
    function clocks(i){
      if(!timing)return '';
      const discount=result.exposure?.[i]?.discount;
      const half=discount?.half_life_status==='infinite'?'No decay':discount?.half_life_status==='instant'?'Immediate':duration(discount?.half_life_s_at_full_hold);
      return '<td>'+half+'</td><td>'+duration(result.referenceControls?.[i]?.requestSeconds)+'</td>';
    }
    if(!summary)return '<p class="sub d-pad">Resolve the highlighted settings to calculate this comparison.</p>';
    const path=d.comparison.path;
    const peak=Math.max(...summary.rows.map(row=>row.steps));
    const showBars=variants.length>1&&summary.rows.every(row=>Number.isFinite(row.steps))&&new Set(summary.rows.map(row=>row.steps)).size>1;
    return `${path===networkPath?networkPlan(variants,result.networks):''}<div class="scroll" role="region" aria-label="Variant comparison" tabindex="0"><table class="results d-table d-wide"><thead><tr><th>Variant</th><th>${esc(factors[path])}</th><th>Decisions / ep.</th><th>Runs</th><th>Training (s)</th>${timing?'<th>Discount half-life</th><th>Reference interval</th>':''}</tr></thead>
    <tbody>${variants.map((v,i)=>{
      const r=summary.rows[i];
      return `<tr><td>${esc(v.label)}</td><td><span class="${i?'d-changed':''}">${esc(path===networkPath?networkLabel(result.networks?.[i],v.config):value(at(v.config,path)))}</span></td><td>${showBars?'<span class="d-meter" aria-hidden="true"><i style="width:'+100*r.steps/peak+'%"></i></span>':''}${num(r.steps)}</td><td>${num(r.runs)}</td><td>${num(r.seconds)}</td>${clocks(i)}</tr>`;
    }).join('')}</tbody></table></div>
    <p class="sub d-pad">Shared across variants · ${esc(d.config.environment.imported?importName(d.config.environment.imported):d.config.environment.scenario)} · ${esc(d.config.algorithm.name.toUpperCase())} · matched seeds${d.config.environment.imported?' · '+trafficName(d.config.environment):path==='environment.demand'?'':' · '+esc(value(d.config.environment.demand))+' demand'}</p>
    ${variants.length>1&&path==='environment.decision_s'?'<p class="d-callout">Shorter intervals give the learner more action requests in the same simulated time. Discount half-life is the simulated time until a future reward has half its weight, assuming full decision intervals. Reference controllers also receive requests at the interval shown. Timing constraints can delay a switch.</p>':''}`;
  }
  function status(result,{showErrors=true}={}){
    const count=result.errors.length;
    const issue=(row,kind)=>`<button type="button" class="d-issue ${kind}" data-fix="${esc(row.path)}">${esc(row.message)}<small>Go to setting ↗</small></button>`;
    return `<div class="d-state ${count?'d-bad':''}">${count?count+(count===1?' setting needs':' settings need')+' attention before running.':result.warnings.length?'Settings are valid. Review these notes.':'✓ Settings are valid'}</div>
      ${showErrors?result.errors.map(row=>issue(row,'')).join(''):''}
      ${result.warnings.map(row=>issue(row,'d-warn')).join('')}`;
  }
  function recording(s){
    if(s.uncappedRecording)return s.explicitRecordingBytes?'Uncapped and '+bytes(s.explicitRecordingBytes)+' in explicit limits':'Enabled · no explicit cap';
    return s.recordingBytes?bytes(s.recordingBytes)+' explicit limit':'Disabled';
  }
  function workload(s){
    if(!s)return '<p class="sub d-pad">Workload pending valid settings.</p>';
    const parts=[['Training',s.seconds],['Additional checkpoint scoring',s.validationSeconds],['Final validation',s.finalValidationSeconds],['Held-out learners',s.evaluationSeconds],['Held-out references',s.referenceSeconds]];
    const total=parts.every(([,n])=>Number.isFinite(n))?parts.reduce((a,p)=>a+p[1],0):null;
    return `<div class="d-totals">${cell(num(s.runs),s.runs===1?'Learner run':'Learner runs')}${cell(num(s.episodes),s.sharedExposure?'Completed episodes forecast':'Requested training episodes')}</div>
    <div class="d-large">${num(s.seconds)} s</div><small>Simulated training time</small>
    ${total?`<div class="d-stack" aria-hidden="true">${parts.map(([,v])=>'<i style="width:'+100*v/total+'%"></i>').join('')}</div>`:''}
    ${parts.map(([n,v],i)=>'<div class="d-line"><span><i class="dot d-color-'+i+'"></i>'+n+'</span><b>'+num(v)+' s</b></div>').join('')}
    ${line('Saved models',num(s.savedModels))}
    ${line('Scheduled validation scores',num(s.scheduledValidationEpisodes))}
    ${line('Final scores reused',num(s.reusedValidationEpisodes))}
    ${line('Total simulated',num(total)+' s')}
    <div class="foot">${line('Recording',recording(s))}${line('Total disk / wall time','Unknown')}</div>
    <p class="sub d-pad">Launch checks free space on output and temporary volumes. Recording limits exclude other outputs.</p>`;
  }
  function changes(rows){
    const diff=compactDiff(rows);
    return diff.length?`<div class="scroll"><table class="results d-table d-diff"><thead><tr><th>Setting</th><th>Before</th><th>After</th></tr></thead>
      <tbody>${diff.map(r=>'<tr><td>'+esc(r.path)+'</td><td>'+esc(value(r.before))+'</td><td><span class="d-changed">'+esc(value(r.after))+'</span></td></tr>').join('')}</tbody></table></div>`:'<p class="sub d-pad">The baseline matches the starting settings.</p>';
  }
  function portablePanel(d,result){
    const ready=!result.errors.length&&result.summary, variants=result.variants;
    const list=values=>{
      if(values.length<=12)return esc(values.join(', '));
      return '<details><summary>'+esc(values.slice(0,3).join(', '))+' … '+num(values.length)+' seeds</summary><div class="port-list">'+esc(values.join(', '))+'</div></details>';
    };
    return `<section class="box d-block port-panel" aria-labelledby="port-title">
      <div class="head"><h2 id="port-title">Portable study ${help('The ID follows the validated configurations, ordered seeds and package version. It excludes draft names, source locations and workers. Check a definition on another machine before restoring it.')}</h2>
        <span class="tag" id="definitionId">${ready?'Checking ID…':'Resolve settings'}</span></div>
      ${ready?`<p class="sub">${variants.length>1?'Identical ordered seeds across '+variants.length+' variants':'Explicit seeds · Order preserved'}</p>
      <dl class="port-shared">${Portable.fields.map(([path,label])=>`<div><dt>${esc(label)}</dt><dd>${list(Portable.at(variants[0].config,path))}</dd></div>`).join('')}</dl>
      <div class="scroll" tabindex="0" role="region" aria-label="Seed lists by variant">
        <table id="seedMatrix" class="results d-table"><thead><tr><th scope="col">Seed group</th>${variants.map(v=>'<th scope="col">'+esc(v.label)+'</th>').join('')}</tr></thead>
        <tbody>${Portable.fields.map(([path,label])=>'<tr><th scope="row">'+label+'</th>'+variants.map(v=>'<td>'+list(Portable.at(v.config,path))+'</td>').join('')+'</tr>').join('')}</tbody></table>
      </div>`:''}
      <div class="port-pref"><b>Execution preferences</b> <span>Worker limit ${esc(d.workers)} · Local CPU</span></div>
      <p class="sub d-pad">Export definition creates <b>junctionrl-definition.json</b> for Home → Import definition. It includes validated settings and ordered seeds. Opening it creates a separate draft with one worker. It does not start training.</p>
      ${d.config.environment.imported?'<p class="sub">This definition contains the original network and any supplied routes. Check that you have permission before sharing the file.</p>':''}
      ${definitionImport(true)}
    </section>`;
  }
  function definitionImport(canExport=false){
    return `<div class="d-actions d-pad">${canExport?'<button id="exportDefinition" disabled>Export definition</button>':''}<button id="checkDefinition">Check definition file</button></div>
      ${canExport?'<p id="definitionExportStatus" role="status"></p>':''}
      <p id="definitionStatus" role="status"></p>
      <button id="restoreDefinition" hidden>Open as new draft</button>`;
  }

  function displayReward(env,name){
    return env?.interval_reward?'Time-linked '+env.interval_reward.objective:rewardName(name);
  }
  function reviewedControls(plan,i){
    const inputs=plan.observationControls?.[i],reward=plan.rewardControls?.[i],reference=plan.referenceControls?.[i];
    if(!inputs&&!reward&&!reference)return '';
    const profile=inputs?.profile, weighted=reward?.combination, timing=reference?.signalTiming;
    const words=value=>typeof value==='string'?value.replaceAll('_',' '):'Unavailable';
    const seconds=value=>Number.isFinite(value)?num(value)+' s':'Unavailable';
    const omitted=profile?.fields?['queues','stage','green_age','clearance_remaining','target_stage','remaining_time'].filter(name=>!profile.fields.includes(name)):[];
    const fields=profile?.fields?.map(name=>words(name)+' ('+words(profile.units?.[name])+')').join(' → ');
    const rows=[
      ...(inputs?[['Observation encoding',profile?'Custom '+inputs.encoding:inputName(inputs.encoding)]]:[]),
      ...(profile?[['Fields in order',fields],['Omitted fields',omitted.map(words).join(', ')||'None'],['History',num(profile.history)+' frames, '+words(profile.frameOrder)],
        ['Frame width',num(profile.frameWidth)],['Effective stacked width',num(profile.observationWidth)],
        ['Reset padding',words(profile.resetPadding)]]:[]),
      ...(reward?[['Reward',weighted?'Weighted combination':displayReward(plan.variants?.[i]?.config?.environment,reward.name)]]:[]),
      ...(reference?[['Fixed-reference green threshold',seconds(reference.fixedGreenSeconds)],
        ['Reference request interval',seconds(reference.requestSeconds)]]:[]),
      ...(timing?[['Minimum green',seconds(timing.minimum_green_s)],['Maximum green',
        timing.maximum_green_s===null?'No forced maximum':seconds(timing.maximum_green_s)],
        ['Amber',seconds(timing.amber_s)],['All red',seconds(timing.all_red_s)]]:[])
    ];
    return `<div class="d-reviewed-controls"><h3>Reviewed scientific settings</h3>
      <div class="d-pair">${rows.map(([label,value])=>line(label,value??'Unavailable')).join('')}</div>
      ${weighted?`<p class="sub">${esc(weighted.aggregation)} ${esc(weighted.scaling)}</p><ul>
        ${weighted.terms.map(term=>`<li><b>${esc(term.weight)} × ${esc(words(term.name))}</b> · ${esc(term.equation)}
          ${Object.keys(term.parameters??{}).length?' · '+esc(JSON.stringify(term.parameters)):''}</li>`).join('')}</ul>`:''}
      ${reference?.note?`<p class="sub">${esc(reference.note)}${reference.queueFallsBackToFixed?' The queue reference can fall back to the fixed reference.':''}</p>`:''}
      ${evaluationProtocol(reference)}</div>`;
  }

  const readable=key=>key.replace(/([a-z])([A-Z])/g,'$1 $2').replaceAll('_',' ');
  function inspectedSettings(settings){
    if(!settings||typeof settings!=='object')return '';
    return Object.entries(settings).map(([key,setting])=>{
      if(setting&&typeof setting==='object')
        return `<details class="d-evaluation-detail"><summary>${esc(readable(key))}</summary><pre tabindex="0">${esc(JSON.stringify(setting,null,2))}</pre></details>`;
      return line(readable(key),setting===null?'Unavailable':String(setting));
    }).join('');
  }
  function benchmarkSource(benchmark){
    const source=Object.values(benchmark).find(rows=>Array.isArray(rows)&&rows.length)?.[0];
    if(!source)return inspectedSettings(benchmark);
    const {source_url,source_revision,source_license,source_trace_count,...rest}=source;
    const hashes=Object.fromEntries(Object.entries(rest).filter(([key])=>key.endsWith('_sha256')));
    return `<div class="d-evaluation-source">
      ${line('Source',source_url)}${line('Pinned revision',source_revision)}${line('Licence',source_license)}
      ${line('Observed demand traces',source_trace_count)}
      <p class="sub">The windows come from one observed demand trace. Route seed labels identify windows in this recipe.</p>
      <ul>${Object.entries(benchmark).flatMap(([role,rows])=>rows.map(row=>`<li>${esc(role)} · route ${esc(row.route_seed)} ·
        ${esc(row.source_begin_s)}–${esc(row.source_end_s)} s in the source clock · ${esc(row.scheduled)} scheduled vehicles</li>`)).join('')}</ul>
      <details class="d-evaluation-detail"><summary>Source asset hashes</summary>${inspectedSettings(hashes)}</details></div>`;
  }
  function evaluationProtocol(protocol){
    if(!protocol)return '';
    const {evaluationReferences=protocol.reference_controllers,detectorDropout=protocol.detector_dropout,benchmark}=protocol;
    if(!evaluationReferences&&!detectorDropout&&!benchmark)return '';
    const references=evaluationReferences??{};
    const ids=[...new Set(['fixed','queue',...Object.keys(references)])];
    const condition=id=>!detectorDropout?'':['queue','max_pressure'].includes(id)?' · clean and dropout':' · clean only';
    return `<section class="d-evaluation-protocol"><h3>Evaluation protocol</h3>
      <p class="sub">${detectorDropout?'Clean and detector dropout use matched traffic draws and the same learner checkpoints.':'Clean held-out evaluation.'}</p>
      ${benchmark?`<details class="d-evaluation-detail" open><summary>Benchmark source and traffic coverage</summary>
        ${benchmarkSource(benchmark)}</details>`:''}
      <div class="d-evaluation-references">${ids.map(id=>{
        const name=esc(referenceName(id)+' reference'+condition(id));
        const settings=inspectedSettings(references[id]);
        return settings?`<details class="d-evaluation-detail"><summary>${name}</summary>${settings}</details>`:
          `<p class="d-evaluation-reference">${name}</p>`;
      }).join('')}</div>
      ${detectorDropout?`<details class="d-evaluation-detail" open><summary>Detector dropout settings</summary>
        <p class="sub">The affected observation is the incoming-lane halting count used by the learner, Queue and any selected Max-pressure reference. Fixed, Webster and Detector-actuated are evaluated in the clean condition.</p>
        <p class="sub">The window limits where the outage can fall. Each route has one outage lasting ${num(detectorDropout.duration_s)} s. Only requests at or after its start and strictly before its end receive the replacement reading.</p>
        ${protocol.detectorIntervals?.length?`<ul>${protocol.detectorIntervals.slice(0,20).map(row=>
          `<li>Route ${num(row.traffic_seed)} · outage starts at ${num(row.start_s)} s · restored at ${num(row.end_s)} s</li>`).join('')}</ul>
          ${protocol.detectorIntervals.length>20?'<p>Showing the first 20 routes.</p>':''}`:''}
        ${inspectedSettings(detectorDropout)}</details>`:''}</section>`;
  }
  function evaluationPreview(plan){
    if(plan.errors.length)return '<p class="sub">Resolve the highlighted settings to preview evaluation.</p>';
    if(!plan.referenceControls)return '<p class="sub">Effective evaluation preview unavailable.</p>';
    return plan.referenceControls.map((protocol,i)=>{
      const content=evaluationProtocol(protocol);
      return !content?'':plan.referenceControls.length===1?content:
        `<details class="d-evaluation-detail" ${i===0?'open':''}><summary>${esc(plan.variants[i].label)}</summary>${content}</details>`;
    }).join('');
  }

  function checkpointEpisodes(validation,index){
    const sample=validation.selected_checkpoint_episodes;
    if(!Array.isArray(sample))return '<p class="sub">Actual validation episodes are unavailable for this controller.</p>';
    const omitted=validation.omitted_selected_checkpoints_per_learner;
    const shown=sample.map(num);
    if(omitted)shown.splice(-1,0,'…');
    return `<p class="sub">Validation episodes · ${esc(shown.join(', '))} (includes final)</p>
      ${omitted?`<details class="d-checkpoint-list" id="validation-episodes-${index}" data-validation-pages="${index}">
        <summary>Show all ${num(validation.selected_checkpoints_per_learner)} validation episodes</summary>
        <p class="sub" role="status"></p><p class="d-checkpoint-episodes"></p><div class="d-actions">
        <button type="button" data-page-offset="previous" aria-disabled="true">Previous</button>
        <button type="button" data-page-offset="next" aria-disabled="true">Next</button></div></details>`:''}`;
  }

  function bindValidationPages(container,variants,read){
    for(const disclosure of container.querySelectorAll('[data-validation-pages]')){
      disclosure.validationConfig=variants[Number(disclosure.dataset.validationPages)].config;
      const status=disclosure.querySelector('[role="status"]');
      const episodes=disclosure.querySelector('.d-checkpoint-episodes');
      const previous=disclosure.querySelector('[data-page-offset="previous"]');
      const next=disclosure.querySelector('[data-page-offset="next"]');
      let page,pending=false;
      async function load(offset){
        if(pending)return;
        pending=true;
        status.textContent='Loading validation episodes…';
        previous.setAttribute('aria-disabled','true');
        next.setAttribute('aria-disabled','true');
        try{
          page=await read(disclosure.validationConfig,offset);
          if(!disclosure.isConnected)return;
          const end=page.offset+page.episodes.length;
          status.textContent='Episodes '+num(page.offset+1)+'–'+num(end)+' of '+num(page.total);
          episodes.textContent=page.episodes.map(num).join(', ');
        }catch(error){
          if(disclosure.isConnected)status.textContent=error.message+(page?' Try again.':' Close and reopen to retry.');
        }finally{
          pending=false;
          if(disclosure.isConnected){
            previous.setAttribute('aria-disabled',String(!page||page.offset===0));
            next.setAttribute('aria-disabled',String(!page||page.offset+page.episodes.length>=page.total));
          }
        }
      }
      previous.onclick=()=>{if(previous.getAttribute('aria-disabled')==='false')load(Math.max(0,page.offset-100))};
      next.onclick=()=>{if(next.getAttribute('aria-disabled')==='false')load(page.offset+page.episodes.length)};
      disclosure.ontoggle=()=>{if(disclosure.open&&!page)load(0)};
      if(disclosure.open)load(0);
    }
  }

  function validationPreview(result){
    if(result.errors.length)return '';
    if(!result.exposure)return '<p class="sub d-pad">The shared checkpoint schedule is unavailable.</p>';
    return `<div class="d-cadence-preview"><h3>Planned validation history</h3>${result.exposure.map((item,index)=>{
      const {checkpoints,validation}=item;
      const heading=result.exposure.length>1?`<h4>${esc(result.variants[index].label)}</h4>`:'';
      const mode=validation.history_mode;
      const history=(historyNames[mode]??'Validation')+(mode==='periodic'?' · every '+num(validation.history_every_episodes)+' episodes plus final':'');
      return `<div>${heading}<p><b>${esc(history)}</b> · ${countLabel(checkpoints.count_per_learner,'save')} · ${countLabel(validation.selected_checkpoints_per_learner,'scored checkpoint')} per learner</p>
        ${checkpointEpisodes(validation,index)}</div>`;
    }).join('')}</div>`;
  }

  const renderedSchedules=new WeakMap();
  function refreshValidationPreview(host,result,read){
    const markup=validationPreview(result);
    if(renderedSchedules.get(host)===markup){
      for(const item of host.querySelectorAll('[data-validation-pages]')){
        item.validationConfig=result.variants[Number(item.dataset.validationPages)].config;
      }
      return;
    }
    renderedSchedules.set(host,markup);
    const opened=new Set([...host.querySelectorAll('details[open]')].map(el=>el.id));
    const focused=host.contains(document.activeElement)?document.activeElement.closest('details')?.id:null;
    host.innerHTML=markup;
    for(const item of host.querySelectorAll('details'))item.open=opened.has(item.id);
    bindValidationPages(host,result.variants,read);
    if(focused)(document.getElementById(focused)?.querySelector('summary')??document.getElementById('historyMode'))?.focus({preventScroll:true});
  }

  function validationWork(result){
    const exposure=result.exposure;
    if(!exposure?.length)return '';
    const rows=exposure.map(({training,checkpoints,validation})=>{
      const learners=training.learners;
      const times=n=>Number.isFinite(n)?n*learners:null;
      return [times(checkpoints.count_per_learner),validation.retained_checkpoints.episodes,
        validation.reused_final?.episodes,validation.additional_simulations?.episodes,validation.total_with_retained_checkpoints.simulated_s];
    });
    const totals=rows[0].map((_,i)=>rows.every(row=>Number.isFinite(row[i]))?rows.reduce((sum,row)=>sum+row[i],0):null);
    const labels=['Variant','Saved models','Scheduled scores','Final scores reused','Additional simulations','Simulated validation (s)'];
    const cell=(amount,i)=>`<td data-label="${labels[i+1]}">${num(amount)}</td>`;
    return `<section class="box d-block" aria-labelledby="d-validation-work-title"><h2 id="d-validation-work-title">Saves and validation workload</h2>
      <p class="sub">${fixedRoutes(result.variants[0].config.environment)?'Each validation run uses the same supplied schedule.':'Each selected model is scored on every validation draw.'} The final score is reused in the history. Simulated validation time includes final scoring and additional checkpoint simulations.</p>
      <div class="scroll d-pad" tabindex="0" role="region" aria-label="Validation workload by variant"><table class="results d-table d-wide">
        <thead><tr>${labels.map(label=>`<th scope="col">${label}</th>`).join('')}</tr></thead><tbody>
        ${rows.map((row,i)=>`<tr><td data-label="Variant">${esc(result.variants[i].label)}</td>${row.map(cell).join('')}</tr>`).join('')}
        ${rows.length>1?`<tr><td data-label="Variant">Total</td>${totals.map(cell).join('')}</tr>`:''}
      </tbody></table></div>
      ${validationPreview(result)}
      <div class="d-actions d-pad"><button type="button" data-edit="training.checkpoint_every_episodes">Edit save interval</button>
        <button type="button" data-edit="validation.history.mode">Edit validation history</button></div>
    </section>`;
  }

  function exposureSummary(result){
    const {exposure,variants}=result;
    if(!Array.isArray(exposure)||!exposure.length)return '';
    const nullable=(value,unit='')=>Number.isFinite(value)?num(value)+unit:'Unavailable';
    return '<section class="box d-block"><h2>What the study will run</h2><p class="sub">Estimates for a fresh run. Resuming after an interruption can add work.</p>'+
      exposure.map((e,i)=>{
        const {episode,training,learning,checkpoints,validation,evaluation,reward,discount}=e;
        const end=checkpoints.boundaries?.at(-1);
        const half=discount.half_life_status==='infinite'?'No decay':discount.half_life_status==='instant'?'Immediate':nullable(discount.half_life_s_at_full_hold,' s');
        const fields=[
          ['Seconds per decision',nullable(episode.decision_s,' s')],['Final decision length',nullable(episode.final_hold_s,' s')],
          ['Decisions collected between updates',nullable(learning.rollout_decisions)],['Batch size (requested / used)',nullable(learning.configured_batch_size)+' / '+nullable(learning.effective_batch_size)],
          ['Decisions before training starts',nullable(learning.exploration_warmup_decisions)],['Times training is called',nullable(learning.training_calls_per_learner)],
          fixedRoutes(variants[i].config.environment)?['Arrival schedule per learner','Same supplied schedule every episode']:
            ['New / reused arrival schedules per learner',nullable(training.distinct_requested_traffic_seeds_per_learner)+' / '+nullable(training.repeated_requested_episodes_per_learner)],
          ['Extra decisions to finish training',nullable(training.overshoot_decisions_per_learner)],
          ['Checkpoint count per learner',nullable(checkpoints.count_per_learner)],
          ['Final save · episodes + partial decisions',end?num(end.completed_episodes)+' + '+num(end.partial_episode_decisions):'Unavailable'],
          ['Validation simulations · additional / final',nullable(validation.additional_simulations?.episodes)+' / '+nullable(validation.final.episodes)],
          ['Held-out · learners / references',nullable(evaluation.learned.episodes)+' / '+nullable(evaluation.total.episodes-evaluation.learned.episodes)],
          ['Reward units',reward.decision_reward_units?.replaceAll('_',' ')||'Unavailable'],
          ['Effective inputs',result.observationControls?.[i]?.profile?'Custom raw profile':inputName(variants[i]?.config.algorithm.inputs||'raw')],
          ['Gamma per full hold',nullable(discount.gamma_per_decision)],['Discount half-life',half]
        ];
        const checkpointsText=checkpoints.boundaries?.map(row=>num(row.completed_episodes)+' ep'+
          (row.partial_episode_decisions?' + '+num(row.partial_episode_decisions)+' decisions':'')).join(' · ');
        return `<details class="d-pad d-exposure" ${i===0?'open':''}><summary>${esc(variants[i]?.label||'Variant '+(i+1))} · ${esc(learning.zero_training_calls_possible?'No learner training calls':'Effective settings')}</summary>
          <div class="d-pair">${fields.map(([label,value])=>line(label,value)).join('')}</div>
          ${checkpointsText?`<p class="sub">Save boundaries · ${esc(checkpointsText)}${checkpoints.omitted_boundaries_per_learner?' · '+num(checkpoints.omitted_boundaries_per_learner)+' intermediate boundaries omitted from this preview':''}</p>`:''}
          <p class="sub">${esc(reward.decision_reward_aggregation||'Reward formula unavailable in preview.')}</p>${reviewedControls(result,i)}</details>`;
      }).join('')+'</section>';
  }
  function recap(d,config){
    const {environment:env,algorithm:algo,training,validation,evaluation}=config;
    const demand=typeof env.demand==='object'?'Custom demand':env.demand??'balanced';
    const reward=env.reward_combination?'Weighted reward':displayReward(env,env.reward??'queue_sum');
    const count=(n,label)=>num(n)+' '+label+(n===1?'':'s');
    const row=(label,description,path)=>`<div><dt>${esc(label)}</dt><dd>${esc(description)}</dd>
      <dd><button type="button" data-edit="${path}" aria-label="Edit ${esc(label)}">Edit</button></dd></div>`;
    return `<dl class="d-recap">
      ${row('Junction',env.imported?importName(env.imported):env.scenario+' · '+demand,'environment.scenario')}
      ${row('Decision clock',num(env.duration_s)+' s per episode · every '+num(env.decision_s??3)+' s','environment.decision_s')}
      ${row('Controller',algo.name.toUpperCase()+' · '+(env.observation_profile?'Custom inputs':inputName(algo.inputs??'raw')),'algorithm.name')}
      ${row('Reward',reward,env.interval_reward?'environment.interval_reward.objective':'environment.reward')}
      ${row('Alternatives',d.comparison.values.length?factors[d.comparison.path]+' · '+(d.comparison.path===networkPath?d.comparison.values.map(shapeLabel).join(' / '):d.comparison.values.join(', ')):'Baseline only','comparison.path')}
      ${row('Learners and traffic',count(training.policy_seeds.length,'learner')+' · '+count(validation.traffic_seeds.length,fixedRoutes(env)?'validation run':'validation draw')+' · '+count(evaluation.traffic_seeds.length,fixedRoutes(env)?'held-out run':'held-out draw'),'seedPolicy.mode')}
      ${row('Training',count(training.episodes,'episode')+' requested per learner · save every '+num(training.checkpoint_every_episodes),'training.episodes')}
      ${row('Recording',training.recording?(training.recording.profile??'research')+' · '+((training.recording.every_episodes??1)===1?'every episode':'every '+num(training.recording.every_episodes)+' episodes'):'Off','training.recording.profile')}
    </dl>`;
  }
  function review(d,source,result){
    const {summary:s,variants}=result;
    return `<div class="box d-block"><div class="head"><h2>Study review</h2><span class="tag">Before launch</span></div>
      <p class="sub" id="reviewDraftLabel">Revision ${d.revision} · ${esc(d.name)}</p>
      ${s&&window.Portable?`<div class="d-share"><button type="button" id="jumpPortable">Share or import study definition</button>
        <p class="sub">Home → Import definition opens <b>junctionrl-definition.json</b>. Use the other downloads for planning or deployment.</p></div>`:''}
      ${s?importedSummary(variants[0].config.environment)+recap(d,variants[0].config):''}
      ${s&&d.comparison.path!==networkPath?networkPlan(variants,result.networks):''}
      ${matrix(d,variants,s,result)}
      </div>
      ${validationWork(result)}
      ${exposureSummary(result)}
      ${s?`<section class="box d-block"><h2>Execution capacity</h2><div class="d-pair">
        ${line('Requested learner worker ceiling',num(d.workers))}
        ${line('Effective learner concurrency',num(result.effectiveWorkers))}
        ${line('Volume reserve',result.storage?.ready===true?'Headroom check passed':result.storage?.ready===false?'Insufficient or unavailable':'Check at local review')}
        ${line('Admission to queue','After explicit approval')}</div><p class="sub">Headroom is sampled. Queueing does not guarantee future free space or reserve disk capacity.</p></section>`:''}
      <div class="box d-block"><h2>${source.template?'Demonstration settings':'Source run'} → baseline</h2>
      <p class="sub">${source.template?'The demonstration is the local starting point for comparison.':'The selected run provides the original settings.'} The baseline is your draft before alternatives are applied.</p>${changes(Study.diff(source.config,d.config))}</div>
      ${s?`<div class="box d-block"><h2>Planned learner runs ${help('One entry per variant and learner. A scheduler may group several learners in one job. The monitor shows actual execution state.')}</h2>
      <div class="scroll" tabindex="0" role="region" aria-label="Planned learner runs"><table class="results d-table d-wide"><thead><tr><th>Variant</th><th>Learner seed</th><th>Episodes</th><th>Decisions</th><th>Training (s)</th><th>State</th></tr></thead><tbody>
      ${s.jobs.map(j=>`<tr><td>${esc(j.variant)}</td><td>${num(j.seed)}</td><td>${num(j.episodes)}</td><td>${num(j.decisions)}</td><td>${num(j.seconds)}</td><td>Planned</td></tr>`).join('')}</tbody></table></div>
      <details class="d-pad"><summary>How the estimate is calculated</summary>
      <p>${num(s.episodes)} ${s.sharedExposure?'completed training episodes, plus any partial final rollout':'requested training episodes'}, ${num(s.validationEpisodes)} additional checkpoint simulations and ${num(s.finalValidationEpisodes)} final validation ${fixedRoutes(d.config.environment)?'runs':'draws'}. Held-out evaluation covers ${num(s.evaluationEpisodes)} learner and ${num(s.referenceEpisodes)} reference runs.</p></details></div>
      <details class="box d-block"><summary>Resolved package configurations</summary><pre>${esc(reviewJSON(variants))}</pre></details>`:''}
      ${window.Portable?portablePanel(d,result):''}`;
  }
  function report(d,r,caps,source){
    const s=r.summary;
    const c=r.variants[0].config;
    const parts=[s.seconds,s.validationSeconds,s.finalValidationSeconds,s.evaluationSeconds,s.referenceSeconds];
    const total=parts.every(Number.isFinite)?parts.reduce((a,b)=>a+b,0):null;
    return ['JunctionRL study review',d.name+' · revision '+d.revision,source.template?'Local reference · demonstration settings':'Source '+d.source,'Package '+caps.version,
    'Plan snapshot. Local CPU learner worker limit '+d.workers,
    ...(source.template?[]:['Source learner '+source.learner.algorithm.toUpperCase()+' · seed '+source.learner.seed+' · '+source.learner.checkpoint]),
    '', 'Baseline settings',...(c.environment.imported?[c.environment.imported.name+' · '+c.environment.imported.sha256,
      trafficName(c.environment)+' · '+c.environment.duration_s+' s per episode',...(fixedRoutes(c.environment)?[repeatWarning]:[])]:
      [c.environment.scenario+' · '+value(c.environment.demand)+' demand · '+c.environment.duration_s+' s per episode']),
    c.algorithm.name.toUpperCase()+' · '+(c.environment.observation_profile?'Custom raw profile':inputName(c.algorithm.inputs))+' · '+displayReward(c.environment,c.environment.reward)+' reward',
    'Learner seeds '+c.training.policy_seeds.join(', '),
    'Training traffic '+c.training.traffic_seeds.join(', '),
    'Validation traffic '+c.validation.traffic_seeds.join(', '),
    'Held-out traffic '+c.evaluation.traffic_seeds.join(', '),
    '', source.template?'Demonstration settings to baseline':'Source to baseline', ...compactDiff(Study.diff(source.config,d.config)).map(c=>c.path+'  '+value(c.before)+' → '+value(c.after)),
    '', 'Workload',num(s.runs)+' learner runs · '+num(s.episodes)+' training episodes · '+num(s.seconds)+' simulated training seconds',
    num(s.validationSeconds)+' additional checkpoint simulation seconds · '+num(s.finalValidationSeconds)+' final validation seconds',
    num(s.savedModels)+' saved models · '+num(s.scheduledValidationEpisodes)+' scheduled validation scores · '+num(s.reusedValidationEpisodes)+' final scores reused',
    num(s.evaluationSeconds)+' held-out learner seconds · '+num(s.referenceSeconds)+' held-out reference seconds',
    num(total)+' simulated seconds in all phases · '+num(s.decisions)+' effective training decisions',
    'Recording allowance: '+recording(s)+'. Total disk and wall time unknown.',
    s.sharedExposure?'Exposure assumes fresh uninterrupted training and includes any full rollout across the target boundary.':
      'Shared exposure preview unavailable. These counts show requested training and nominal checkpoint boundaries.',
    '', 'Variants',...r.variants.flatMap((v,i)=>{
      const validation=r.exposure?.[i]?.validation;
      const network=r.networks?.[i];
      return [v.label+' · '+d.comparison.path+' = '+value(at(v.config,d.comparison.path))+' · '+s.rows[i].steps+' decisions per episode',
        ...(network?['Network architecture · '+networkLabel(network,v.config)+' · '+networkSettings(network)+' · Trainable parameters '+networkCount(network)]:[]),
        ...(validation?['Validation episodes · '+(validation.selected_checkpoint_episodes?.join(', ')||'Unavailable')+
          (validation.omitted_selected_checkpoints_per_learner?' (sample)':'')]:[])];
    }),
    ...(r.variants.length>1&&d.comparison.path==='environment.decision_s'?['Changing frequency changes decision exposure. Review rollouts, batch size and discounting.']:[]),
    '', 'Planned learner runs',...s.jobs.map(j=>j.variant+' · learner '+j.seed+' · '+j.episodes+' episodes · '+j.seconds+' s'),
    '',...r.warnings.map(w=>'Note · '+w.message)].join('\n');
  }
  return {reviewJSON,importedSummary,networkLabel,checkNetworkShapes,shapeKey,networkCount,networkSettings,fields,matrix,status,workload,changes,review,reviewedControls,evaluationPreview,evaluationProtocol,refreshValidationPreview,bindValidationPages,updateSeeds,seedNames,referenceName,report,num,definitionImport};
})();
