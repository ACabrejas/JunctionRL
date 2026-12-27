'use strict';
// Keep files and incomplete choices in this tab only. The catalogue owns saved bundles.
window.JunctionImport=(()=>{
  let dialog, onSave;
  const text=value=>String(value??'').replaceAll('&','&amp;').replaceAll('<','&lt;')
    .replaceAll('>','&gt;').replaceAll('"','&quot;');
  const find=selector=>dialog.querySelector(selector);
  const all=selector=>[...dialog.querySelectorAll(selector)];
  const fresh=()=>({files:{},stage:0,ready:false,review:null,approved:null,busy:false});
  let state=fresh();

  function shell(){
    dialog=document.createElement('dialog');
    dialog.id='junctionImport';
    dialog.setAttribute('aria-labelledby','junctionTitle');
    dialog.innerHTML=`
      <header class="ji-line">
        <div><p class="ji-step">Scenario catalogue</p><h2 id="junctionTitle">Import SUMO junction</h2></div>
        <button id="junctionClose" type="button">Close</button>
      </header>
      <div class="ji-body">
        <div id="junctionError" role="alert" tabindex="-1" hidden></div>
        <fieldset class="ji-content">
          <details id="junctionSource" open><summary>Source files</summary>
            <div id="junctionDrop">
              <h3>Drop files here or select them below</h3>
              <p id="junctionGuide">Choose one vehicle-only junction with one signal programme.
              Add a <b>.net.xml</b> and optionally a <b>.rou.xml</b> for scheduled traffic.
              Without routes, set volumes and turns in Review.</p>
              <label class="ji-picker">Choose files
                <input id="junctionFiles" type="file" aria-label="Choose files" aria-describedby="junctionGuide junctionLimit"
                       accept=".xml,.json" multiple>
              </label>
              <p class="ji-note" id="junctionLimit">2 MiB combined XML. You can also open an exported junction JSON bundle by itself.</p>
            </div>
            <div id="junctionSelected" aria-live="polite"></div>
            <p class="ji-note">Review reads the files locally. Closing this window keeps your choices until you reload the tab.</p>
          </details>
          <div id="junctionDetails" hidden>
            <h3 id="junctionHeading" tabindex="-1">Review junction</h3>
            <p id="junctionSummary"></p>
            <div class="ji-layout">
              <div id="junctionMap"></div>
              <div class="ji-options">
                <label class="ji-input">Scenario name
                  <input id="junctionName" maxlength="80" type="text" required autocomplete="off">
                </label>
                <p class="ji-note" id="junctionSeal" hidden></p>
                <section id="junctionDemand"></section>
                <details id="junctionTiming"></details>
                <details id="junctionStages"></details>
                <p id="junctionClearance" class="ji-note"></p>
                <label class="ji-check"><input type="checkbox" id="junctionConfirm">
                  <span id="junctionApproval"></span></label>
                <p class="ji-note">New scenarios must pass a short local SUMO check before saving. An identical copy already here uses its saved check. No cloud transfer.</p>
              </div>
            </div>
          </div>
        </fieldset>
      </div>
      <footer class="ji-line">
        <button type="button" id="junctionReset" hidden>Clear files</button>
        <span id="junctionStatus" role="status"></span>
        <button type="button" class="primary" id="junctionReview">Review</button>
        <button type="button" class="primary" id="junctionSave" hidden>Save</button>
      </footer>`;
    document.body.append(dialog);
    find('#junctionFiles').onchange=event=>{
      selectFiles([...event.target.files]);
      event.target.value='';
    };
    const drop=find('#junctionDrop');
    drop.ondragover=event=>{event.preventDefault();drop.classList.add('ji-over')};
    drop.ondragleave=()=>drop.classList.remove('ji-over');
    dialog.ondragover=event=>event.preventDefault();
    dialog.ondrop=event=>{
      event.preventDefault();
      drop.classList.remove('ji-over');
      if(!state.busy&&find('#junctionSource').open)selectFiles([...event.dataTransfer.files]);
    };
    find('#junctionReview').onclick=()=>request(false);
    find('#junctionSave').onclick=()=>request(true);
    find('#junctionClose').onclick=()=>dialog.close();
    dialog.oncancel=e=>{if(state.busy)e.preventDefault()};
    find('#junctionReset').onclick=()=>{
      if(state.review&&!window.confirm('Clear the selected files and unsaved junction settings?'))return;
      clear();
      find('#junctionFiles').focus();
    };
    find('#junctionConfirm').onchange=buttons;
    find('#junctionName').oninput=()=>{clearError();buttons()};
    find('#junctionDetails').addEventListener('input',event=>{
      if(!event.target.closest('#junctionDemand,#junctionTiming,#junctionStages'))return;
      if(event.target.matches('[data-stage-index]')){
        const indices=selectedStages();
        state.map.setStages(indices);
        updateStageSummary(state.review,indices.length);
      }
      if(event.target.closest('#junctionTiming')){
        const lo=find('#junctionMinGreen'),hi=find('#junctionMaxGreen');
        find('#junctionTiming summary').textContent=lo.validity.valid&&hi.validity.valid?
          'Green timing · '+lo.value+'–'+hi.value+' s':'Green timing · check entries';
      }
      event.target.removeAttribute('aria-invalid');
      clearError();
      state.ready=false;
      find('#junctionConfirm').checked=false;
      buttons();
    });
    buttons();
  }

  function clear(){
    dialog.close();
    dialog.remove();
    state=fresh();
    shell();
    dialog.showModal();
  }

  function clearError(){
    const box=find('#junctionError');
    box.hidden=true;
    box.replaceChildren();
  }

  function fail(message,control){
    const box=find('#junctionError');
    const target=control||find('#junctionFiles');
    if(target.id==='junctionFiles')find('#junctionSource').open=true;
    const field=target.closest('label')?.textContent.trim()||target.textContent.trim();
    box.innerHTML=`<h3>${state.review?'Check the junction settings':'Check your files'}</h3>
      <p>${text(message)}</p>
      <button type="button">${target.id==='junctionFiles'?'Choose replacement files':'Go to '+text(field||'setting')}</button>`;
    box.querySelector('button').onclick=()=>{
      for(let parent=target.parentElement;parent;parent=parent.parentElement)
        if(parent.tagName==='DETAILS')parent.open=true;
      target.focus();
      target.scrollIntoView({block:'center'});
      if(target.id==='junctionFiles')target.click();
    };
    if(control?.matches('input'))control.setAttribute('aria-invalid','true');
    box.hidden=false;
    box.focus();
    box.scrollIntoView({block:'nearest'});
  }

  function buttons(){
    const reviewed=!!state.review, files=state.files;
    const update=find('#junctionReview');
    const save=find('#junctionSave');
    const confirm=find('#junctionConfirm');
    find('#junctionReset').hidden=!Object.keys(files).length;
    find('#junctionClose').disabled=state.busy;
    find('#junctionReset').disabled=state.busy;
    find('.ji-content').disabled=state.busy;
    update.hidden=state.ready;
    update.disabled=state.busy||!(files.network||files.bundle);
    update.textContent=reviewed?'Update review':'Review';
    save.hidden=!state.ready;
    confirm.disabled=!state.ready;
    save.disabled=state.busy||!confirm.checked||!find('#junctionName').value.trim();
    find('#junctionStatus').textContent=state.busy?(state.ready?'Checking with SUMO…':'Reading junction…'):
      !reviewed?files.routes&&!files.network?'Add a network file.':'':
      !state.ready?'Update review to check your changes.':
      !find('#junctionName').value.trim()?'Enter a scenario name.':
      !confirm.checked?'Confirm the stages to save.':'Ready for the local check.';
  }

  function rejectSelection(message){
    if(state.review){
      state.ready=false;
      find('#junctionConfirm').checked=false;
      buttons();
    }
    if(Object.keys(state.files).length)message+=' The previously selected files are still here.';
    fail(message);
  }

  function selectFiles(files){
    if(state.busy||!files.length)return;
    const batch={};
    for(const file of files){
      const key=/\.net\.xml$/i.test(file.name)?'network':/\.rou\.xml$/i.test(file.name)?'routes':
        /\.json$/i.test(file.name)?'bundle':null;
      if(!key)return rejectSelection(file.name+' is not a recognised file. Choose a .net.xml, .rou.xml or junction .json file.');
      if(batch[key])return rejectSelection('Select only one file of each kind. Remove the duplicate '+file.name+'.');
      if(!file.size)return rejectSelection(file.name+' is empty. Choose a complete file.');
      batch[key]=file;
    }
    if(batch.bundle&&files.length!==1)return rejectSelection('Open a JSON bundle on its own. It includes the network and demand.');
    const next=batch.bundle||state.files.bundle?batch:{...state.files,...batch};
    if((next.network?.size||0)+(next.routes?.size||0)>2*1024*1024)
      return rejectSelection('XML files exceed 2 MiB combined. Export just one junction. Use compact named routes or choose generated traffic if appropriate.');
    if(next.bundle?.size>8*1024*1024)
      return rejectSelection('Choose a smaller junction bundle. The JSON upload limit is 8 MiB and the compact bundle limit is 3 MiB.');
    if(state.review&&(batch.network||batch.bundle||state.files.bundle)&&
        !window.confirm('Replace the reviewed junction? Review the new files and settings before saving.'))return;
    replaceFiles(next);
  }

  function replaceFiles(next){
    const replacement=next.network!==state.files.network||next.bundle!==state.files.bundle;
    if(!replacement&&state.review){
      try{state.controls=readSettings(true)}
      catch(error){return fail(error.message,error.input)}
    }
    if(replacement){
      state.controls={};
      state.stage=0;
    }
    state.files=next;
    state.ready=false;
    state.review=null;
    state.approved=null;
    find('#junctionDetails').hidden=true;
    find('#junctionConfirm').checked=false;
    if(replacement)find('#junctionName').value='';
    find('#junctionSource summary').textContent='Source files';
    clearError();
    find('#junctionSelected').innerHTML=Object.entries(next).map(([key,file])=>
      `<div class="ji-line"><span><b>${({network:'Network',routes:'Routes',bundle:'Bundle'})[key]}</b>
        ${text(file.name)}</span><button type="button" data-remove-file="${key}">Remove ${key}</button></div>`).join('');
    for(const button of all('[data-remove-file]'))button.onclick=()=>{
      const remaining={...state.files};
      delete remaining[button.dataset.removeFile];
      replaceFiles(remaining);
      find('#junctionFiles').focus();
    };
    buttons();
  }
  function traffic(demand,sealed){
    if(demand.mode==='fixed')return `<h4>Fixed traffic</h4>
      <p>${text(demand.vehicles)} vehicles · last departure ${text(demand.last_depart_s)} s.</p>
      <p class="ji-note">The same schedule repeats in training, validation and evaluation, even with different seeds. Only departures before the episode ends can enter.</p>`;
    const inputs=demand.approaches.map((approach,i)=>`
      <fieldset class="ji-approach">
        <legend>${text(approach.edge)}</legend>
        <label class="ji-pair">Vehicles per hour
          <input type="number" min="0" max="3600" step="any" data-volume="${i}"
                 value="${text(approach.vehicles_per_hour)}" required ${sealed?'readonly':''}>
        </label>
        ${Object.entries(approach.turns).map(([edge,value])=>`
          <label class="ji-pair"><span>To ${text(edge)}</span>
            <input type="number" min="0" max="1" step="any" data-turn="${text(edge)}"
                   value="${text(value)}" required ${sealed?'readonly':''}>
          </label>`).join('')}
      </fieldset>`).join('');
    return `<h4>Generated traffic</h4>
      <p class="ji-note">Set hourly volumes from 0 to 3,600. At least one approach needs traffic. Turn fractions per approach must add up to 1. For example, 0.6 and 0.4 split traffic 60/40.</p>
      ${inputs}
      <p class="ji-note">These are expected rates. Actual traffic depends on each draw. Choose automatic or explicit seeds in Study.</p>`;
  }

  function selectedStages(){
    return all('#junctionStages input:checked').map(el=>Number(el.dataset.stageIndex));
  }

  function updateStageSummary(r,count){
    find('#junctionStages summary').textContent=`Controllable stages · ${count} of ${r.stages.length}`;
    find('#junctionSummary').textContent=`Signal ${r.tls} · Programme ${r.program} · ${r.lanes.length} incoming lanes · ${count} stages selected`;
    find('#junctionApproval').textContent=`I confirm the ${count} controllable stages and their served movements.`;
  }

  function renderReview(result,payload){
    const {review:r}=result;
    const sealed=!!payload.bundle;
    const selected=r.stage_indices;
    const name=find('#junctionName');
    name.readOnly=sealed;
    name.value=sealed?payload.bundle.name:name.value||r.junction.slice(0,80);
    const source=find('#junctionSource');
    source.open=false;
    source.querySelector('summary').textContent='Source files · '+Object.values(state.files).map(f=>f.name).join(' · ');
    find('#junctionDetails').hidden=false;

    const seal=find('#junctionSeal');
    seal.hidden=!sealed;
    if(sealed)seal.textContent='Verified bundle · '+payload.bundle.sha256.slice(0,12)+'. Settings are locked. Import the original XML to create a different version.';
    find('#junctionDemand').innerHTML=traffic(r.demand,sealed);
    find('#junctionTiming').innerHTML=`
      <summary>Green timing · ${text(r.timing.minimum_green_s)}–${text(r.timing.maximum_green_s)} s</summary>
      <p class="ji-note">Controller bounds are separate from the source programme. Keep the fixed reference between the minimum and maximum. It checks this threshold at decision boundaries, so actual green can last longer.</p>
      ${[['Min','Minimum',r.timing.minimum_green_s],['Max','Maximum',r.timing.maximum_green_s],['Fixed','Fixed reference',r.fixed_green_s]].map(([id,label,value])=>`
        <label class="ji-pair">${label} (s)
          <input id="junction${id}Green" type="number" min="1" step="1" required value="${text(value)}" ${sealed?'readonly':''}>
        </label>`).join('')}`;
    find('#junctionStages').innerHTML=`
      <summary></summary>
      <p class="ji-note">Keep at least two stages in source order and cover every movement. Amber and all-red phases cannot be selected.</p>
      ${r.stages.map(s=>`<label class="ji-check">
        <input type="checkbox" data-stage-index="${s.index}" ${selected.includes(s.index)?'checked':''} ${sealed?'disabled':''}>
        <span>Stage ${s.index+1} · source phase ${s.phase}</span></label>`).join('')}`;
    find('#junctionClearance').textContent=`Locked clearance · ${r.timing.amber_s} s amber · ${r.timing.all_red_s} s all-red.`;
    find('#junctionConfirm').checked=false;
    updateStageSummary(r,selected.length);
    if(sealed&&!state.review)state.stage=selected[0];
    state.map=window.JunctionMap.mount(find('#junctionMap'),r,{stage:state.stage,onChange:index=>{state.stage=index}});
    state.review=r;
    state.approved={...payload,sha256:result.sha256};
    state.ready=r.demand.mode==='fixed'||r.demand.approaches.some(a=>a.vehicles_per_hour>0);
  }

  function readSettings(routeChange=false){
    const settings=structuredClone(state.approved?.settings||{});
    if(!state.review)return state.controls||settings;
    const timing={};
    for(const [key,id] of [['minimum','Min'],['maximum','Max'],['fixed','Fixed']]){
      const input=find('#junction'+id+'Green');
      if(!input.validity.valid||!Number.isSafeInteger(input.valueAsNumber))
        throw Object.assign(Error('Enter a positive whole number of seconds for each green timing.'),{input});
      timing[key+'_green_s']=input.valueAsNumber;
    }
    if(timing.minimum_green_s>timing.maximum_green_s)
      throw Object.assign(Error('Minimum green cannot exceed maximum green.'),{input:find('#junctionMinGreen')});
    if(timing.fixed_green_s<timing.minimum_green_s||timing.fixed_green_s>timing.maximum_green_s)
      throw Object.assign(Error('Set the fixed reference within the minimum and maximum green times.'),{input:find('#junctionFixedGreen')});
    settings.timing=timing;
    const stages=selectedStages();
    if(stages.length<2)throw Object.assign(Error('Keep at least two controllable stages.'),{input:find('#junctionStages input')});
    settings.stage_indices=stages;
    if(routeChange){
      delete settings.demand;
      return settings;
    }
    if(state.review.demand.mode!=='generated')return settings;
    const approaches=all('.ji-approach').map((group,i)=>{
      const edge=state.review.demand.approaches[i].edge;
      const volume=group.querySelector('[data-volume]');
      if(!volume.validity.valid)throw Object.assign(Error(`Set ${edge} to a volume from 0 to 3,600 vehicles per hour.`),{input:volume});
      const targets=[...group.querySelectorAll('[data-turn]')];
      for(const input of targets)if(!input.validity.valid)
        throw Object.assign(Error(`Enter a fraction between 0 and 1 from ${edge} to ${input.dataset.turn}.`),{input});
      const sum=targets.reduce((total,input)=>total+input.valueAsNumber,0);
      if(Math.abs(sum-1)>1e-9)
        throw Object.assign(Error(`Turn fractions for ${edge} add up to ${Number(sum.toPrecision(10))}. Adjust them to total 1.`),{input:targets[0]});
      return {edge,vehicles_per_hour:volume.valueAsNumber,
        turns:Object.fromEntries(targets.map(el=>[el.dataset.turn,el.valueAsNumber]))};
    });
    if(!approaches.some(a=>a.vehicles_per_hour>0))
      throw Object.assign(Error('Enter traffic above zero for at least one approach.'),{input:find('[data-volume]')});
    settings.demand={mode:'generated',approaches};
    return settings;
  }

  function source(file){
    return new Promise((resolve,reject)=>{
      const reader=new FileReader();
      reader.onload=()=>resolve({name:file.name,base64:reader.result.split(',')[1]});
      reader.onerror=()=>reject(Error('Cannot read '+file.name+'. Select an accessible local copy.'));
      reader.readAsDataURL(file);
    });
  }

  async function submission(){
    const {network,routes,bundle}=state.files;
    if(bundle){
      try{
        const content=new TextDecoder('utf-8',{fatal:true}).decode(await bundle.arrayBuffer());
        return {bundle:JSON.parse(content)};
      }catch{throw Error('Cannot read this JSON. Choose the original UTF-8 JunctionRL junction bundle.')}
    }
    const settings=readSettings();
    return {network:await source(network),...(routes?{routes:await source(routes)}:{}),settings};
  }

  async function request(save){
    if(state.busy)return;
    if(save&&(!state.ready||!find('#junctionConfirm').checked))return;
    const name=find('#junctionName').value.trim();
    if(save&&!name)return fail('Enter a name for this scenario.',find('#junctionName'));
    clearError();
    all('[aria-invalid]').forEach(el=>el.removeAttribute('aria-invalid'));
    state.busy=true;
    let saved,error;
    try{
      const pending=save?{...state.approved,name}:submission();
      buttons();
      const payload=await pending;
      const response=await fetch('/junction/'+(save?'save':'review'),{
        method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      const data=await response.json();
      if(!response.ok||data.error)throw Error(data.error||'Check the chosen network, routes and settings.');
      if(save)saved=data;
      else renderReview(data,payload);
    }catch(exc){error=exc}
    state.busy=false;
    buttons();
    if(error){
      const field=error.input||(/Select a green stage serving link/.test(error.message)?find('#junctionStages input:not(:checked)'):null);
      if(!field&&error instanceof TypeError&&/fetch/i.test(error.message))
        return fail('The local Workbench did not respond. Reconnect before retrying. If the save was interrupted, check the catalogue for this scenario first.',find(save?'#junctionSave':'#junctionReview'));
      if(save&&!field&&/SUMO|permission|space|workspace|locked|busy/i.test(error.message))
        return fail(error.message+' Your selections are still here. Resolve the local issue before retrying.',find('#junctionSave'));
      return fail(error.message,field);
    }
    if(saved){
      dialog.close();
      dialog.remove();
      dialog=null;
      state=fresh();
      onSave(saved);
    }else{
      find('#junctionHeading').focus();
      find('.ji-body').scrollTop=0;
    }
  }

  function open(options){
    onSave=options.onSave;
    if(!dialog)shell();
    if(!dialog.open)dialog.showModal();
    if(!state.review)find('#junctionFiles').focus();
    else find('#junctionHeading').focus({preventScroll:true});
  }
  return {open};
})();
