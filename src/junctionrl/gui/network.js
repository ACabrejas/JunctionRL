// Architecture choices belong to the draft. Only the provider preview resolves heads and counts.
'use strict';
window.NetworkEditor = (() => {
  const path = 'algorithm.parameters.policy_kwargs';
  const presets = {small:[32,32],medium:[64,64],large:[128,128],deep:[128,64,32]};
  const activations = {relu:'ReLU',leaky_relu:'Leaky ReLU',tanh:'Tanh',elu:'ELU',gelu:'GELU',silu:'SiLU'};
  const branch = {pi:'Actor · chooses actions',vf:'Value · estimates future return',shared:'Hidden layers'};
  const widths = list => list.length ? list.map(n=>n??'blank').join(' → ') : 'No hidden layers';
  const original = raw => JSON.stringify(raw,null,2);
  const record = value => value!==null && typeof value==='object' && !Array.isArray(value);
  const asList = value => Array.isArray(value) && value.every(n=>n===null || typeof n==='number');
  const positive = value => Number.isSafeInteger(value) && value>0;
  const equal = (a,b) => a.length===b.length && a.every((v,i)=>v===b[i]);

  // Unsupported forms stay inspectable. Never flatten a legacy list of dictionaries.
  function unsupported(cap, options, name){
    if (!cap || !asList(cap.defaults?.net_arch)) return 'No editable default is registered for this controller.';
    if (!record(options)) return 'Expected an object of policy settings.';
    for (const [key,value] of Object.entries(options)){
      if (key==='net_arch' && (value===null || asList(value) ||
          (cap.split && record(value) && Object.keys(value).length===2 && asList(value.pi) && asList(value.vf)))) continue;
      if (key==='activation_fn' && cap.activations.includes(value)) continue;
      if (key==='ortho_init' && cap.ortho && typeof value==='boolean') continue;
      if (['lstm_hidden_size','n_lstm_layers'].includes(key) && cap.recurrent && typeof value==='number') continue;
      if (key==='n_quantiles' && name==='qrdqn' && positive(value)) continue;
      if (key==='normalize_images' && typeof value==='boolean') continue;
      if (key==='optimizer_kwargs' && record(value)) continue;
      if (cap.split && key==='share_features_extractor' && typeof value==='boolean') continue;
      if (cap.recurrent && ['shared_lstm','enable_critic_lstm'].includes(key) && typeof value==='boolean') continue;
      return path+'.'+key+' uses a form this editor cannot safely replace.';
    }
    return '';
  }

  const policy = algo => Object.hasOwn(algo.parameters??{},'policy_kwargs') ? algo.parameters.policy_kwargs : {};
  function isEditable(caps,algo){
    return !unsupported(caps.architecture?.[algo.name],policy(algo),algo.name);
  }

  function readOnly(host, options, reason){
    const text = original(options);
    host.innerHTML = `<h3>Neural network · read only</h3>
      <p>${esc(reason)} The original settings remain in the draft. Export a copy and edit
        <code>${path}</code> in the source configuration before importing it again.</p>
      <div id="networkPreview"></div>
      <details><summary>Original policy settings</summary>
        <pre id="networkOriginal" tabindex="0" data-field="${path}">${esc(text)}</pre>
      </details>
      <div><button type="button" id="networkExport">Export policy settings</button></div>`;
    host.querySelector('#networkExport').onclick = () => {
      const link = document.createElement('a');
      link.href=URL.createObjectURL(new Blob([text+'\n'],{type:'application/json'}));
      link.download='policy-settings.json';
      link.click();
      setTimeout(()=>URL.revokeObjectURL(link.href),1000);
    };
  }

  function mount(host,ctx,algo){
    const cap=ctx.caps.architecture?.[algo.name];
    const options=policy(algo);
    const issue=unsupported(cap,options,algo.name);
    if (issue) {
      readOnly(host,options,issue);
      startPreview(host,ctx,algo);
      return;
    }
    const defaults=cap.defaults;
    const q=selector=>host.querySelector(selector);
    const activation=key=>esc(activations[key]??key);
    let shape=structuredClone(options.net_arch??defaults.net_arch);
    let editing=options.net_arch!=null;
    const split=()=>!Array.isArray(shape);
    const mismatch=()=>split() && !equal(shape.pi,shape.vf);
    const focus=el=>el.focus();
    const option=(value,text)=>`<option value="${esc(value)}">${text}</option>`;

    host.innerHTML=`<div class="vj-between"><h3>Neural network</h3>
        <span id="networkSource"></span></div>
      <div id="networkPreview"></div>
      <div class="net-columns">
        <div class="vj-field">
          <label for="networkPreset">Architecture preset</label>
          <select id="networkPreset" aria-describedby="net-preset-help">
            <option value="default">Algorithm default</option>
            ${Object.entries(presets).map(([key,list])=>option(key,key[0].toUpperCase()+key.slice(1)+' · '+widths(list))).join('')}
            <option value="custom">Custom</option>
          </select>
          <p id="net-preset-help" class="sub">Presets change hidden widths only. Names describe size, without predicting performance.</p>
        </div>
        <div class="vj-field">
          <label for="networkActivation">Activation</label>
          <select id="networkActivation" data-field="${path}.activation_fn" aria-describedby="net-activation-help">
            ${option('','Provider default · '+activation(defaults.activation_fn))}
            ${cap.activations.map(k=>option(k,activation(k))).join('')}
          </select>
          <p id="net-activation-help" class="sub">Applies to hidden dense layers. Output functions and memory gates stay fixed.</p>
        </div>
      </div>
      <div><button type="button" id="networkCustomize">Customize layers</button></div>
      <div id="networkWidths"></div>
      <details id="networkAdvanced">
        <summary>Advanced network options</summary>
        <div class="net-columns">
          ${cap.ortho?`<div class="vj-field"><label for="networkOrtho">Orthogonal initialisation</label>
            <select id="networkOrtho" data-field="${path}.ortho_init">
              ${option('','Provider default · '+(defaults.ortho_init?'On':'Off'))}
              <option value="true">On</option><option value="false">Off</option>
            </select>
            <p class="sub">Changes how weights start. The number of parameters stays the same.</p>
          </div>`:'<p>This controller does not offer orthogonal initialisation.</p>'}
          ${cap.recurrent?`<div class="vj-field">
            ${number('networkSize','Hidden state size','lstm_hidden_size',options.lstm_hidden_size,defaults.lstm_hidden_size)}
            ${number('networkLayers','Recurrent layers','n_lstm_layers',options.n_lstm_layers,defaults.n_lstm_layers)}
            <p class="sub">Memory carries information between decisions, before the dense layers. Clear either field to use its provider default.</p>
          </div>`:'<p>This controller has no recurrent memory. Select Recurrent PPO to configure it.</p>'}
        </div>
      </details>
      <div class="net-actions"><button type="button" id="networkReset" aria-describedby="net-reset-help">Use network defaults</button>
        <p id="net-reset-help" class="sub">Clears widths, activation and advanced network options. Undo restores the last edit.</p></div>`;

    const preset=q('#networkPreset');
    const reset=q('#networkReset');
    const custom=q('#networkCustomize');
    function number(id,label,key,value,placeholder){
      return `<label for="${id}">${label}</label>
        <input type="number" id="${id}" min="1" step="1" max="${Number.MAX_SAFE_INTEGER}" inputmode="numeric"
          data-field="${path}.${key}" value="${value??''}" aria-describedby="${id}-error"
          ${placeholder==null?'required':`placeholder="Default · ${placeholder}"`}>
        <p id="${id}-error" class="net-error" hidden>Enter a positive whole number.</p>`;
    }
    function check(input){
      const invalid=!input.validity.valid;
      input.setAttribute('aria-invalid',String(invalid));
      q('#'+input.id+'-error').hidden=!invalid;
    }
    function source(){
      const explicit=Object.keys(defaults).some(k=>Object.hasOwn(options,k));
      reset.disabled=!explicit;
      const imported=ctx.run?.config?.algorithm;
      q('#networkSource').textContent=!explicit?'Algorithm defaults':
        imported?.name===algo.name && original(imported.parameters?.policy_kwargs)===original(options)?
          'From source settings':'Explicit settings';
    }
    function commit(typing=false){
      const change=typing ? ctx.change : ctx.networkChange;
      algo.parameters??={};
      if (Object.keys(options).length) algo.parameters.policy_kwargs=options;
      else delete algo.parameters.policy_kwargs;
      if (ctx.config.algorithm.parameters && algo.parameters.policy_kwargs)
        change(path,structuredClone(options));
      else change('algorithm.parameters',structuredClone(algo.parameters));
      source();
      refresh(host,ctx.config);
    }
    function set(key,value,typing=false){
      if (value===undefined) delete options[key];
      else options[key]=value;
      commit(typing);
    }
    function setWidths(){
      preset.value='custom';
      set('net_arch',shape);
      drawWidths();
    }
    function setValue(selector,key,parse=v=>v){
      const input=q(selector);
      if (!input) return;
      input.value=options[key]??'';
      input.onchange=()=>set(key,input.value===''?undefined:parse(input.value));
    }

    function stack(name,list){
      const prefix=name==='shared'?'net_arch':'net_arch.'+name;
      return `<fieldset data-stack="${name}"><legend>${branch[name]} · ${list.length}</legend>
        ${list.map((n,i)=>`<div class="net-row">
          <div class="vj-field">${number('net-'+name+'-'+i,'Layer '+(i+1)+' · Units',prefix+'.'+i,n)}</div>
          <div class="net-actions">
            <button type="button" data-step="-1" ${i===0?'disabled':''}>Move up</button>
            <button type="button" data-step="1" ${i===list.length-1?'disabled':''}>Move down</button>
            <button type="button" data-remove>Remove</button>
          </div>
        </div>`).join('')||'<p>No dense hidden layers. The output head receives the preceding representation directly.</p>'}
        <button type="button" data-add>Add layer</button></fieldset>`;
    }
    function wireStack(group){
      const name=group.dataset.stack;
      const list=name==='shared'?shape:shape[name];
      function after(index){
        setWidths();
        focus(q('#net-'+name+'-'+index)??q('[data-stack="'+name+'"] [data-add]'));
      }
      group.querySelector('[data-add]').onclick=()=>{
        list.push(list.at(-1)??defaults.net_arch[0]??null);
        after(list.length-1);
      };
      group.querySelectorAll('.net-row').forEach((row,i)=>{
        const input=row.querySelector('input');
        check(input);
        input.oninput=()=>{
          list[i]=Number.isFinite(input.valueAsNumber)?input.valueAsNumber:null;
          preset.value='custom';
          set('net_arch',shape,true);
          check(input);
        };
        row.querySelector('[data-remove]').onclick=()=>{
          list.splice(i,1);
          after(Math.min(i,list.length-1));
        };
        row.querySelectorAll('[data-step]').forEach(button=>button.onclick=()=>{
          const target=i+Number(button.dataset.step);
          [list[i],list[target]]=[list[target],list[i]];
          after(target);
        });
      });
    }
    function match(input){
      function finish(next){
        shape=next;
        setWidths();
        focus(q('#networkMatch'));
      }
      if (!input.checked) return finish({pi:shape.slice(),vf:shape.slice()});
      if (!mismatch()) return finish(shape.pi.slice());
      input.checked=false;
      const panel=q('#networkRelink');
      panel.hidden=false;
      panel.innerHTML=`<legend>Choose which widths to keep</legend>
        <p>The other path will be replaced. Both sets of weights remain independent.</p>
        ${['pi','vf'].map(name=>`<label><input type="radio" name="net-keep" value="${name}">
          ${branch[name]} · ${widths(shape[name])}</label>`).join('')}
        <div class="net-actions"><button type="button" id="networkConfirm" disabled>Confirm matching widths</button>
        <button type="button" id="networkCancel">Cancel</button></div>`;
      q('#networkWidths').querySelectorAll('[data-stack]').forEach(group=>group.disabled=true);
      input.disabled=true;
      panel.onchange=()=>q('#networkConfirm').disabled=false;
      q('#networkCancel').onclick=()=>{drawWidths();focus(q('#networkMatch'))};
      q('#networkConfirm').onclick=()=>finish(shape[panel.querySelector('input:checked').value].slice());
      focus(panel.querySelector('input'));
    }
    function drawWidths(){
      const area=q('#networkWidths');
      custom.parentElement.hidden=editing;
      area.hidden=!editing;
      if (!editing) {area.replaceChildren();return}
      area.innerHTML=`<p class="sub">Each row sets one hidden layer’s width, from input to output.
        Wider layers need more memory. Input and output dimensions follow the observation and controller.</p>
        ${cap.split?`<label><input type="checkbox" id="networkMatch" ${split()?'':'checked'}> Match hidden widths</label>
          <p class="sub">Actor and value weights remain independent even with identical widths.</p>
          <fieldset id="networkRelink" hidden></fieldset>`:
          '<p class="sub">This controller accepts one list of hidden widths.</p>'}
        ${split()?stack('pi',shape.pi)+stack('vf',shape.vf):stack('shared',shape)}`;
      if (cap.split) q('#networkMatch').onchange=e=>match(e.target);
      area.querySelectorAll('[data-stack]').forEach(wireStack);
    }
    function customize(){
      preset.value='custom';
      editing=true;
      drawWidths();
      focus(q('.net-row input')??q('[data-add]'));
    }
    custom.onclick=customize;
    preset.value=editing?'custom':'default';
    preset.onchange=()=>{
      if (preset.value==='custom') return customize();
      const next=presets[preset.value]??defaults.net_arch;
      if (mismatch() && !window.confirm('Replace actor '+widths(shape.pi)+' and value '+widths(shape.vf)+' with '+widths(next)+'?')){
        preset.value='custom';return;
      }
      editing=preset.value!=='default';
      shape=next.slice();
      set('net_arch',editing?shape:undefined);
      drawWidths();
    };
    reset.onclick=()=>{
      for (const key of Object.keys(defaults)) delete options[key];
      commit();
      mount(host,ctx,algo);
      focus(q('#networkPreset'));
    };
    setValue('#networkActivation','activation_fn');
    setValue('#networkOrtho','ortho_init',v=>v==='true');
    if (cap.recurrent) for (const id of ['networkSize','networkLayers']){
      const input=q('#'+id);
      check(input);
      input.oninput=()=>{
        const value=input.validity.badInput?0:input.value===''?undefined:input.valueAsNumber;
        set(input.dataset.field.split('.').at(-1),value,true);
        check(input);
      };
    }
    source();
    drawWidths();
    startPreview(host,ctx,algo);
  }

  const refreshers=new WeakMap();
  const refresh=(host,config)=>refreshers.get(host)?.(config);
  const fmt=value=>value.toLocaleString('en-US');

  // Do not show the previous architecture or count while an edit is being resolved.
  function startPreview(host,ctx,algo){
    const panel=host.querySelector('#networkPreview');
    panel.innerHTML=`<div class="net-heading" role="status" aria-atomic="true"></div>
      <div class="net-graph"></div>`;
    const heading=panel.querySelector('.net-heading');
    const graph=panel.querySelector('.net-graph');
    let serial=0,timer;
    function update(config){
      const request=++serial;
      clearTimeout(timer);
      heading.textContent='Updating network preview…';
      graph.style.minHeight=graph.offsetHeight+'px';
      graph.replaceChildren();
      timer=setTimeout(async()=>{
        if (!panel.isConnected) return;
        let result;
        try {
          result=await ctx.networkPreview(structuredClone({...config,algorithm:algo}));
        } catch(error) {
          result={reason:error.message};
        }
        if (serial!==request || !panel.isConnected) return;
        graph.style.minHeight='';
        if (!result.exact || !Number.isSafeInteger(result.total_trainable_parameters)){
          heading.textContent='Trainable parameters unknown';
          const invalid=host.querySelector('input:invalid');
          graph.innerHTML=`<p>${esc(result.reason||'The provider could not resolve this network.')}</p>
            ${invalid?'<button type="button">Correct the field</button>':
              '<p>Check the observation and policy settings or consult the controller provider.</p>'}`;
          if (invalid) graph.querySelector('button').onclick=()=>{
            const details=invalid.closest('details');
            if(details) details.open=true;
            invalid.focus();
          };
          return;
        }
        const hasDense=result.shared_trunk?.hidden_layers.length || result.branches.some(b=>b.hidden_layers.length);
        heading.innerHTML=`<div><strong id="networkCount">${fmt(result.total_trainable_parameters)}</strong> trainable parameters</div>
          <span>${hasDense?esc(activations[result.activation_fn]??result.activation_fn)+' · hidden activation':'No dense hidden layers'}</span>`;
        graph.innerHTML=diagram(result);
      },100);
    }
    refreshers.set(host,update);
    update(ctx.config);
  }

  function diagram(p){
    const memory=p.recurrent;
    const chip=(n,label,kind='')=>`<span class="net-chip ${kind}"><b>${esc(n)}</b>${esc(label)}</span>`;
    const dense=list=>list.map(n=>chip(n,'units')).join('');
    const lstm=memory?chip(memory.layers+' × '+memory.hidden_size,memory.shared?'shared LSTM':'LSTM','net-memory'):'';
    const pathMemory=b=>!memory || memory.shared?'':b.id==='vf' && memory.critic_projection?
      chip(memory.hidden_size,'value projection','net-memory'):lstm;
    const output=b=>{
      const dim=String(b.output_dim);
      const label=b.output_label.startsWith(dim+' ')?b.output_label.slice(dim.length+1):
        b.output_dim===1?b.output_label:'outputs · '+b.output_label;
      return chip(dim,label,'net-output');
    };
    const flags=[
      p.masked_actions?'Unavailable actions are masked.':'',
      p.noisy_heads?'Noisy output heads.':'',
      p.atoms?p.atoms+' atoms per action.':'',
      p.quantiles?p.quantiles+' quantiles per action.':''
    ].filter(Boolean).join(' ');
    const wide=memory || p.shared_trunk || p.atoms || p.quantiles || p.branches.some(b=>b.hidden_layers.length>2);
    return `<div class="net-flow${wide?' net-wide':''}" aria-hidden="true">
        <div class="net-chain">
          ${chip(p.input_dim,'encoded inputs','net-input')}
          ${memory?.shared?lstm:''}
          ${p.shared_trunk?.hidden_layers.length?'<span>Shared</span>'+dense(p.shared_trunk.hidden_layers):''}
        </div>
        <div class="net-branches">${p.branches.map(b=>`<div class="net-chain">
          <strong>${esc(b.label)}</strong>${pathMemory(b)}${dense(b.hidden_layers)}
          ${output(b)}</div>`).join('')}</div>
      </div>
      ${flags?`<p>${esc(flags)}</p>`:''}
      <details><summary>Network in words and how parameters are counted</summary>
        <p>${esc(p.diagram_text)}</p>
        <p>Each trainable weight and bias counts once, including any shared layers. Frozen target copies are excluded.</p>
      </details>`;
  }

  return {mount,refresh,isEditable};
})();
