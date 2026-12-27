'use strict';
// A local view of the reviewed SUMO centre lines. Keep IDs as text, never as SVG IDs.
window.JunctionMap=(()=>{
  let sequence=0;
  const esc=value=>String(value).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
  const pair=a=>a.join(',');
  function along(points,length){
    const segment=[points[0]];
    for(let i=1;i<points.length;i++){
      const [x,y]=points[i-1], dx=points[i][0]-x, dy=points[i][1]-y;
      const span=Math.hypot(dx,dy);
      if(!span)continue;
      if(span>=length){
        segment.push([x+dx*length/span,y+dy*length/span]);
        break;
      }
      segment.push(points[i]);
      length-=span;
    }
    return segment;
  }

  function draw(review,id){
    // SUMO orders each lane from upstream to downstream. Centre on the controlled
    // ends only so an arbitrarily long feeder cannot shrink the junction to a dot.
    const shapes=new Map(review.geometry.map(lane=>[lane.id,lane.shape]));
    const tips=review.links.flatMap(link=>[shapes.get(link.from_lane)?.at(-1),shapes.get(link.to_lane)?.[0]]);
    if(!tips.length||tips.some(p=>!p))return null;
    const bounds=[0,1].map(i=>{
      const values=tips.map(p=>p[i]);
      return [Math.min(...values),Math.max(...values)];
    });
    const [[left,right],[bottom,top]]=bounds;
    const scale=Math.min(340/(right-left+22),280/(top-bottom+22));
    const project=([x,y])=>[180+(x-(left+right)/2)*scale,150-(y-(top+bottom)/2)*scale];
    const lanes=new Map([...shapes].map(([key,shape])=>[key,shape.map(project)]));
    const roads=[...lanes.values()].map(line=>'M'+line.map(pair).join(' ')).join(' ');
    const paths=review.links.map(link=>{
      const incoming=along([...lanes.get(link.from_lane)].reverse(),73).reverse();
      const outgoing=along(lanes.get(link.to_lane),65);
      const a=incoming.at(-1),b=outgoing[0];
      // Where no internal lane shapes are supplied, join the measured end
      // points with a tangent curve. This is a movement key, not a vehicle trace.
      const handle=Math.hypot(b[0]-a[0],b[1]-a[1])*.42;
      function control(p,q){
        if(!q)return pair(p);
        const span=Math.hypot(p[0]-q[0],p[1]-q[1]);
        return pair(p.map((v,i)=>v+(v-q[i])*handle/span));
      }
      const turn='C'+control(a,incoming.at(-2))+' '+control(b,outgoing[1])+' '+pair(b);
      const exit=outgoing.length>1?'L'+outgoing.slice(1).map(pair).join(' '):'';
      return 'M'+incoming.map(pair).join(' ')+turn+exit;
    });
    const width=Math.max(4,Math.min(30,scale*3.2));
    return `<svg viewBox="0 0 360 300" role="img" aria-label="SUMO lane geometry and green movements. Lane IDs are listed beside the map.">
      <defs><marker id="${id}" orient="auto" refX="8" refY="5" markerUnits="userSpaceOnUse" markerWidth="15" markerHeight="15" viewBox="0 0 10 10">
        <path d="M0 0L10 5L0 10L2 5Z" fill="#72ffcc"/></marker></defs>
      <path d="${roads}" fill="none" stroke="#223f53" stroke-width="${width}" stroke-linejoin="round"/>
      <path d="${roads}" fill="none" stroke="#607b8a" stroke-width="1.25" stroke-dasharray="6 5"/>
      <g fill="none" stroke-linecap="round" stroke-linejoin="round">
        ${paths.map((d,i)=>`<path data-jm-link="${esc(review.links[i].index)}" d="${d}"/>`).join('')}
      </g>
      <g class="jm-numbers"></g></svg>`;
  }

  function highlight(host,active,id,numbered=true){
    const labels=host.querySelector('.jm-numbers');
    if(!labels)return;
    const badges=[];
    for(const path of host.querySelectorAll('[data-jm-link]')){
      const index=Number(path.dataset.jmLink);
      const on=active.has(index);
      path.dataset.active=String(on);
      path.removeAttribute('marker-end');
      if(!on)continue;
      path.parentNode.append(path);
      path.setAttribute('marker-end','url(#'+id+')');
      if(!numbered)continue;
      const length=path.getTotalLength();
      for(const fraction of [.12,.25,.44,.68,.8]){
        const {x,y}=path.getPointAtLength(length*fraction);
        if(x<15||x>345||y<15||y>285||badges.some(p=>Math.hypot(p.x-x,p.y-y)<30))continue;
        badges.push({index,x,y});
        break;
      }
    }
    labels.innerHTML=badges.map(({index,x,y})=>`<g transform="translate(${x} ${y})">
      <circle r="13" fill="#fff" stroke="#007867" stroke-width="2"/>
      <text y="5" text-anchor="middle" font-size="${index>99?11:15}" font-weight="700" fill="#103749">${index}</text></g>`).join('');
  }

  function mount(host,review,{stage=0,onChange}={}){
    const id='jm-arrow-'+(++sequence);
    const diagram=draw(review,id);
    const stages=review.stages;
    const row=link=>`<li><b>Link ${esc(link.index)}</b> <span>${esc(link.from_lane)} → ${esc(link.to_lane)}</span></li>`;
    host.innerHTML=`<section class="jm-map" aria-label="Junction geometry and stages">
      <div class="jm-controls" role="group" aria-label="Highlight a green stage">
        ${stages.map((s,i)=>`<button type="button" data-jm-stage="${i}">Stage ${i+1}</button>`).join('')}
      </div>
      <div class="jm-layout">
        <div class="jm-canvas">${diagram??'<p>Lane geometry is incomplete. Check the network in NetEdit.</p>'}</div>
        <div class="jm-info">
          <div class="jm-current" aria-live="polite" aria-atomic="true"></div>
          <p class="jm-note">Green arrows show served movements. Numbers identify SUMO links. Lane centre lines follow the network near the junction. Widths and turn curves are schematic.</p>
          <details><summary>All lane connections (${review.links.length})</summary>
            <ul>${review.links.map(row).join('')}</ul>
          </details>
        </div>
      </div></section>`;
    const buttons=[...host.querySelectorAll('[data-jm-stage]')];
    let selected,indices;
    function setStages(stageIndices){
      indices=stageIndices;
      buttons.forEach((b,i)=>{
        b.textContent="Stage "+(i+1)+(indices.includes(i)?"":" · excluded");
      });
      if(selected!==undefined)select(selected);
    }
    function select(index){
      const current=stages[index];
      if(!current)return;
      selected=index;
      const active=new Set(current.links);
      buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
      highlight(host,active,id);
      host.querySelector('.jm-current').innerHTML=`<strong>Stage ${index+1} · SUMO phase ${esc(current.phase)}</strong>
        <div>Controller action · ${indices.includes(index)?indices.indexOf(index):"Excluded"}</div>
        <ul>${review.links.filter(link=>active.has(link.index)).map(row).join('')}</ul>`;
    }
    buttons.forEach((button,i)=>{
      button.onclick=()=>{select(i);onChange?.(i)};
      button.onkeydown=e=>{
        const next={ArrowRight:(i+1)%buttons.length,ArrowLeft:(i+buttons.length-1)%buttons.length,Home:0,End:buttons.length-1}[e.key];
        if(!Number.isInteger(next))return;
        e.preventDefault();
        buttons[next].focus();
        buttons[next].click();
      };
    });
    setStages(review.stage_indices??stages.map((s,i)=>i));
    select(stages[stage]?stage:0);
    return {select,setStages};
  }
  // Inspector uses the same projection. Only a known green may show arrows.
  function signal(review,action,kind,side){
    const id='jm-recorded-'+(++sequence);
    const body=draw(review,id);
    if(!body)return '<small>Geometry unavailable</small>';
    const host=document.createElement('div');
    host.innerHTML=body;
    const stage=kind==='green'?review.stages[review.stage_indices[action]]:null;
    const links=stage?.links??[];
    highlight(host,new Set(links),id,false);
    host.querySelectorAll('[data-active=false]').forEach(path=>path.remove());
    const caption=stage?'Green links '+links.join(', '):kind==='amber'?'Amber clearance':kind==='red'?'All red':'Unmapped signal';
    return `<svg class="ji-diagram jm-canvas" viewBox="0 0 200 200" role="img" aria-label="${esc(side+' · '+caption)}" data-kind="${esc(kind)}">
      <rect width="200" height="200" fill="#132e40"/>
      <g transform="translate(0 16.6667) scale(.555556)">${host.firstElementChild.innerHTML}</g>
      ${stage?'':`<circle cx="100" cy="100" r="13" fill="${kind==='amber'?'#ffca51':kind==='red'?'#ff8086':'#d5e0eb'}" stroke="#132e40" stroke-width="4"/>`}
    </svg>`;
  }
  return {mount,signal};
})();
