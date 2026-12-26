'use strict';
/* Column Paths. All data processing stays in this tab. The local file
   loader accepts only a bounded scalar grid and numeric proposals. */
(() => {
  const $ = id => document.getElementById(id);
  const label = (id,x) => { $(id).textContent=String(x); };
  const show = (id,visible) => { $(id).hidden=!visible; };
  const num = n => Number(n).toLocaleString('en-GB');
  const each = (obj,f) => Object.entries(obj).forEach(([k,v])=>f(k,v));
  const opt = (s,v,t) => { const o=document.createElement('option'); o.value=v;o.textContent=t; s.append(o); };
  const valid = (cond,why='Unrecognized review file. Use the unmodified output of extract.py propose.') => {
    if (!cond) throw new Error(why);
  };
  const colors = {D:'#ffc05b',S:'#90ceff',P:'#ff97a8',U:'#ffc05b'};
  const examples=window.columnExamples;
  const items=examples.items;
  const ctxViews=['review','scans','sections','results'];
  const plots=new WeakMap();
  let scene='review', data, active, selected, focused=false, tile, slice;
  let task=0,ctTask=0,mapBox=null;
  let first=0,last=0;
  const toLinear = (x,y)=>Math.hypot(x[0]-y[0],x[1]-y[1]);
  const keys = (d)=>Object.keys(d.paths);
  const has = (obj,k) => Object.prototype.hasOwnProperty.call(obj,k);
  function optionName(name) {
    const rank = Number(name.substring(1).split('.')[0]);
    const part = Number(name.split('.')[1]);
    return ({D:'Dynamic',S:'Straight',U:'Supplied'})[name[0]]+' · '+rank+(part===1?'':' / part '+part)+'  ('+name+')';
  }
  function note(t) { label('notice',t); }
  function error(t='') { label('error',t); show('error',Boolean(t)); }
  function validate(d) {
    valid(d && d.schema==='columnpaths-review-v1' && d.coordinate_space==='XYZ level 0');
    valid([d.segment,d.volume].every(q=>typeof q==='string' && /^[A-Za-z0-9][A-Za-z0-9._-]{0,112}$/.test(q)));
    valid(typeof d.image_sha256==='string' && /^[\da-f]{64}$/.test(d.image_sha256));
    valid(Number.isFinite(d.pitch_um)&&d.pitch_um>0&&d.pitch_um<100);
    valid(Array.isArray(d.shape)&&d.shape.length===2&&d.shape.every(t=>Number.isSafeInteger(t)&&t>=256&&t<=160000));
    valid(d.shape[0]*d.shape[1]<=160000000);
    valid(d.plot?.ink && Number.isSafeInteger(d.plot.block)&&d.plot.block>0);
    valid(Math.floor(d.shape[0]/d.plot.block)===d.plot.ink.height
          && Math.floor(d.shape[1]/d.plot.block)===d.plot.ink.width);
    valid(d.paths && !Array.isArray(d.paths) && typeof d.paths==='object' && keys(d).length<=256);
    each(d.paths,(k,q)=>{
      valid(/^[DSU]\d{2,4}\.\d{1,5}$/.test(k));
      valid(q && Array.isArray(q.centers) && Array.isArray(q.xyz) && q.xyz.length===q.centers.length
        && q.xyz.length>=2 && q.xyz.length<=5000 && Number.isFinite(q.length_mm) && q.length_mm>0);
      valid(q.resize_max_um===null || (Number.isFinite(q.resize_max_um)&&q.resize_max_um>=0));
      if(k[0]==='U')valid(q.evidence && q.evidence.support===null && /^[\da-f]{64}$/.test(d.trace_sha256));
      else valid(q.evidence && Number.isFinite(q.evidence.support)&& q.evidence.support>=0 && q.evidence.support<=1);
      const point=(p,n)=>Array.isArray(p)&&p.length===n&&p.every(x=>Number.isFinite(x)&&x>=0&&x<1e7);
      valid(q.xyz.every(p=>point(p,3))&&q.centers.every((p,i)=>point(p,2)&&p[0]<d.shape[1]&&p[1]<d.shape[0]
        && (k[0]==='U'||!i||p[1]>q.centers[i-1][1])));
      const r=q.refinement;
      valid(r && r.limit_voxels===2 && Number.isFinite(r.refined_bound) && r.refined_bound>=0
        && Number.isFinite(r.float32_bound) && r.float32_bound>=0 && r.float32_bound<=2
        && r.refined_bound<=r.limit_voxels+1e-8 && Array.isArray(r.xyz) && r.xyz.length<=160000
        && r.xyz.every(p=>point(p,3)) && Array.isArray(r.position) && r.position.length===r.xyz.length
        && r.position.every((x,i)=>Number.isFinite(x) && (!i||r.position[i-1]<x))
        && Array.isArray(r.original_indices) && r.original_indices.length===q.xyz.length
        && r.original_indices[0]===0 && r.original_indices[q.xyz.length-1]===r.xyz.length-1
        && r.original_indices.every((j,i)=>Number.isSafeInteger(j) && r.position[j]===i
          && r.xyz[j].every((x,k)=>x===q.xyz[i][k])),
        'The mesh refinement is missing or inconsistent. Regenerate the file with the current extractor.');
    });
    return d;
  }
  async function decode(g) {
    valid(g && Number.isSafeInteger(g.width)&&Number.isSafeInteger(g.height)
          && g.width>0 && g.width<=6000 && g.height>0 && g.height<=1200 && g.width*g.height<=2160000);
    const n=g.width*g.height;
    valid(typeof g.deflate==='string' && g.deflate.length<=n*2+100);
    if (!('DecompressionStream' in window)) throw Error('A recent browser supporting DecompressionStream is required.');
    const bytes=Uint8Array.from(atob(g.deflate),s=>s.charCodeAt(0));
    const q=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate')).getReader();
    const res=new Uint8Array(n);
    let at=0;
    for (;;) {
      const {value,done}=await q.read();
      if(done)break;
      if(at+value.length>n){await q.cancel(); throw Error('Grid exceeds declared size.');}
      res.set(value,at);
      at+=value.length;
    }
    valid(at===n);
    return res;
  }
  async function raster(g,other=null,ct=false) {
    if (plots.has(g)) return plots.get(g);
    if(other)valid(other.width===g.width&&other.height===g.height);
    const x=await decode(g),gap=other?await decode(other):null;
    const c=document.createElement('canvas'), b=document.createElement('canvas');
    c.width=b.width=g.width;c.height=b.height=g.height;
    const f=c.getContext('2d'), h=b.getContext('2d');
    const ink=f.createImageData(c.width,c.height), over=h.createImageData(c.width,c.height);
    for(let i=0;i<x.length;i++){
      const v=x[i], k=i*4;
      if(ct) {
        const a=Math.round((v+.5)*8);
        ink.data[k]=a;ink.data[k+1]=a;ink.data[k+2]=a;
      } else {
        const a=Math.min(1,Math.sqrt(Math.max(0,v-1)/143));
        ink.data[k]=v?30+223*a:10;
        ink.data[k+1]=v?43+191*a:19;
        ink.data[k+2]=v?42+155*a:21;
      }
      ink.data[k+3]=255;
      if(gap && gap[i]){
        over.data[k]=62;over.data[k+1]=211;over.data[k+2]=159;over.data[k+3]=.42*gap[i];
      }
    }
    f.putImageData(ink,0,0);
    if(gap)h.putImageData(over,0,0);
    const out={base:c,over:b};
    plots.set(g,out);
    return out;
  }
  function setup(canvas) {
    const bounds=canvas.getBoundingClientRect();
    const w=bounds.width,h=bounds.height;
    if(!w||!h)return null;
    const ratio=Math.min(3,window.devicePixelRatio||1);
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
    const c=canvas.getContext('2d');
    c.setTransform(canvas.width/w,0,0,canvas.height/h,0,0);
    return {c,w,h};
  }
  function pill(c,text,x,y,color,align='center'){
    c.save();
    c.font='600 11px ui-monospace, monospace';c.textAlign=align;c.textBaseline='middle';
    const width=c.measureText(text).width;
    const left=align==='left'?x:x-width/2;
    c.fillStyle='#122222';c.fillRect(left-4,y-8,width+8,17);
    c.fillStyle=color;c.fillText(text,x,y+.5);
    c.restore();
  }
  function drawPaper(){
    if(!data||!tile||scene!=='review')return;
    const scr=setup($('map'));
    if(!scr)return;
    const {w,h,c}=scr;
    const block=data.plot.block,W=tile.base.width*block,H=tile.base.height*block;
    let x0=0,y0=0,bw=W,bh=H;
    const at=+$('station').value;
    if(focused&&active) {
      const [x,y]=active.centers[at];
      bh=H*.49;bw=Math.min(W,bh*(w-20)/(h-36));
      x0=Math.max(0,Math.min(W-bw,x-bw/2));y0=Math.max(0,Math.min(H-bh,y-bh/2));
    }
    const pad=w>610?16:9;
    const s=Math.min((w-2*pad)/bw,(h-34)/bh);
    const offX=(w-bw*s)/2,offY=(h-bh*s)/2;
    const xy=([x,y])=>[offX+(x+.5-x0)*s,offY+(y+.5-y0)*s];
    mapBox={s,x0,y0,offX,offY,bw,bh};
    c.save();c.beginPath();c.rect(offX,offY,bw*s,bh*s);c.clip();
    const draw=g=>c.drawImage(g,x0/block,y0/block,bw/block,bh/block,offX,offY,bw*s,bh*s);
    c.imageSmoothingEnabled=true;c.imageSmoothingQuality='high';draw(tile.base);
    if(data.plot.gap&&$('showG').checked)draw(tile.over);
    function path(q,arm,current){
      c.save();c.beginPath();
      q.forEach((v,i)=>{const a=xy(v);if(!i)c.moveTo(...a);else c.lineTo(...a);});
      c.setLineDash(arm==='P'?[6,4]:arm==='S'?[2,4]:[]);
      c.lineCap='round';c.lineJoin='round';
      c.strokeStyle='#071317';c.lineWidth=(current?5:3.9);c.stroke();
      c.strokeStyle=colors[arm];c.lineWidth=current?3:2;c.stroke();c.restore();
    }
    if($('showP').checked)for(const ref of data.other||[])path(ref,'P',false);
    for(const arm of ['S','D','U']){
      if(!$('show'+arm).checked)continue;
      each(data.paths,(k,t)=>{if(k[0]===arm&&k!==selected)path(t.centers,arm,false);});
    }
    const showActive=active&&$('show'+selected[0]).checked;
    if(showActive) {
      if(first!==0||last!==active.xyz.length-1){
        c.save();c.globalAlpha=.32;path(active.centers,selected[0],false);c.restore();
      }
      path(active.centers.slice(first,last+1),selected[0],true);
      const [x,y]=xy(active.centers[at]);
      c.save();c.lineWidth=1;c.strokeStyle='#f9efdba8';c.setLineDash([2,4]);
      c.beginPath();c.moveTo(0,y);c.lineTo(w,y);c.stroke();c.setLineDash([]);
      c.beginPath();c.arc(x,y,6,0,7);c.fillStyle='#0c1918';c.fill();c.strokeStyle=colors[selected[0]];c.lineWidth=2.5;c.stroke();
      c.restore();
    }
    c.restore();
    c.strokeStyle='#536660';c.lineWidth=.8;c.strokeRect(offX,offY,bw*s,bh*s);
    if(!focused){
      const ids=new Set();
      for(const k of keys(data).sort((a,b)=>a===selected?-1:b===selected?1:a.localeCompare(b))){
        const q=data.paths[k];
        if(!$('show'+k[0]).checked||ids.has(q.evidence.anchor))continue;
        ids.add(q.evidence.anchor);
        const [x]=xy(q.centers[0]);
        pill(c,k.split('.')[0],Math.min(w-18,Math.max(18,x)),offY-8,colors[k[0]]);
      }
    }
    if(!active) pill(c,'No path proposed',w/2,Math.min(h-13,offY+bh*s-12),'#dbe6dd');
  }
  function renderPoint(){
    if(!active)return;
    const level=+$('units').value;
    const i=+$('station').value;
    const [a,b]=active.centers[i];
    active.xyz[i].forEach((v,n)=>label(['px','py','pz'][n],(v/2**level).toFixed(1)));
    label('uv','DS8  '+a.toFixed(1)+' × '+b.toFixed(1));
    label('readout', (i+1)+' / '+active.xyz.length);
    label('level','L'+level+' · '+(data.pitch_um*2**level).toFixed(3)+' µm');
    $('prev').disabled=i===0;$('next').disabled=i===active.xyz.length-1;
    $('startHere').disabled=i>=last;
    $('stopHere').disabled=i<=first;
    $('resetSpan').disabled=first===0&&last===active.xyz.length-1;
    drawPaper();
  }
  function trim(a,b){
    if(!active)return;
    first=a;last=b;
    const r=active.refinement;
    const count=r.original_indices[b]-r.original_indices[a]+1;
    label('trimRange','Vertices '+(a+1)+'–'+(b+1)+' of '+active.xyz.length+' · '+num(count)+' export points at level '+$('units').value);
    label('cmd','python extract.py export '+fileName()+' --keep '+selected+':'+first+':'+(last+1)+' --level '+$('units').value+' --reviewed -o selected.json');
    renderPoint();
  }
  function pick(name,idx) {
    active=data.paths[name]; selected=name;
    for(const id of ['position','inspector','zoom']) show(id,!!active);
    show('noPath',!active);show('save',!!active);show('trimming',!!active);
    $('map').toggleAttribute('data-active',!!active);
    if(!active){
      focused=false;label('level','No candidate');
      label('noPathText',data.positive_pixels?'The reference marks some intercolumn space on this segment. This is a miss.':
           'There is no supported two-sided ink corridor under the fixed settings.');
      label('cmd','No reviewed spans can be exported from this file.');
      drawPaper();return;
    }
    $('choice').value=name;
    $('show'+name[0]).checked=true;
    $('station').max=active.xyz.length-1;
    $('station').value=idx===undefined?Math.floor(active.xyz.length/2):idx;
    label('length',active.length_mm.toFixed(1)+' mm');
    label('support',name[0]==='U'?'Supplied':(100*active.evidence.support).toFixed(1)+'%');
    const q=active.resize_max_um;
    label('sensitivity',q===null?'A second resize convention leaves valid support. Verify alignment.':
      'Using full-canvas resizing instead moves a vertex by at most '+q.toFixed(2)+' µm on this path.');
    const r=active.refinement;
    label('refinement',active.xyz.length+' anchors → '+num(r.xyz.length)+' export points. Mesh error ≤ '+
      (Math.ceil(Math.max(r.refined_bound,r.float32_bound)*data.pitch_um*100)/100).toFixed(2)+' µm before any further thinning.');
    trim(0,active.xyz.length-1);
  }
  function row(parent,vals,style=''){
    const tr=document.createElement('tr');tr.className=style;
    vals.forEach((v,i)=>{ const e=document.createElement(i?'td':'th');if(!i)e.scope='row';e.textContent=v;tr.append(e); });
    parent.append(tr);
  }
  function stats(){
    const area=$('scores');area.replaceChildren();
    const description=x=>{const p=document.createElement('p');p.textContent=x;area.append(p);};
    if(data.transfer){
      label('scoreTitle','From 59 to 78 keV');
      label('scoreHelp','A candidate was detected on the second image and mapped to the 78 keV T2 surface. Positions are given in the first acquisition’s volume.');
      description('Fixed center mapping. Check the original ink, correspondence and full CT span before assigning winding evidence.');
      if(data.compared)for(const mode of ['straight','dynamic']){
        const samples=data.compared[mode].mask_samples;
        const count=k=>samples.reduce((n,x)=>n+x[k],0);
        description((mode==='dynamic'?'Dynamic':'Straight')+' · '+num(count('gap'))+' of '+num(count('n'))+' row centers in a gap. Unknown or ignored '+num(count('unknown')+count('ignored'))+'.');
      }
      return;
    }
    if(!data.scores){
      label('scoreTitle','Geometry check');
      label('scoreHelp',data.example==='transfer/w116117'?'One of two earlier proposals overlapped this detection. The earlier lines are predictions.':'No aligned gap reference was used on this render.');
      description('Each continuous part passed interpolation checks on the supplied mesh. A valid coordinate can still belong to the wrong sheet.');
      const broken=data.discontinuities||[];
      description('Volume '+data.volume+' · '+keys(data).length+' continuous parts · '+broken.length+' split or incomplete tracks.');
      return;
    }
    label('scoreTitle',data.pairs?'Matched rows':'All sampled rows');
    label('scoreHelp',data.pairs?'One sample per integer image row where all three corresponding paths overlap. Measurements use the full segment, independent of the selected path.':'Each path contributes its own integer rows. The methods can cover different spans. An empty reference is inconclusive.');
    const table=document.createElement('table');
    const head=table.createTHead(), body=table.createTBody(), tr=head.insertRow();
    for(const t of ['Method','Rows','In gap','Other','Ink','Unknown']){
      const th=document.createElement('th');th.scope='col';th.textContent=t;tr.append(th);
    }
    for(const arm of ['P','S','D']){
      const records=data.pairs?data.pairs.map(r=>r[arm]):data.scores[arm];
      const sum=k=>records.reduce((a,t)=>a+t[k],0);
      row(body,[{P:'Published',S:'Straight',D:'Dynamic'}[arm],...[sum('n'),sum('gap'),sum('white'),sum('ink'),sum('unknown')+sum('ignored')].map(num)],arm==='D'?'emphasis':'');
    }
    area.append(table);
    description('Other counts white space outside the gap. Unknown includes ignored stroke edges. The reference comes from nerln’s T2 maps.');
  }
  async function activate(index,track,station){
    const token=++task;
    error();note('');show('loading',true);
    try {
      const d=validate(items[index]);
      const plot=await raster(d.plot.ink,d.plot.gap);
      if(token!==task)return;
      data=d;tile=plot;focused=false;$('paper').value=index;
      const isParis=d.example==='transfer/w116117';
      label('paperTitle',d.name||d.segment);
      label('paperTag',(d.variant||'Local file')+' · '+d.volume);
      const develop=d.example?.endsWith('/w018');
      label('paperText',d.example==='t2/w023'?'Follow the spaces between columns of writing, then check them against the published gap labels.':
       d.transfer?'Inspect a 59 keV proposal on the 78 keV mesh. Coordinates refer to the displayed volume.':
       develop?'Development segment. Its results are kept separate from the held-out study.':
       isParis?'Transfer check. The pink paths come from the earlier layout-constraints study.':
       d.example?.startsWith('t2/')?'Compare the detector with the T2 reference map on this held-out segment.':
       d.example?.startsWith('samples/')?'These primary-render paths have their own geometry. T2 labels do not apply.':
       'Inspect candidate geometry. No independent gap reference is loaded for this segment.');
      label('cell',d.plot.block+' × '+d.plot.block+' px per cell · bright ink density');
      label('scale',d.shape[1]+' × '+d.shape[0]+' DS8');
      $('map').setAttribute('aria-label',(d.name||d.segment)+', '+d.variant+'. '+keys(d).length+' continuous proposals. The inspector reports the selected vertex.');
      const count=keys(d).length;
      show('layerP',Boolean(d.other?.length));show('layerG',!!d.plot.gap);
      label('otherKey',isParis?'Previous':'Published');
      for(const k of ['D','S','U']){
        show('layer'+k,(k==='U')===Boolean(d.trace_sha256));
        $('show'+k).disabled=!keys(d).some(q=>q[0]===k);
      }
      $('showU').checked=Boolean(d.trace_sha256);
      $('showD').checked=keys(d).some(q=>q[0]==='D');$('showS').checked=false;
      $('showG').checked=!!d.plot.gap;$('showP').checked=!!d.other?.length;
      $('choice').replaceChildren();keys(d).forEach(k=>opt($('choice'),k,optionName(k)));
      $('units').value='0';$('zoom').setAttribute('aria-pressed','false');label('zoom','Focus');
      pick(track && has(d.paths,track)?track:count?keys(d)[0]:null,station);
      stats();
    } catch (e) {
      if(token===task){error('Could not open this dataset. '+e.message);$('paper').value=items.indexOf(data);}
    } finally { if(token===task)show('loading',false); }
  }
  function fileName(){return data.segment+'.review.json';}
  function save() {
    const blob=new Blob([JSON.stringify(data)],{type:'application/json'});
    const url=URL.createObjectURL(blob), a=document.createElement('a');
    a.href=url;a.download=fileName();a.click();window.setTimeout(()=>URL.revokeObjectURL(url),2000);
    note('Saved a candidate file. Inspect the sheet and use the local exporter only for verified ranges.');
  }
  async function loadLocal(file){
    if(!file)return;
    try{
      error();valid(file.size>5&&file.size<=16*1024*1024,'Choose a proposal JSON of up to 16 MB.');
      const t=validate(JSON.parse(await file.text()));
      const {schema,segment,volume,paths,pitch_um,coordinate_space,shape,image_sha256,plot}=t;
      const local={schema,segment,volume,paths,pitch_um,coordinate_space,shape,image_sha256,
        variant:'Local file',plot:{ink:plot.ink,block:plot.block},other:[]};
      for(const k of ['canvas','mesh_shape','mesh_scale','discontinuities','geometry_sha256','transfer','data_credit','trace_sha256']){
        if(t[k])local[k]=t[k];
      }
      await raster(plot.ink);
      const pos=items.findIndex(i=>i.variant==='Local file');
      const i=pos<0?items.length:pos;
      items[i]=local;
      if(pos>=0)$('paper').options[i].remove();
      opt($('paper'),i,'Local · '+segment);
      switchTo('review'); await activate(i); note('Loaded locally. No upload or comparison labels.');
    }catch(e){error('Local file not loaded. '+e.message);}
    finally{$('loadfile').value='';}
  }
  function locate(e) {
    if(!active||!mapBox)return;
    const {s,x0,y0,offX,offY,bw,bh}=mapBox;
    const pos=$('map').getBoundingClientRect(),x=(e.clientX-pos.left-offX)/s,y=(e.clientY-pos.top-offY)/s;
    if(x<0||y<0||x>bw||y>bh)return;
    let distance=Infinity,id,idx;
    const probe=[x+x0-.5,y+y0-.5];
    each(data.paths,(k,t)=>{
      if(!$('show'+k[0]).checked)return;
      t.centers.forEach((q,i)=>{
        const d=toLinear(q,probe);
        if(d<distance){distance=d;id=k;idx=i;}
      });
    });
    if(id)pick(id,idx);
  }
  function drawSlice(){
    if(!slice||scene!=='sections')return;
    const scr=setup($('cross'));
    if(!scr)return;
    const {w,h,c}=scr;
    const {grid,vals}=slice;
    const x=grid.base.width,y=grid.base.height;
    const s=Math.min((w-26)/x,(h-42)/y);
    const ox=(w-x*s)/2,oy=(h-y*s)/2;
    c.imageSmoothingEnabled=false;
    c.drawImage(grid.base,ox,oy,x*s,y*s);
    const a=ox+4,b=Math.min(h-6,oy+y*s+13),u=s*100/9.596;
    c.fillStyle='#fffbec';c.fillRect(a,b-2,u,2.4);
    if($('markers').checked){
      for(const k of ['S','D']){
        const [i,j]=vals[k],cx=ox+(i-vals.origin[0]+.5)*s,cy=oy+(j-vals.origin[1]+.5)*s;
        c.save();c.beginPath();
        if(k==='S')c.rect(cx-9,cy-9,18,18);else c.arc(cx,cy,5,0,Math.PI*2);
        c.strokeStyle='#101b1c';c.lineWidth=4.5;c.stroke();
        c.strokeStyle=colors[k];c.lineWidth=2.4;c.stroke();
        c.restore();
      }
    }
  }
  async function section(){
    const token=++ctTask;
    try{
      const k=$('ctSite').value,i=+$('ctIndex').value;
      const vals=examples.ct[k][i];
      const grid=await raster(vals.image,null,true);
      if(token!==ctTask)return;
      slice={grid,vals};
      const sep=toLinear(vals.S,vals.D)*9.596;
      label('ctCount',(i+1)+' / 8');
      $('ctPrev').disabled=i===0;$('ctNext').disabled=i===7;
      label('ctZ','Z '+vals.S[2].toFixed(2));
      label('separation',sep.toFixed(1)+' µm');
      label('ctComment',(sep<.001?'Both proposals occupy the same position. ':'Marker distance measures spatial disagreement. Neither marker identifies ground truth. ')+
        (Math.min(...vals.coherence)<.15?'Local direction here has low coherence.':'Inspect the surrounding layers before deciding.'));
      $('ctTable').replaceChildren();
      for(const key of ['D','S'])row($('ctTable'),[key==='D'?'Dynamic':'Straight',...vals[key].slice(0,2).map(t=>t.toFixed(2))]);
      $('cross').setAttribute('aria-label','Axial CT intensity chart at '+k+', station '+(i+1)+'. Distance '+sep.toFixed(1)+' micrometers.');
      drawSlice();
    }catch(e){if(token===ctTask)error('Could not render CT data. '+e.message);}
  }
  function navigate(){
    const id=location.hash.substring(1);
    scene=id==='profiles'?'sections':ctxViews.includes(id)?id:'review';
    for(const k of ctxViews)show(k,k===scene);
    for(const el of document.querySelectorAll('nav a')){
      if(el.hash==='#'+scene)el.setAttribute('aria-current','page');
      else el.removeAttribute('aria-current');
    }
    note('');error();
    if(scene==='review')drawPaper();
    if(scene==='scans')loadPair();
    if(scene==='sections'){
      section(); loadCut();
      if(id==='profiles')requestAnimationFrame(()=>{
        if(location.hash==='#profiles')$('profiles').scrollIntoView();
      });
    }
  }
  function switchTo(k) {
    history.replaceState(null,'','#'+k);
    navigate();
    window.scrollTo(0,0);
  }
  async function returnToPath(){
    const code=$('ctSite').value, key='D0'+code[1]+'.1';
    const j=items.findIndex(v=>v.example==='samples/w023');
    const chosen=examples.ct[code][+$('ctIndex').value].D;
    let dist=Infinity,index=0;
    items[j].paths[key].xyz.forEach((v,i)=>{
      const p=Math.abs(v[2]-4*chosen[2]);if(p<dist){dist=p;index=i;}
    });
    switchTo('review');await activate(j,key,index);
    note('Showing the nearest sampled path vertex in Z. CT stations interpolate between these vertices.');
  }
  function scrub(id,prev,next,fn){
    const range=$(id);range.addEventListener('input',fn);
    $(prev).addEventListener('click',()=>{range.stepDown();fn();});
    $(next).addEventListener('click',()=>{range.stepUp();fn();});
  }
  items.forEach((d,i)=>opt($('paper'),i,d.name+' · '+d.variant));
  Object.keys(examples.ct).forEach(id=>opt($('ctSite'),id,id+' · Slab '+id[0]+', gap '+id[1]));
  $('ctSite').value='A2';$('ctIndex').value='5';
  $('ctSite').addEventListener('change',section);
  $('markers').addEventListener('change',drawSlice);
  $('ctJump').addEventListener('click',e=>{e.preventDefault();returnToPath();});
  $('openW23').addEventListener('click',()=>{switchTo('review');activate(0);});
  $('paper').addEventListener('change',()=>activate(+$('paper').value));
  $('choice').addEventListener('change',()=>pick($('choice').value));
  $('units').addEventListener('change',()=>{if(active)trim(first,last);});
  $('startHere').addEventListener('click',()=>trim(+$('station').value,last));
  $('stopHere').addEventListener('click',()=>trim(first,+$('station').value));
  $('resetSpan').addEventListener('click',()=>trim(0,active.xyz.length-1));
  for(const k of ['D','S','P','G','U'])$('show'+k).addEventListener('change',drawPaper);
  $('zoom').addEventListener('click',()=>{
    focused=!focused;
    $('zoom').setAttribute('aria-pressed',String(focused));
    label('zoom',focused?'Full map':'Focus');
    drawPaper();
  });
  $('map').addEventListener('click',locate);
  $('save').addEventListener('click',save);
  $('open').addEventListener('click',()=>$('loadfile').click());
  $('loadfile').addEventListener('change',e=>loadLocal(e.target.files[0]));
  scrub('station','prev','next',renderPoint);
  scrub('ctIndex','ctPrev','ctNext',section);
  window.addEventListener('hashchange',()=>{navigate();window.scrollTo(0,0);});
  for(const link of document.querySelectorAll('a[href^="#"]:not(.skip):not(#ctJump)')){
    link.addEventListener('click',e=>{
      const k=link.hash.slice(1);
      if(ctxViews.includes(k)||k==='profiles'){e.preventDefault();switchTo(k);}
    });
  }
  let loadedPair=null,changingPair=0;
  function showPair(){
    if(scene!=='scans'||!loadedPair||loadedPair.id!==$('duoPaper').value)return;
    const {id,group,a,b}=loadedPair;
    const first=items[group.base],alone=id==='w013',method=$('duoMode').value==='methods';
    const arm=$('duoPath').value;
    const d=alone?items[group.proposal]:first;
    const type=arm==='S'?'Straight':'Dynamic';
    const before=alone?'No first path':'Projection';
    const q=group.stats,r=q.registration,out=$('duoData');
    const enable=$('duoLines').checked;
    const size=$('duoWidth').value;
    function plot(canvas,tile,grid,px,showEarlier,showChosen,overlay){
      const ctx=setup(canvas);
      if(!ctx)return;
      const {c,w,h}=ctx;
      // The visible intersection has one fixed parameter grid in both panes.
      const W=Math.min(a.base.width*first.plot.block,b.base.width*group.image.block/q.ratio);
      const H=Math.min(a.base.height*first.plot.block,b.base.height*group.image.block/q.ratio);
      const scale=Math.min((w-24)/W,(h-18)/H),x0=(w-W*scale)/2,y0=(h-H*scale)/2;
      const image=g=>c.drawImage(g,0,0,W*px/grid.block,H*px/grid.block,x0,y0,W*scale,H*scale);
      c.imageSmoothingEnabled=true;c.imageSmoothingQuality='high';image(tile.base);
      if(overlay)image(a.over);
      c.save();c.beginPath();c.rect(x0,y0,W*scale,H*scale);c.clip();
      const line=(path,label)=>{
        c.beginPath();
        path.forEach(([x,y],i)=>{
          const u=x0+(x+.5)*scale,v=y0+(y+.5)*scale;
          if(i)c.lineTo(u,v);else c.moveTo(u,v);
        });
        c.lineCap='round';c.lineJoin='round';
        c.setLineDash(label==='P'?[5,4]:[]);
        c.strokeStyle='#071614';c.lineWidth=w<410?3.5:4.7;c.stroke();
        c.strokeStyle=colors[label];c.lineWidth=w<410?1.7:2.4;c.stroke();
      };
      if(enable&&showEarlier&&!alone)for(const chain of first.other)line(chain,'P');
      if(enable&&showChosen)each(d.paths,(k,v)=>{if(k[0]===arm)line(v.centers,arm);});
      c.restore();
    }
    plot($('duoA'),a,first.plot,1,true,!method,method);
    plot($('duoB'),method?a:b,method?first.plot:group.image,method?1:q.ratio,!method,true,method);
    label('duoTag','PHerc. 1667 · '+id.toUpperCase()+' · '+(id==='w018'?'development':'held out'));
    label('duoHeading',method?'The same image, two methods':'One sheet, two scans');
    label('duoIntro',method?(alone?'The second acquisition supplies a candidate missed in the first.':'The green bands mark the reference gaps. Both plots use the same density grid.'):
      (alone?'The 59 keV detector found a candidate on a segment missed at 78 keV. Check it in both views.':
             'Paths were chosen at 78 keV. The other scan tests how much predicted ink lies along them.'));
    label('capA',method?before:'78 keV · April model');
    label('capB',method?type+(alone?' from 59 keV':''):'59 keV · July model');
    label('kindA',method?'78 keV':'Original grid');
    label('kindB',method?'78 keV':'Aligned grid');
    $('duoA').setAttribute('aria-label',d.name+', '+$('capA').textContent+'. '+$('duoIntro').textContent);
    $('duoB').setAttribute('aria-label',d.name+', '+$('capB').textContent+'. '+$('duoIntro').textContent);
    label('duoScale',method?'Green · reference gap':'Same extent · pooled ink density');
    label('duoLegend',!enable?'Lines hidden':(alone?'':'Dashed · projection     ')+(arm==='D'?'Amber · dynamic':'Blue · straight'));
    show('widthControl',!alone);
    label('alignValue',num(r.n)+' cells passed the foreground check on '+id.toUpperCase()+'. Correlation was '+
      r.correlations.center.toFixed(3)+' at the specified alignment and '+
      (r.correlations.center-r.margin).toFixed(3)+' for the strongest shifted control.');
    const thead=$('duoThead');thead.replaceChildren();out.replaceChildren();
    const header=thead.insertRow();
    const cols=alone?['Path','Rows','Gap','Ink','Unknown']:['Gap','Used','Published','Straight','Dynamic'];
    for(const word of cols){const c=document.createElement('th');c.scope='col';c.textContent=word;header.append(c);}
    if(alone){
      const scores=q.other.dynamic.mask_samples[0];
      label('duoStatTitle','One new candidate');
      label('duoHelp','No path was detected in the first image, so there is no matched three-way comparison.');
      label('duoCaption','Where the transferred lines land in the 78 keV labels');
      for(const [key,mode] of [['S','straight'],['D','dynamic']]){
        const v=q.other[mode].mask_samples[0];
        row(out,[key==='S'?'Straight':'Dynamic',num(v.n),num(v.gap),num(v.ink),num(v.unknown+v.ignored)],arm===key?'emphasis':'');
      }
      label('duoTake',num(scores.gap)+' of '+num(scores.n)+' sampled rows are in the labeled gap. The other '+num(scores.unknown)+' are unknown.');
      label('duoDetails','These lines originated in the second image. We mapped them to the first image’s grid and lifted them on its 2.399 µm mesh. The label map and surface come from that first acquisition.');
    } else {
      const width=q.test.radii[size],all=width.total;
      const pc=x=>x==null?'–':(x*100).toFixed(2)+'%';
      const line=(name,v,style='')=>row(out,[name,num(v.retained)+' / '+num(v.rows),
        ...['P','S','D'].map(k=>pc(v.outcomes[k].fraction))],style);
      label('duoStatTitle','Bright pixels at 59 keV');
      label('duoHelp','Lower means less predicted ink in the tested strip. A quiet area may also be damage.');
      label('duoCaption','Mean bright fraction on common rows · ±'+Number(size).toFixed(2)+' mm');
      width.sites.forEach((v,i)=>line(i+1,v));
      line('All',all,'emphasis');
      label('duoTake',type+' paths average '+pc(all.outcomes[arm].fraction)+' versus '+pc(all.outcomes.P.fraction)+
        ' for the projection on '+num(all.retained)+' shared rows. We excluded '+num(all.rows-all.retained)+' rows with incomplete support.');
      label('duoDetails','Each strip must have at least 90% observed material for every method. We average row fractions at intensity 135 or above. The primary test uses ±0.50 mm. The strips share physical paper and nearby rows are correlated.');
    }
    label('reviewPair','Inspect '+type.toLowerCase()+' path ↗');
  }
  async function loadPair(){
    const token=++changingPair;
    const id=$('duoPaper').value,group=examples.dual[id],first=items[group.base];
    try{
      error();$('duoPanel').setAttribute('aria-busy','true');
      const [a,b]=await Promise.all([raster(first.plot.ink,first.plot.gap),raster(group.image.ink)]);
      if(token!==changingPair)return;
      loadedPair={id,group,a,b};showPair();
    }catch(e){if(token===changingPair)error('Could not show both scans. '+e.message);}
    finally{if(token===changingPair)$('duoPanel').removeAttribute('aria-busy');}
  }
  $('duoPaper').addEventListener('change',loadPair);
  for(const name of ['duoPath','duoMode','duoLines','duoWidth'])$(name).addEventListener('change',showPair);
  $('reviewPair').addEventListener('click',async()=>{
    const k=$('duoPaper').value,group=examples.dual[k],which=$('duoPath').value;
    switchTo('review');await activate(k==='w013'?group.proposal:group.base,which+'01.1');
    $('showD').checked=which==='D';$('showS').checked=which==='S';drawPaper();
  });
  const obs=new ResizeObserver(()=>{drawPaper();drawSlice();showPair();});
  // Along-track sections sample the old chord. Its normal component of
  // displacement is signed. The independently bounded 3D error is unsigned.
  let loadedCut,changingCut=0;
  const cutName=key=>{
    const [page,kind]=key.split('/');
    const name={P:'Published',S:'Straight',D:'Dynamic'}[kind];
    return page.toUpperCase()+' · '+name+(page==='w013'?' transfer':' · gap 1');
  };
  function drawCut(){
    if(!loadedCut||scene!=='sections')return;
    const {rec,grid,key}=loadedCut;
    if(key!==$('cutPaper').value)return;
    const scr=setup($('cut')); if(!scr)return;
    const {w,h,c}=scr,at=+$('cutIndex').value;
    const n=rec.samples, rows=rec.image.height, mm=rec.step_um/1000;
    const width=Math.min(n,w/h*rows*rec.pitch_um/rec.step_um);
    const start=Math.max(0,Math.min(n-width,at+.5-width/2));
    const a=Math.max(0,Math.floor(start)-1),b=Math.min(n-1,Math.ceil(start+width));
    const x=i=>(i+.5-start)*w/width;
    const level=values=>i=>h*(.5+values[i]/rec.pitch_um/rows);
    const y=level(rec.after_normal_um),ref=level(rec.normal_um);
    const segment=(x0,y0,x1,y1)=>{c.beginPath();c.moveTo(x0,y0);c.lineTo(x1,y1);c.stroke();};
    const here=x(at),dy=rec.chord_surface_um[at];
    c.drawImage(grid.base,start,0,width,rows,0,0,w,h);
    const grad=c.createLinearGradient(0,0,0,h);
    grad.addColorStop(0,'#0009');grad.addColorStop(.21,'#0000');grad.addColorStop(.8,'#0000');grad.addColorStop(1,'#0008');
    c.fillStyle=grad;c.fillRect(0,0,w,h);
    c.lineWidth=1.5;c.strokeStyle='#f6faf8';
    for(const d of rec.vertex_mm)segment(x(d/mm),0,x(d/mm),13);
    const stroke=color=>{
      c.lineWidth=4;c.strokeStyle='#051412d9';c.stroke();
      c.lineWidth=2;c.strokeStyle=color;c.stroke();
    };
    if($('through').checked){
      c.save();c.setLineDash([6,5]);c.beginPath();c.moveTo(0,h/2);c.lineTo(w,h/2);stroke(colors.S);c.restore();
    }
    if($('follow').checked){
      c.beginPath();c.moveTo(x(a),y(a));
      for(let j=a+1;j<=b;j++)c.lineTo(x(j),y(j));
      stroke(colors.D);
    }
    if($('target').checked){
      c.save();c.setLineDash([2,4]);c.beginPath();c.moveTo(x(a),ref(a));
      for(let j=a+1;j<=b;j++)c.lineTo(x(j),ref(j));
      stroke('#75f3c9');c.restore();
    }
    c.lineWidth=1;c.strokeStyle='#fff9';segment(here,0,here,h);
    if($('follow').checked){
      c.lineWidth=2;c.strokeStyle='#111f1c';c.fillStyle=colors.D;
      c.beginPath();c.arc(here,y(at),4,0,2*Math.PI);c.fill();c.stroke();
    }
    const bar=250/rec.pitch_um*h/rows;
    c.lineWidth=2;c.strokeStyle='#fff';segment(16,h-13,16+bar,h-13);
    pill(c,'250 µm',16,h-28,'#fff','left');
    pill(c,'s '+(mm*at).toFixed(2)+' mm',Math.min(w-55,Math.max(here,55)),28,'#fbfff7');
    label('cutBounds',(Math.max(0,start-.5)*mm).toFixed(2)+'–'+(Math.min(n-1,start+width-.5)*mm).toFixed(2)+' mm');
    label('cutCount',(at*mm).toFixed(2)+' mm');
    label('cutGap','3D offset '+dy.toFixed(2)+' → '+rec.after_um[at].toFixed(2)+' µm');
    $('cutIndex').setAttribute('aria-valuetext',(at*mm).toFixed(2)+' millimeters along the chord. Original offset '+dy.toFixed(2)+' micrometers, refined '+rec.after_um[at].toFixed(2)+'.');
    $('cutPrev').disabled=at===0;$('cutNext').disabled=at===n-1;
    $('cut').setAttribute('aria-label',cutName(key)+'. CT intensities along the original chords, centered near '+
        (at*mm).toFixed(2)+' millimeters. Normal offset '+rec.normal_um[at].toFixed(2)+' micrometers.');
    loadedCut.pick=xx=>Math.max(0,Math.min(n-1,Math.round(start-.5+width*xx/w)));
    drawDistance(rec,at,start,width);
  }
  function drawDistance(rec,at,start,width){
    const screen=setup($('cutError'));if(!screen)return;
    const {w,h,c}=screen,top=Math.ceil(rec.max_observed_um/10)*10;
    const xp=k=>62+k*(w-76)/(rec.samples-1),yp=d=>h-18-d/top*(h-33);
    const line=(x,y,u,v,col,size=1)=>{
      c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.strokeStyle=col;c.lineWidth=size;c.stroke();
    };
    c.font='11px ui-monospace, monospace';c.textAlign='right';c.textBaseline='middle';
    for(const d of [top,top/2,0]){
      line(xp(0),yp(d),w-14,yp(d),'#354947');
      c.fillStyle='#cee1d6';c.fillText(String(d)+' µm',53,yp(d));
    }
    c.fillStyle='rgba(185,221,214,.13)';c.fillRect(xp(start),7,xp(width)-xp(0),h-17);
    for(const [array,col] of [[rec.chord_surface_um,colors.S],[rec.after_um,colors.D]]){
      c.strokeStyle=col;c.lineWidth=1.5;
      c.beginPath();array.forEach((v,i)=>c.lineTo(xp(i),yp(v)));c.stroke();
    }
    line(xp(at),7,xp(at),h-10,'#fff',1.25);
    $('cutError').setAttribute('aria-label','3D distance, original in blue, refined in amber. Largest sampled offsets '+
      rec.max_observed_um.toFixed(2)+' and '+Math.max(...rec.after_um).toFixed(2)+' micrometers. The slider follows both curves.');
    loadedCut.seek=xx=>Math.round(Math.max(0,Math.min(1,(xx-62)/(w-76)))*(rec.samples-1));
  }
  function jumpToMax(){
    const {rec}=loadedCut;
    $('cutIndex').value=rec.chord_surface_um.indexOf(Math.max(...rec.chord_surface_um));
    drawCut();
  }
  async function loadCut(){
    const token=++changingCut;
    const key=$('cutPaper').value,rec=examples.profiles[key];
    try{
      $('cutPanel').setAttribute('aria-busy','true');
      const grid=await raster(rec.image,null,true);
      if(token!==changingCut)return;
      const changed=loadedCut?.key!==key;loadedCut={key,rec,grid};
      $('cutIndex').max=rec.samples-1;
      label('cutSpan',num(rec.samples)+' samples · '+(rec.chord_um/1000).toFixed(2)+' mm');
      label('cutTitle',rec.max_observed_um.toFixed(2)+' µm peak error');
      label('cutNote',cutName(key)+' · '+rec.points+' original vertices.');
      const caution=key.endsWith('/P')?' The earlier method supplied 2D coordinates. This is our test lift and sampling of them.':'';
      label('cutText','The largest sampled distance between the chords and the lifted curve is '+
        rec.max_observed_um.toFixed(2)+' µm. With '+rec.new_count+' points, the continuous upper bound falls to '+
        (Math.ceil(rec.bound_um*100)/100).toFixed(2)+' µm.'+caution);
      show('cutJump',!key.endsWith('/P'));
      if(changed)jumpToMax();else drawCut();
    }catch(e){if(token===changingCut)error('Could not display profile. '+e.message);}
    finally{if(token===changingCut)$('cutPanel').removeAttribute('aria-busy');}
  }
  for(const key of Object.keys(examples.profiles))opt($('cutPaper'),key,cutName(key));
  $('cutPaper').addEventListener('change',loadCut);
  for(const k of ['through','follow','target'])$(k).addEventListener('change',drawCut);
  $('cutError').addEventListener('click',e=>{
    if(!loadedCut?.seek)return;
    $('cutIndex').value=loadedCut.seek(e.clientX-$('cutError').getBoundingClientRect().left);drawCut();
  });
  $('cutWorst').addEventListener('click',()=>{if(loadedCut)jumpToMax();});
  $('cut').addEventListener('click',e=>{
    if(!loadedCut?.pick)return;
    $('cutIndex').value=loadedCut.pick(e.clientX-$('cut').getBoundingClientRect().left); drawCut();
  });
  $('cutJump').addEventListener('click',async()=>{
    if(!loadedCut)return;
    const {rec,key}=loadedCut,[paper,type]=key.split('/');
    if(type==='P')return;
    const arc=+$('cutIndex').value*rec.step_um/1000;
    const index=rec.vertex_mm.reduce((i,x,j)=>Math.abs(x-arc)<Math.abs(arc-rec.vertex_mm[i])?j:i,0);
    const group=examples.dual[paper],i=paper==='w013'?group.proposal:group.base;
    switchTo('review');await activate(i,type+'01.1',index);
    $('showD').checked=type==='D';$('showS').checked=type==='S';drawPaper();
    note('Nearest original anchor along the CT profile, '+rec.vertex_mm[index].toFixed(2)+' mm from the start.');
  });
  scrub('cutIndex','cutPrev','cutNext',drawCut);
  const cutObserver=new ResizeObserver(drawCut);
  cutObserver.observe($('cut'));cutObserver.observe($('cutError'));
  obs.observe($('duoA'));obs.observe($('duoB'));
  obs.observe($('map'));obs.observe($('cross'));
  navigate();activate(0);
})();
