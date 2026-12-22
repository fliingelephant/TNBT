const {runs, info, checks} = __DATA__
const byId = id => document.getElementById(id)
const print = (n,digits=2) => n.toLocaleString("en-US",{maximumFractionDigits:digits})
const pct = (x,digits=3) => x==null ? "—" : (100*x).toFixed(digits)+"%"
const unit = n => n>=1e12 ? [1e12,"TFLOPs"] : n>=1e9 ? [1e9,"GFLOPs"] : n>=1e6 ? [1e6,"MFLOPs"] : n>=1e3 ? [1e3,"kFLOPs"] : [1,"FLOPs"]
const work = n => {
  const [u,s] = unit(n)
  return print(n/u)+" "+s
}
const labels = id => id.replace(/^fmo/,"FMO ").replace(/^qd/,"QD ")
const addOptions = (el,pairs,target) => {
  el.replaceChildren(...pairs.map(([v,name])=>new Option(name,v,false,v===target)))
}
const current = () => runs[byId("solver").value][byId("case").value]
const filtered = () => {
  const q = byId("search").value.toLowerCase().replace(/\s/g,"")
  return Object.values(runs[byId("solver").value]).filter(r => {
    const primary = info[r.case].ranked
    const ok = byId("scope").value==="all" || (byId("scope").value==="main")===primary
    return ok && (r.case+" "+info[r.case].title).toLowerCase().replace(/\s/g,"").includes(q)
  })
}
function selectCase(id, keepTolerance=false) {
  const row = runs[byId("solver").value][id]
  byId("case").value = id
  let level = Number(byId("tol").value)
  if(!keepTolerance || !row.tiers.some(t=>t.tolerance===level)) level=row.tolerance
  addOptions(byId("tol"),row.tiers.map(t=>[String(t.tolerance),pct(t.tolerance,0)]),String(level))
  byId("limit").value=1000
  byId("limit").disabled=!row.flops
  const scope=byId("scope").value
  if(scope!=="all" && (scope==="main")!==info[id].ranked) byId("scope").value=info[id].ranked?"main":"extra"
  paint()
}
function setSolver() {
  const id=byId("case").value
  const entries=Object.keys(runs[byId("solver").value])
  byId("search").value=""
  addOptions(byId("case"),entries.map(k=>[k,labels(k)]),id)
  byId("scope").querySelector("option[value=extra]").disabled=!entries.some(i=>!info[i].ranked)
  byId("scope").querySelector("option[value=main]").disabled=!entries.some(i=>info[i].ranked)
  selectCase(entries.includes(id)?id:entries[0],entries.includes(id))
}
function axisTicks(top) {
  const base=10**Math.floor(Math.log10(top/4 || 1))
  const step=([1,1.5,2,2.5,3,4,5,6,8,10].find(i=>base*i>=top/4) || 10)*base
  return Array.from({length:Math.max(2,Math.ceil(top/step-1e-8)+1)},(_,i)=>i*step)
}
function graph(box,top,aria,draw) {
  const el=byId(box), w=el.clientWidth,h=el.clientHeight
  const ticks=axisTicks(top), lx=Math.max(...ticks.map(t=>print(t,3).length))*7.5+14
  const end=w-9, right=end-lx, floor=h-27
  const y=n=>floor-(floor-10)*n/ticks.at(-1)
  const text=(x,y,value,anchor="middle",cls="")=>'<text x="'+x+'" y="'+y+'" class="'+cls+'" text-anchor="'+anchor+'">'+value+'</text>'
  const grid=ticks.map(t=>'<path class="grid" d="M'+lx+' '+y(t)+' H'+end+'"/>'+text(lx-9,y(t)+4,print(t,3),"end")).join("")
  el.innerHTML='<svg role="img" aria-label="'+aria+'" viewBox="0 0 '+w+' '+h+'" width="'+w+'" height="'+h+'">'+grid+draw(lx,right,floor,y,text)+'</svg>'
}
function replay() {
  const r=current(), tier=r.tiers.find(t=>t.tolerance===Number(byId("tol").value))
  const [base,label]=unit(r.flops)
  const max=Math.max(r.flops,1), cap=max*(Number(byId("limit").value)/1000)
  const steps=r.cumulative_flops.map((f,i)=>[f,(i+r.first_index)*r.dt_out]).filter(q=>q[1]<=tier.reach+1e-8)
  const through=steps.filter(q=>q[0]<=cap+1e-8)
  const [at,reach]=through.at(-1)||[0,0]
  byId("used").value=work(r.flops?cap:0)
  byId("limit").setAttribute("aria-valuetext",byId("used").value)
  const name=byId("solver").value
  const methods={
    "Reference solver":["CCTEMPO with TNBT","Polaron approximation"],
    "6.2 Sol Max":["Sparse HEOM","Truncated spin ladder"],
    "agy":["Three-band HEOM","Polaron TCL2"],
  }
  const method=methods[name]?.[r.unit==="fs"?0:1]
  byId("finding").textContent=info[r.case].title+"  ·  "+(method?method+"  ·  ":"")+
    (reach+1e-8>=r.t_max?"Full duration reached":"Reached "+print(reach)+" of "+print(r.t_max)+" "+r.unit)+" at "+pct(tier.tolerance,0)+" tolerance."
  const stats=[["Reach at limit",print(reach)+' <small>/ '+print(r.t_max)+' '+r.unit+'</small>'],
               ["Work at reach",work(at)],["Max error · recorded",pct(r.max_error)],
               ["Worst sample",r.worst_time==null?"—":print(r.worst_time)+' <small>'+r.unit+'</small>']]
  byId("headline").innerHTML=stats.map(([s,v])=>'<div class="stat"><div class="quiet">'+s+'</div><strong>'+v+'</strong></div>').join("")
  byId("reachNote").textContent="Duration in "+r.unit+" · cumulative "+label+" · "+pct(tier.tolerance,0)+" tolerance"
  if(!r.samples) {
    byId("reachChart").textContent="No valid output samples were recorded."
    return
  }
  graph("reachChart",r.t_max,"Consecutive valid time in "+r.unit+" versus "+label,(left,width,bottom,y,text)=>{
    const x=v=>left+width*v/max
    let line="M"+left+" "+bottom
    for(const [cost,t] of steps) line+=" H"+x(cost)+" V"+y(t)
    line+=" H"+x(max)
    const n=width<295?3:4
    let svg=Array.from({length:n+1},(_,i)=>text(x(max*i/n),bottom+19,print(max*i/n/base,2),i===0?"start":i===n?"end":"middle")).join("")
    svg+='<path d="'+line+'" fill="none" stroke="#bfc8d6" stroke-width="2"/>'
    svg+='<clipPath id="workClip"><rect x="0" y="0" width="'+(x(cap)+1)+'" height="'+(bottom+6)+'"/></clipPath>'
    svg+='<path d="'+line+'" clip-path="url(#workClip)" stroke="var(--blue)" fill="none" stroke-width="2.3"/>'
    if(cap<max)svg+='<path d="M'+x(cap)+' 9 V'+bottom+'" stroke="#747e8f" stroke-dasharray="3 4"/>'
    return svg+'<circle cx="'+x(cap)+'" cy="'+y(reach)+'" r="4" fill="var(--blue)" stroke="white" stroke-width="1.5"/>'
  })
}
function bars(){
  const chosen=current(),main=info[chosen.case].ranked
  const rows=Object.values(runs[byId("solver").value]).filter(r=>info[r.case].ranked===main && r.max_error!=null)
  const top=Math.max(.001,...rows.map(row=>100*row.max_error))
  byId("errTitle").textContent=main?"Maximum error by scored case":"Maximum error by array size"
  byId("errNote").textContent="Percent of the case scale · all recorded samples"
  if(!rows.length) {
    byId("errChart").textContent="No recorded errors."
    byId("summary").textContent=""
    return
  }
  graph("errChart",top*1.16,"Maximum normalized error in percent",(left,width,bottom,y,text)=>{
    const band=width/rows.length, bar=Math.min(65,band*.56)
    return rows.map((r,i)=>{
      const cx=left+band*(i+.5), ht=y(r.max_error*100)
      const name=width<335? r.case.toUpperCase().replace("FMO","F").replace("QD","Q"):labels(r.case)
      const color=r.case===chosen.case?"var(--blue)":"#c7d0dc"
      const tag='<rect x="'+(cx-bar/2)+'" width="'+bar+'" height="'+(bottom-ht)+'" y="'+ht+'" fill="'+color+'"><title>'+labels(r.case)+' · '+pct(r.max_error)+'</title></rect>'
      return tag+text(cx,bottom+19,name)+text(cx,ht-6,print(r.max_error*100,2),"middle","bold")
    }).join("")
  })
  byId("summary").textContent=main ? "FMO uses population error. QD uses the phonon-free Dicke peak as its scale." : "Diagnostic cases use different time grids and have no effect on the score."
}
function table(){
  const rows=filtered()
  byId("export").disabled=rows.length===0
  byId("runs").innerHTML=rows.map(r=>{
    const v=print(r.reach)+" / "+print(r.t_max)+" "+r.unit
    return '<tr aria-selected="'+(r.case===current().case)+'"><td><button data-id="'+r.case+'">'+labels(r.case)+'</button></td>'+
    '<td><span class="rail"><i style="width:'+(100*r.reach/r.t_max)+'%"></i></span>'+v+'</td>'+
    '<td data-label="Grid">'+print(r.dt_out)+' '+r.unit+'</td><td data-label="Error">'+pct(r.max_error)+'</td>'+
    '<td data-label="At reach">'+work(r.flops_at_reach)+'</td><td data-label="Total">'+print(r.flops,0)+'</td></tr>'
  }).join("") || '<tr><td colspan="6">No matching runs. Clear the filter or select another solver.</td></tr>'
  byId("foot").textContent="Rows show the recorded run at each case’s primary tolerance. Select a case to replay its work above."
}
function comparison() {
  const r=current(), a=info[r.case], level=Number(byId("tol").value)
  const ids=a.ranked?Object.keys(info).filter(k=>info[k].ranked&&info[k].task===a.task):[r.case]
  const entries=[]
  for(const [name,data] of Object.entries(runs)){
    const v=data[r.case]
    if(!v || v.dt_out!==r.dt_out || v.t_max!==r.t_max || v.budget!==r.budget)continue
    const tier=v.tiers.find(t=>t.tolerance===level)
    if(!tier)continue
    const group=ids.map(k=>data[k])
    const valid=group.every(x=>x && x.budget===info[x.case].budget && x.dt_out===info[x.case].dt_out && x.t_max===info[x.case].t_max && x.tiers.some(t=>t.tolerance===level))
    let coverage=-1, cost=0
    if(valid){
      coverage=0
      for(const c of group){
        const t=c.tiers.find(q=>q.tolerance===level)
        coverage+=t.reach/c.t_max
        cost+=t.flops_at_reach
      }
      coverage/=group.length
    }
    entries.push({name,v,tier,coverage,cost})
  }
  entries.sort((x,y)=>y.coverage-x.coverage || (x.coverage===1?x.cost-y.cost:0))
  byId("cohort").textContent=labels(r.case)+" · solver comparison"
  byId("cohortLabel").textContent=pct(level,0)+" · "+work(r.budget)+" per case"
  byId("extent").textContent=a.ranked?"Task reach":"Grid"
  byId("amount").textContent=a.ranked?"Task work":"Samples"
  byId("players").innerHTML=entries.map(({name,v,tier,coverage,cost})=>{
    const whole=coverage<0?"—":pct(coverage,1)
    const total=coverage===1?work(cost):"—"
    return '<tr aria-selected="'+(name===byId("solver").value)+'"><td><button data-method="'+name+'">'+name+'</button></td><td>'+(a.ranked?whole:print(v.dt_out)+" "+v.unit)+
      '</td><td data-label="'+byId("amount").textContent+'">'+(a.ranked?total:print(v.samples))+'</td><td data-label="Reach">'+print(tier.reach)+' / '+print(v.t_max)+' '+v.unit+
      '</td><td data-label="Work">'+work(tier.flops_at_reach)+'</td><td data-label="Error">'+pct(v.max_error)+'</td></tr>'
  }).join("")
  byId("refWarning").textContent= a.ranked ? "Rank by mean reach across "+ids.length+" cases. At full reach, lower total work wins. "+(a.task==="fmo-transfer"?"The published DAMPF data differ from the 300 K target by up to 1.09 percentage points.":"Only consecutive valid bins count.") : "This size is a diagnostic. It has no effect on task scores."
}
function paint(){
  const r=current(),i=info[r.case], audit=checks[r.case]
  const lines=Object.entries(audit.checks).map(([s,v])=>[s.replace(/^g50_n[0-9]+_/,"Comb ").replace(/\.npz$/,"").replace(/_gdef/," rescaled").replace(/phys_g50_n[0-9]+_/,"Comb variant ").replace(/qd12_hs_full_b36_dt0p1/,"Comb · rank 36 · 0.1 ps"),pct(v.max_error)])
  byId("stamp").textContent=(i.ranked?"Scored case":"Diagnostic only")+" · "+work(r.budget)+" budget"
  byId("detail").innerHTML='<div><h2>'+labels(r.case)+' protocol</h2><p id="modelText"></p><code id="command"></code><p id="sourceText"></p></div>'+
    '<div><h2>Reference checks</h2><p>Largest difference from the scoring trajectory</p><dl>'+lines.map(([key,val])=>'<dt>'+key+'</dt><dd>'+val+'</dd>').join("")+'</dl>'+(!lines.length?'<p>Single trajectory only. This size is exploratory.</p>':'')+'</div>'
  byId("modelText").textContent=(i.unit==="fs"?"Seven site populations at ":"Emission averaged over ")+print(r.dt_out)+(r.unit==="fs"?" fs intervals.":" ps bins. ")+(i.ranked?"":" Only diagnostic tolerances are available.")
  byId("command").textContent="bench try solver.py --case "+r.case
  byId("sourceText").textContent="Scoring target · "+(audit.description || audit.source)
  replay();bars();table();comparison()
}
byId("solver").onchange=setSolver
byId("case").onchange=()=>selectCase(byId("case").value,true)
byId("tol").onchange=()=>{replay();comparison()}
byId("limit").oninput=replay
byId("search").oninput=table
byId("scope").onchange=table
byId("runs").onclick=e=>{const id=e.target.closest("tr")?.querySelector("button")?.dataset.id;if(id) selectCase(id)}
byId("players").onclick=e=>{const m=e.target.closest("tr")?.querySelector("button")?.dataset.method;if(m) {byId("solver").value=m;setSolver()}}
byId("import").onclick=()=>byId("upload").click()
byId("upload").onchange=async e=>{
  const file=e.target.files[0]
  if(!file)return
  try{
    const {cases}=JSON.parse(await file.text())
    if(!Array.isArray(cases)||!cases.length||!cases.every(r=>Object.hasOwn(info,r.case)&&r.unit===info[r.case].unit&&
      ["reach","dt_out","t_max","samples","flops","first_index","flops_at_reach","budget","tolerance"].every(k=>Number.isFinite(r[k])&&r[k]>=0)
      &&r.t_max>0&&r.reach<=r.t_max&&Array.isArray(r.cumulative_flops)&&r.cumulative_flops.length===r.samples
      &&r.cumulative_flops.every(Number.isFinite)&&r.tiers.some(t=>t.tolerance===r.tolerance)
      &&r.tiers.every(t=>Number.isFinite(t.tolerance)&&Number.isFinite(t.reach)&&Number.isFinite(t.flops_at_reach))&&(r.max_error===null||Number.isFinite(r.max_error))&&(r.worst_time==null||Number.isFinite(r.worst_time)))) throw Error()
    const name="Local run "+(Object.keys(runs).filter(k=>k.startsWith("Local run")).length+1)
    runs[name]=Object.fromEntries(cases.map(r=>[r.case,r]))
    byId("solver").add(new Option(name,name,true,true))
    byId("notice").style.display="none"
    setSolver()
  }catch{
    byId("notice").textContent="Could not open this file. Select a report.json from a benchmark run."
    byId("notice").style.display="block"
  }finally{e.target.value=""}
}
byId("export").onclick=()=>{
  const fields=["case","unit","t_max","dt_out","tolerance","reach","flops_at_reach","max_error","worst_time","flops","budget"]
  const csv=[fields.join(","), ...filtered().map(r=>fields.map(f=>r[f]??"").join(","))].join("\r\n")
  const a=document.createElement("a")
  a.download="solver-results.csv";a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}))
  a.click(); setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
window.addEventListener("resize",()=>{replay();bars()})
addOptions(byId("solver"),Object.keys(runs).map(k=>[k,k]),Object.keys(runs)[0])
setSolver()
