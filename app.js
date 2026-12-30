// Predicting Scientific Frontiers: one control bar (field, year, list), seven views.
{
const FIELDS=[["br","Breast cancer"],["alz","Alzheimer's disease"],["ph","Public health"],["astro","Astronomy"],["ml","Machine learning"]];
const YEARS=[2017,2018,2019,2025,2026];
const VIEWS=["start","predictions","concepts","map","paper","record","examples","invest","design"];
const MOVED={y2027:"predictions",next:"predictions",gaps:"predictions",takeoff:"concepts",grow:"concepts",not:"map",look:"paper",results:"record",ten:"examples",impact:"examples"};
const hasMain=y=>y>=2025,file=(f,y)=>`data/${f}_${y}${hasMain(y)&&st.l==="main"?"_main":""}.json`;
// yy: the year picked (2027 = the locked forecast); y: the year of the loaded data, never past 2026
const st={l:"spec",f:"br",yy:2027,y:2026,ab:"B",cy:2027,d:null,sel:null,node:null,mv:"3d",mc:"group"};
const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=n=>n.toLocaleString("en-US");
const pct=x=>(100*x).toFixed(0)+"%",pct1=x=>(100*x).toFixed(1)+"%";
const pch=x=>(x>=0?"+":"")+Math.round(100*(2**x-1))+"%";
const link=(id,f)=>{id=String(id);if(/^\d+$/.test(id)&&["br","alz","ph"].includes(f))return"https://pubmed.ncbi.nlm.nih.gov/"+id+"/";if(/^W\d+$/.test(id))return"https://openalex.org/"+id;if(/^\d{4}\.\d{4,5}/.test(id))return"https://arxiv.org/abs/"+id;return null};
const DIV=t=>d3.interpolateRdYlBu(.5-t/2); // t in [-1,1]: +1 warm (more), -1 cool (less)
const cl=x=>Math.max(-1,Math.min(1,x));
try{const s=JSON.parse(localStorage.getItem("atlas5")||"{}");for(const k of ["f","yy","l","ab","cy","mv","mc"])if(s[k])st[k]=s[k]}catch(e){}
const save=()=>{try{localStorage.setItem("atlas5",JSON.stringify({f:st.f,yy:st.yy,l:st.l,ab:st.ab,cy:st.cy,mv:st.mv,mc:st.mc}))}catch(e){}};
const fname=()=>FIELDS.find(x=>x[0]===st.f)[1];
let cur="start";

/* ---------- the control bar: the only place where field, year and list are picked ---------- */
const USES={start:[],predictions:["yy","l"],concepts:["cy","ab"],map:["yy","l","mv","mc"],paper:null,record:null,invest:null,design:null,examples:[]};
const CHOICES={l:[["spec","Specific"],["main","Main"]],ab:[["B","B: higher on average"],["A","A: one strong year"]],mv:[["3d","Terrain"],["man","Prediction cloud"],["spec","Spectral shape"],["web","Concept web"],["topo","Contour map"]]};
const flat=()=>["web","topo","3d"].includes(st.mv);
function bar(){
  const use=USES[cur];$("bar").hidden=!use;if(!use)return;
  $("fields").innerHTML=FIELDS.map(([k,n])=>`<button data-f="${k}" aria-pressed="${k===st.f}">${n}</button>`).join("");
  $("fsel").innerHTML=FIELDS.map(([k,n])=>`<option value="${k}">${n}</option>`).join("");$("fsel").value=st.f;
  if(cur==="map"&&st.yy===2027)st.yy=2025;st.y=Math.min(st.yy,2026);
  $("yy").innerHTML=[...(cur==="map"?[]:[2027]),...[...YEARS].reverse()].map(y=>`<option value="${y}">${y}${y===2027?", locked":y===2026?", so far":""}</option>`).join("");
  $("cy").innerHTML=`<option value="2027">2027, locked</option>`+[2021,2020,2019,2018].map(y=>`<option value="${y}">end of ${y}, checked</option>`).join("");
  $("yy").value=st.yy;$("cy").value=st.cy;$("mc").value=st.mc;
  for(const k in CHOICES)$(k).innerHTML=CHOICES[k].map(([v,n])=>`<button data-v="${v}" aria-pressed="${v===st[k]}">${n}</button>`).join("");
  for(const k of ["yy","l","cy","ab","mv","mc"])$("w-"+k).hidden=!use.includes(k)||(k==="l"&&!hasMain(st.yy))||(k==="mc"&&!flat());
}
const setField=f=>{st.f=f;reset();document.dispatchEvent(new CustomEvent("field",{detail:f}))};
function reset(){pn=PN;cn=15;st.sel=st.node=null;save();view()}
$("fields").addEventListener("click",e=>{const b=e.target.closest("button");if(b)setField(b.dataset.f)});
$("fsel").addEventListener("change",e=>setField(e.target.value));
for(const k of ["yy","cy"])$(k).addEventListener("change",e=>{st[k]=+e.target.value;reset()});
for(const k of ["l","ab"])$(k).addEventListener("click",e=>{const b=e.target.closest("button");if(b){st[k]=b.dataset.v;reset()}});
$("mv").addEventListener("click",e=>{const b=e.target.closest("button");if(b){st.mv=b.dataset.v;save();bar();about();next();M1.draw(true)}});
$("mc").addEventListener("change",e=>{st.mc=e.target.value;save();M1.draw(true)});
/* links that open a view with things already set: <a data-go="map" data-set="mv:man"> */
document.addEventListener("click",e=>{const a=e.target.closest("[data-go]");if(!a)return;e.preventDefault();for(const s of (a.dataset.set||"").split(",").filter(Boolean)){const [k,v]=s.split(":");st[k]=/^\d+$/.test(v)?+v:v}save();pn=PN;cn=15;st.sel=st.node=null;if(location.hash==="#"+a.dataset.go)view();else location.hash=a.dataset.go;scrollTo({top:$("tabs").offsetTop-12})});

/* ---------- data ---------- */
const CACHE={};
async function getJSON(url){if(!CACHE[url]){CACHE[url]=fetch(url+"?v=31").then(r=>{if(!r.ok)throw new Error(r.status);return r.json()});CACHE[url].catch(()=>delete CACHE[url])}return CACHE[url]}
async function loadYear(){const url=file(st.f,st.y),d=await getJSON(url);if(!d.byPaper)prep(d);return d}
const stat=a=>a.map(([b,t])=>`<div><b>${b}</b><span>${t}</span></div>`).join("");
const fail=(what,e)=>`${what} could not be loaded (${e.message}). Reload the page to try again.`;

function med(a){const s=[...a].sort((x,y)=>x-y);return s.length?s[s.length>>1]:0}
function prep(d){
  d.concepts=d.concepts.map(s=>String(s).replace(/^n:/,""));d.byPaper={};d.byConcept={};d.lc=d.concepts.map(s=>s.toLowerCase());
  d.preds.forEach((p,i)=>{p.i=i;p.p.forEach(id=>(d.byPaper[id]=d.byPaper[id]||[]).push(i));p.c.forEach(c=>(d.byConcept[c]=d.byConcept[c]||[]).push(i))});
  d.rankN=d.main?d.main.groups:d.list_size;d.matchedPapers=Object.keys(d.byPaper).length;d.smax=Math.max(...d.preds.map(p=>p.s));d.smin=Math.min(...d.preds.map(p=>p.s));
}
function layout(d){
  if(!d.web||d.L)return;
  const w=d.web,E=1e-4;
  // forecast share vs last-year share, and next-year share vs last-year share; both centred on their median (log2)
  const nodes=w.nodes.map(n=>({...n,id:n.c,name:d.concepts[n.c],hs:n.h/w.nh,fs:n.p/Math.max(1,4*w.npred),ts:n.n/Math.max(1,w.nt)}));
  nodes.forEach(n=>{n.fr=Math.log2((n.fs+E)/(n.hs+E));n.ar=Math.log2((n.ts+E)/(n.hs+E))});
  const mf=med(nodes.map(n=>n.fr)),ma=med(nodes.map(n=>n.ar));
  nodes.forEach(n=>{n.fr-=mf;n.ar-=ma});
  const ids=new Set(nodes.map(n=>n.id));
  const links=w.edges.filter(e=>ids.has(e[0])&&ids.has(e[1])).map(e=>({source:e[0],target:e[1],h:e[2],t:e[3],p:e[4]}));
  const ng=1+d3.max(nodes,n=>n.g),hmax=d3.max(nodes,n=>n.h);
  const sim=d3.forceSimulation(nodes).force("link",d3.forceLink(links).id(n=>n.id).distance(l=>l.source.g===l.target.g?14:42).strength(l=>l.source.g===l.target.g?.7:.1))
    .force("charge",d3.forceManyBody().strength(-24).distanceMax(260)).force("x",d3.forceX(0).strength(.05)).force("y",d3.forceY(0).strength(.05))
    .force("col",d3.forceCollide(n=>2+4*Math.sqrt(n.h/hmax))).stop();
  for(let i=0;i<420;i++)sim.tick();
  d.L={nodes,links,ng,hmax};
  const rt=w.nt/Math.max(1,w.nh);
  d.pairs=w.pairs.map(([a,b,h,t,p])=>({a,b,h,t,p,ch:(t/rt+.5)/(h+.5)}));
}
const MANN=500;
function buildMan(d){
  if(d.man)return d.man;
  const P=d.preds.slice(0,MANN),ix=new Map(),nodes=[];
  for(const p of P)for(const c of p.c){if(!ix.has(c)){ix.set(c,nodes.length);nodes.push({c,name:d.concepts[c],deg:0,ref:null})}nodes[ix.get(c)].deg++}
  if(d.L)for(const n of d.L.nodes)if(ix.has(n.id))nodes[ix.get(n.id)].ref=n;
  nodes.forEach(n=>{if(!n.ref)n.ref={id:n.c,name:n.name,h:0,n:0,p:0,fr:0,ar:0}});
  const E=new Map();
  for(const p of P){const a=p.c.map(c=>ix.get(c));for(let i=0;i<4;i++)for(let j=i+1;j<4;j++){const k=Math.min(a[i],a[j])*100000+Math.max(a[i],a[j]);E.set(k,(E.get(k)||0)+1)}}
  const sp=[...E].map(([k,w])=>[Math.floor(k/100000),k%100000,w]),n=nodes.length,X=new Float64Array(n*3),F=new Float64Array(n*3),rnd=d3.randomLcg(7);
  for(let i=0;i<n*3;i++)X[i]=(rnd()-.5)*2;
  for(let it=0;it<180;it++){
    F.fill(0);const T=1-it/180;
    for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){const dx=X[3*i]-X[3*j],dy=X[3*i+1]-X[3*j+1],dz=X[3*i+2]-X[3*j+2],d2=dx*dx+dy*dy+dz*dz+.01,f=.012/d2;
      F[3*i]+=dx*f;F[3*i+1]+=dy*f;F[3*i+2]+=dz*f;F[3*j]-=dx*f;F[3*j+1]-=dy*f;F[3*j+2]-=dz*f}
    for(const [a,b,w] of sp){const dx=X[3*b]-X[3*a],dy=X[3*b+1]-X[3*a+1],dz=X[3*b+2]-X[3*a+2],dd=Math.sqrt(dx*dx+dy*dy+dz*dz)+1e-6,f=.25*Math.min(3,w)/Math.sqrt(nodes[a].deg*nodes[b].deg)*(dd-.12)/dd;
      F[3*a]+=dx*f;F[3*a+1]+=dy*f;F[3*a+2]+=dz*f;F[3*b]-=dx*f;F[3*b+1]-=dy*f;F[3*b+2]-=dz*f}
    for(let i=0;i<n*3;i++){F[i]-=.02*X[i];const s=Math.max(-.05,Math.min(.05,F[i]))*T;X[i]+=s}
  }
  const rad=nodes.map((o,i)=>Math.hypot(X[3*i],X[3*i+1],X[3*i+2])).sort((a,b)=>a-b),mx=rad[Math.floor(rad.length*.95)]||1;
  nodes.forEach((o,i)=>{const r=Math.hypot(X[3*i],X[3*i+1],X[3*i+2])/mx,k=r>1?(1+Math.log(r)*.3)/r:1;o.x=X[3*i]/mx*.5*k;o.y=X[3*i+1]/mx*.5*k;o.z=X[3*i+2]/mx*.5*k});
  const col=p=>p.n>0?"#ff7a45":p.later?"#ffd166":"#4aa8ff";
  d.man={nodes,tets:P.map(p=>({v:p.c.map(c=>ix.get(c)),col:col(p),p}))};return d.man;
}
const SPECN=1500,SPECK=12;
function buildSpec(d){
  if(d.spec)return d.spec;
  const P0=d.preds.slice(0,SPECN),ix0=new Map();
  // largest connected component of the hypergraph (other components would take the top eigenvectors)
  const par=[];const find=a=>{while(par[a]!==a){par[a]=par[par[a]];a=par[a]}return a};
  for(const p of P0)for(const c of p.c)if(!ix0.has(c)){ix0.set(c,par.length);par.push(par.length)}
  for(const p of P0){const a=p.c.map(c=>ix0.get(c));for(let i=1;i<4;i++){const x=find(a[0]),y=find(a[i]);if(x!==y)par[x]=y}}
  const cnt=new Map();for(let i=0;i<par.length;i++){const r=find(i);cnt.set(r,(cnt.get(r)||0)+1)}
  const big=[...cnt].sort((a,b)=>b[1]-a[1])[0][0];
  const P=P0.filter(p=>find(ix0.get(p.c[0]))===big),ix=new Map(),nodes=[];
  for(const p of P)for(const c of p.c){if(!ix.has(c)){ix.set(c,nodes.length);nodes.push({c,name:d.concepts[c],deg:0,ref:null})}nodes[ix.get(c)].deg++}
  if(d.L)for(const n of d.L.nodes)if(ix.has(n.id))nodes[ix.get(n.id)].ref=n;
  nodes.forEach(n=>{if(!n.ref)n.ref={id:n.c,name:n.name,h:0,n:0,p:0,fr:0,ar:0}});
  // core: concepts in at least 3 of these predictions (thin fringes make the top eigenvectors spike); fringe concepts are placed afterwards
  const Eall=P.map(p=>p.c.map(c=>ix.get(c))),core=nodes.map(o=>o.deg>=3),cid=[];const cix=new Map();
  nodes.forEach((o,i)=>{if(core[i]){cix.set(i,cid.length);cid.push(i)}});
  const E=Eall.map(e=>e.filter(i=>core[i]).map(i=>cix.get(i))).filter(e=>e.length>=2),n=cid.length;
  const deg=new Float64Array(n);for(const e of E)for(const i of e)deg[i]++;
  const tau=d3.mean(deg),sd=Array.from(deg,v=>Math.sqrt(v+tau)),K=SPECK+1,rnd=d3.randomLcg(11);
  // regularized normalized hypergraph adjacency (Zhou et al. 2006; degree + mean degree): T = Dv^-1/2 H De^-1 H^T Dv^-1/2, lazy (I+T)/2; subspace iteration for the top K
  let X=Array.from({length:K},()=>Float64Array.from({length:n},()=>rnd()-.5));
  const mul=x=>{const u=x.map((v,i)=>v/sd[i]),y=new Float64Array(n);for(const e of E){let s=0;for(const i of e)s+=u[i];s/=e.length;for(const i of e)y[i]+=s}for(let i=0;i<n;i++)y[i]=.5*x[i]+.5*y[i]/sd[i];return y};
  const orth=()=>{for(let k=0;k<K;k++){for(let j=0;j<k;j++){let dp=0;for(let i=0;i<n;i++)dp+=X[k][i]*X[j][i];for(let i=0;i<n;i++)X[k][i]-=dp*X[j][i]}let nr=0;for(let i=0;i<n;i++)nr+=X[k][i]**2;nr=Math.sqrt(nr)||1;for(let i=0;i<n;i++)X[k][i]/=nr}};
  orth();
  for(let it=0;it<300;it++){for(let k=0;k<K;k++)X[k]=mul(X[k]);orth()}
  const C=new Array(nodes.length);
  // each core concept: a direction in SPECK dimensions (rows normalised, as in spectral clustering), then the 3 principal axes of that cloud
  const R=cid.map((i,j)=>{const v=[];for(let k=1;k<K;k++)v.push(X[k][j]);const nr=Math.hypot(...v)||1;return v.map(x=>x/nr)});
  const D=SPECK,mu=Array.from({length:D},(_,a)=>d3.mean(R,r=>r[a]));R.forEach(r=>{for(let a=0;a<D;a++)r[a]-=mu[a]});
  const Cov=Array.from({length:D},(_,a)=>Array.from({length:D},(_,b)=>d3.sum(R,r=>r[a]*r[b])));
  const axes=[];for(let t=0;t<3;t++){let v=Array.from({length:D},()=>rnd()-.5);for(let it=0;it<200;it++){let w=Cov.map(row=>row.reduce((s,x,b)=>s+x*v[b],0));for(const u of axes){const dp=w.reduce((s,x,b)=>s+x*u[b],0);w=w.map((x,b)=>x-dp*u[b])}const nr=Math.hypot(...w)||1;v=w.map(x=>x/nr)}axes.push(v)}
  cid.forEach((i,j)=>{C[i]=axes.map(u=>u.reduce((s,x,b)=>s+x*R[j][b],0))});
  // fringe concepts: mean position of the core concepts they share predictions with, nudged outward a little
  const acc=nodes.map(()=>[0,0,0,0]);
  for(const e of Eall)for(const i of e)if(!core[i])for(const j of e)if(core[j]){const a=acc[i];a[0]+=C[j][0];a[1]+=C[j][1];a[2]+=C[j][2];a[3]++}
  nodes.forEach((o,i)=>{if(!core[i]){const a=acc[i];C[i]=a[3]?[a[0]/a[3],a[1]/a[3],a[2]/a[3]]:[0,0,0];const jit=1+.15*(rnd()+.2);C[i]=C[i].map(v=>v*jit)}});
  const mean=[0,1,2].map(a=>d3.mean(C,c=>c[a]));C.forEach(c=>{for(let a=0;a<3;a++)c[a]-=mean[a]});
  const rad=C.map(c=>Math.hypot(...c)).sort((a,b)=>a-b),sc=.4/(rad[Math.floor(rad.length*.95)]||1);
  nodes.forEach((o,i)=>{o.x=C[i][0]*sc;o.y=C[i][1]*sc;o.z=C[i][2]*sc});
  const col=p=>p.n>0?"#ff7a45":p.later?"#ffd166":"#4aa8ff";
  d.spec={nodes,tets:P.map(p=>({v:p.c.map(c=>ix.get(c)),col:col(p),p}))};return d.spec;
}
const gcol=(g,ng)=>d3.interpolateSinebow((g%ng)/ng*.92+.04);

const WLAB={group:"last year's papers",fore:"forecast activity",real:"next year's papers",left:"busy last year, played down by the forecast"};
function MapView(cv,tip,leg,opts){
  const ctx=cv.getContext("2d");let W=0,H=0,dpr=1,tf=d3.zoomIdentity,fit=null,grid=null,gridKey="",yaw=.6,pitch=.95,zoom3=1,spin=true,raf=0,proj=[],drag=null,moved=0;
  const mode=()=>opts.mode?opts.mode():st.mv,col=()=>opts.col?opts.col():st.mc,isMan=()=>mode()==="man"||mode()==="spec",is3=()=>mode()==="3d"||isMan();
  function size(){const r=cv.getBoundingClientRect();dpr=Math.min(2,devicePixelRatio||1);W=r.width;H=r.height;cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr)}
  function fitTo(L){const xs=d3.extent(L.nodes,n=>n.x),ys=d3.extent(L.nodes,n=>n.y),k=.9*Math.min(W/(xs[1]-xs[0]||1),(H-30)/(ys[1]-ys[0]||1));
    fit={k,x:W/2-k*(xs[0]+xs[1])/2,y:(H-30)/2-k*(ys[0]+ys[1])/2}}
  const sx=n=>tf.applyX(fit.x+fit.k*n.x),sy=n=>tf.applyY(fit.y+fit.k*n.y);
  function on(){const d=st.d;if(opts.noSel)return null;if(st.sel!=null)return new Set(d.preds[st.sel].c);
    if(st.node!=null){const s=new Set([st.node]);for(const l of d.L.links){if(l.source.id===st.node)s.add(l.target.id);if(l.target.id===st.node)s.add(l.source.id)}return s}
    const q=$("q").value.trim().toLowerCase();if(q.length>=2){const w=q.split(/\s+/);const s=new Set(d.L.nodes.filter(n=>w.every(x=>n.name.toLowerCase().includes(x))).map(n=>n.id));return s.size?s:null}return null}
  function ncol(n,L){const c=col();if(c==="group")return gcol(n.g,L.ng);if(c==="fore")return DIV(cl(n.fr/2));if(c==="real")return DIV(cl(n.ar/2));return n.fr<-.3?d3.interpolateBlues(.35+.65*Math.min(1,-n.fr/3)):"#3b4250"}
  function weight(n){const c=col();if(c==="fore")return n.p;if(c==="real")return n.n;if(c==="left")return n.h*Math.max(0,-n.fr);return n.h}
  const ramp3=()=>{const c=col();return c==="left"?t=>d3.interpolateBlues(.3+.7*t):c==="group"?t=>d3.interpolateTurbo(.06+.88*t):t=>d3.interpolateInferno(.15+.85*t)};
  function legend(){
    const c=col(),m=mode(),ramp=f=>`<span class="ramp" style="background:linear-gradient(90deg,${d3.range(0,1.01,.1).map(f).join(",")})"></span>`;
    let s;
    if(m==="spec")s=`<span><i style="display:inline-block;width:10px;height:10px;background:#ff7a45;border-radius:2px"></i> came true</span><span><i style="display:inline-block;width:10px;height:10px;background:#ffd166;border-radius:2px"></i> studied within 3 years</span><span><i style="display:inline-block;width:10px;height:10px;background:#4aa8ff;border-radius:2px"></i> not studied</span><span>· each concept placed by the ${SPECK} smoothest eigenvectors of the hypergraph of the ${fmt(SPECN)} strongest predictions (a ${SPECK}-dimensional spectral embedding), shown along its 3 main axes; each tetrahedron is one prediction</span>`;
    else if(m==="man")s=`<span><i style="display:inline-block;width:10px;height:10px;background:#ff7a45;border-radius:2px"></i> came true</span><span><i style="display:inline-block;width:10px;height:10px;background:#ffd166;border-radius:2px"></i> studied within 3 years</span><span><i style="display:inline-block;width:10px;height:10px;background:#4aa8ff;border-radius:2px"></i> not studied</span><span>· each translucent tetrahedron is one prediction joining four concepts; the ${MANN} strongest predictions, concepts pulled together by the predictions they share</span>`;
    else if(m!=="web")s=`<span>low</span>${ramp(ramp3())}<span>high: ${WLAB[c]}</span>`;
    else if(c==="group")s="<span>Colours: research communities (concepts often in the same papers); link colours blend the two ends</span>";
    else if(c==="fore")s=`<span>less</span>${ramp(t=>DIV(t*2-1))}<span>more — the forecast's share against last year's papers</span>`;
    else if(c==="real")s=`<span>fewer</span>${ramp(t=>DIV(t*2-1))}<span>more — next year's share against last year's</span>`;
    else s=`<span>played down most</span>${ramp(t=>t>.8?"#3b4250":d3.interpolateBlues(1-.65*t/.8))}<span>not played down · bright links: common pairs in no prediction</span>`;
    s+=m==="3d"||m==="man"||m==="spec"?"<span>· drag to turn, Ctrl + scroll to zoom</span>":"<span>· Ctrl + scroll to zoom, drag to move, click a concept</span>";
    leg.innerHTML=s;
  }
  function draw(reset){
    const d=st.d;if(!d||!d.L||cv.offsetParent===null)return;const L=d.L;
    if(reset||!W){size();fitTo(L);if(reset){tf=d3.zoomIdentity;cv.__zoom=tf}}
    legend();cancelAnimationFrame(raf);tip.hidden=true;
    const m=mode();if(m==="3d"||m==="man"||m==="spec"){spin=true;spin3();return}
    ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
    const S=on(),k=tf.k,leftMode=col()==="left";
    if(m==="topo")topo(L);
    ctx.globalCompositeOperation="lighter";
    for(const l of L.links){
      const a=l.source,b=l.target,x1=sx(a),y1=sy(a),x2=sx(b),y2=sy(b);
      let al=m==="topo"?.08:.22;
      if(leftMode)al=l.p===0&&l.h>=3?.6:.04;
      if(S)al=S.has(a.id)&&S.has(b.id)?.85:.03;
      const g=ctx.createLinearGradient(x1,y1,x2,y2);
      if(leftMode&&l.p===0&&!S){g.addColorStop(0,"#4aa8ff");g.addColorStop(1,"#9fd3ff")}else{g.addColorStop(0,ncol(a,L));g.addColorStop(1,ncol(b,L))}
      ctx.strokeStyle=g;ctx.globalAlpha=al;ctx.lineWidth=Math.max(.5,Math.min(2.4,.4+Math.log1p(l.h)/3))*Math.sqrt(k);
      ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke();
    }
    ctx.globalCompositeOperation="source-over";
    const rr=n=>(1.6+Math.sqrt(n.h/L.hmax)*11)*Math.sqrt(k);
    for(const n of L.nodes){
      const x=sx(n),y=sy(n),r=rr(n),c=ncol(n,L),dim=S&&!S.has(n.id)?.15:1;
      if(m==="web"){const g=ctx.createRadialGradient(x,y,0,x,y,r*2.6);g.addColorStop(0,c);g.addColorStop(1,"rgba(0,0,0,0)");ctx.fillStyle=g;ctx.globalAlpha=.3*dim;ctx.beginPath();ctx.arc(x,y,r*2.6,0,7);ctx.fill()}
      ctx.globalAlpha=dim*(m==="topo"?.8:1);ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,m==="topo"?Math.max(1.5,r*.45):r,0,7);ctx.fill();
      if(st.sel!=null&&S&&S.has(n.id)){ctx.globalAlpha=1;ctx.strokeStyle="#ff4b3e";ctx.lineWidth=3;ctx.stroke()}
    }
    ctx.globalAlpha=1;labels(L,S,n=>sx(n),n=>sy(n)-rr(n)-5);
  }
  function labels(L,S,X,Y){
    ctx.font="500 12px Inter,sans-serif";ctx.textAlign="center";ctx.lineJoin="round";
    const nlab=Math.round((W<520?10:28)*Math.min(3,tf.k));
    const pick=S?L.nodes.filter(n=>S.has(n.id)):[...L.nodes].sort((a,b)=>weight(b)-weight(a)||b.h-a.h).slice(0,nlab);
    const boxes=[];
    for(const n of pick){const x=X(n),y=Y(n),t=n.name.length>28?n.name.slice(0,26)+"…":n.name,w=ctx.measureText(t).width;
      const bx=[x-w/2-2,y-12,x+w/2+2,y+3];if(!S&&boxes.some(b=>!(bx[2]<b[0]||bx[0]>b[2]||bx[3]<b[1]||bx[1]>b[3])))continue;boxes.push(bx);
      ctx.strokeStyle="rgba(3,4,5,.9)";ctx.lineWidth=4;ctx.strokeText(t,x,y);ctx.fillStyle="#eef1f4";ctx.fillText(t,x,y)}
  }
  function topo(L){
    const pts=L.nodes.map(n=>[sx(n),sy(n),weight(n)]).filter(p=>p[2]>0);if(!pts.length)return;
    const cs=d3.contourDensity().x(p=>p[0]).y(p=>p[1]).weight(p=>p[2]).size([W,H]).cellSize(3).bandwidth(Math.max(10,20*Math.sqrt(tf.k))).thresholds(20)(pts);
    const mx=d3.max(cs,c=>c.value)||1,path=d3.geoPath(null,ctx),ramp=ramp3();
    cs.forEach((g,i)=>{const t=g.value/mx;ctx.beginPath();path(g);ctx.globalAlpha=.10+.45*t;ctx.fillStyle=ramp(t);ctx.fill();ctx.globalAlpha=.7;ctx.lineWidth=i%5===4?1.3:.6;ctx.strokeStyle=ramp(Math.min(1,t+.12));ctx.stroke()});
    ctx.globalAlpha=1;
  }
  // 3D terrain: a height field of the chosen weight over the same ground
  function buildGrid(L){
    const key=st.f+st.y+col();if(grid&&gridKey===key)return grid;
    const G=84,xs=d3.extent(L.nodes,n=>n.x),ys=d3.extent(L.nodes,n=>n.y),span=Math.max(xs[1]-xs[0],ys[1]-ys[0])*1.1,cx=(xs[0]+xs[1])/2,cy=(ys[0]+ys[1])/2,sg=1/28;
    const z=new Float32Array(G*G),pts=L.nodes.map(n=>[(n.x-cx)/span,(n.y-cy)/span,weight(n),n]);
    for(let j=0;j<G;j++)for(let i=0;i<G;i++){const u=i/(G-1)-.5,v=j/(G-1)-.5;let s=0;for(const p of pts){if(!p[2])continue;const dx=u-p[0],dy=v-p[1];s+=p[2]*Math.exp(-(dx*dx+dy*dy)/(2*sg*sg))}z[j*G+i]=s}
    const zm=d3.max(z)||1;for(let i=0;i<z.length;i++)z[i]=Math.sqrt(z[i]/zm);
    const zat=(u,v)=>{const i=Math.round((u+.5)*(G-1)),j=Math.round((v+.5)*(G-1));return i<0||j<0||i>=G||j>=G?0:z[j*G+i]};
    grid={G,z,pts,zat};gridKey=key;return grid;
  }
  function p3(u,v,h){return pr(u,v,h*.3)}
  function pr(u,v,zz){const R=Math.min(W,H*1.3)*.82*zoom3,c=Math.cos(yaw),s=Math.sin(yaw),x=u*c-v*s,y=u*s+v*c;
    const cp=Math.cos(pitch),sp=Math.sin(pitch),Y=y*cp-zz*sp,Z=y*sp+zz*cp,f=2.4/(2.4+Y);return[W/2+x*R*f,H*.55-Z*R*f,Y]}
  function render3(){
    const L=st.d.L,g=buildGrid(L),G=g.G,ramp=ramp3();ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
    const P=new Array(G*G);for(let j=0;j<G;j++)for(let i=0;i<G;i++)P[j*G+i]=p3(i/(G-1)-.5,j/(G-1)-.5,g.z[j*G+i]);
    ctx.globalCompositeOperation="lighter";ctx.lineWidth=1;
    for(let a=0;a<G;a++)for(let b=0;b<G-1;b++){
      for(const [p,q] of [[a*G+b,a*G+b+1],[b*G+a,(b+1)*G+a]]){const t=(g.z[p]+g.z[q])/2;
        ctx.strokeStyle=ramp(t);ctx.globalAlpha=.08+.62*t;ctx.beginPath();ctx.moveTo(P[p][0],P[p][1]);ctx.lineTo(P[q][0],P[q][1]);ctx.stroke()}}
    ctx.globalCompositeOperation="source-over";ctx.globalAlpha=1;
    const S=on();proj=g.pts.map(([u,v,w,n])=>{const q=p3(u,v,g.zat(u,v)+.015);return{n,x:q[0],y:q[1],d:q[2]}});
    for(const p of proj){ctx.fillStyle=ncol(p.n,L);ctx.globalAlpha=S&&!S.has(p.n.id)?.2:.95;ctx.beginPath();ctx.arc(p.x,p.y,S&&S.has(p.n.id)?3.5:1.8,0,7);ctx.fill()}
    ctx.globalAlpha=1;ctx.font="500 12px Inter,sans-serif";ctx.textAlign="center";ctx.lineJoin="round";
    const pick=S?proj.filter(p=>S.has(p.n.id)):[...proj].sort((a,b)=>weight(b.n)-weight(a.n)).slice(0,W<520?8:16);
    const boxes=[];
    for(const p of pick.sort((a,b)=>a.d-b.d)){const t=p.n.name.length>26?p.n.name.slice(0,24)+"…":p.n.name,w=ctx.measureText(t).width,bx=[p.x-w/2-2,p.y-19,p.x+w/2+2,p.y-4];
      if(!S&&boxes.some(b=>!(bx[2]<b[0]||bx[0]>b[2]||bx[3]<b[1]||bx[1]>b[3])))continue;boxes.push(bx);ctx.strokeStyle="rgba(3,4,5,.9)";ctx.lineWidth=4;ctx.strokeText(t,p.x,p.y-7);ctx.fillStyle="#eef1f4";ctx.fillText(t,p.x,p.y-7)}
  }
  function renderMan(){
    const d=st.d,M=mode()==="spec"?buildSpec(d):buildMan(d),S=on();ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
    const P=M.nodes.map(n=>pr(n.x,n.y,n.z)),SP=mode()==="spec";
    ctx.globalCompositeOperation=SP?"source-over":"lighter";
    const faces=[[0,1,2],[0,1,3],[0,2,3],[1,2,3]];
    for(const t of M.tets){
      const hot=S&&t.v.every(i=>S.has(M.nodes[i].c));
      const dz=SP?Math.max(.15,Math.min(2.2,1-1.6*(P[t.v[0]][2]+P[t.v[1]][2]+P[t.v[2]][2]+P[t.v[3]][2])/4)):1;
      ctx.fillStyle=t.col;ctx.globalAlpha=S?(hot?.35:.004):SP?.012*dz:Math.min(.02,8/M.tets.length);
      for(const f of faces){const a=P[t.v[f[0]]],b=P[t.v[f[1]]],c=P[t.v[f[2]]];ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();ctx.fill()}
      if(!S||hot){ctx.strokeStyle=t.col;ctx.globalAlpha=S?.9:SP?Math.min(.08,.03*dz):Math.min(.07,30/M.tets.length);ctx.lineWidth=hot&&st.sel!=null?1.6:.6;ctx.beginPath();for(let i=0;i<4;i++)for(let j=i+1;j<4;j++){const a=P[t.v[i]],b=P[t.v[j]];ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1])}ctx.stroke()}
    }
    ctx.globalCompositeOperation="source-over";
    proj=M.nodes.map((n,i)=>({n:n.ref,x:P[i][0],y:P[i][1],d:P[i][2],m:n}));
    for(const p of proj){const on_=!S||S.has(p.m.c);ctx.globalAlpha=on_?.95:.15;ctx.fillStyle="#eef1f4";ctx.beginPath();ctx.arc(p.x,p.y,Math.min(4.5,1.2+Math.sqrt(p.m.deg)*.5)*(on_&&S?1.6:1),0,7);ctx.fill()}
    ctx.globalAlpha=1;ctx.font="500 12px Inter,sans-serif";ctx.textAlign="center";ctx.lineJoin="round";
    const pick=S?proj.filter(p=>S.has(p.m.c)):[...proj].sort((a,b)=>b.m.deg-a.m.deg).slice(0,W<520?8:18),boxes=[];
    for(const p of pick.sort((a,b)=>a.d-b.d)){const t=p.m.name.length>26?p.m.name.slice(0,24)+"…":p.m.name,w=ctx.measureText(t).width,bx=[p.x-w/2-2,p.y-19,p.x+w/2+2,p.y-4];
      if(!S&&boxes.some(b=>!(bx[2]<b[0]||bx[0]>b[2]||bx[3]<b[1]||bx[1]>b[3])))continue;boxes.push(bx);ctx.strokeStyle="rgba(3,4,5,.9)";ctx.lineWidth=4;ctx.strokeText(t,p.x,p.y-7);ctx.fillStyle="#eef1f4";ctx.fillText(t,p.x,p.y-7)}
  }
  function spin3(){if(cv.offsetParent===null)return;const vr=cv.getBoundingClientRect();if(vr.bottom>0&&vr.top<innerHeight)mode()==="3d"?render3():renderMan();if(spin&&!matchMedia("(prefers-reduced-motion: reduce)").matches){yaw+=.002;raf=requestAnimationFrame(spin3)}}
  const zb=d3.zoom().scaleExtent([.5,10]).filter(e=>!is3()&&!e.button&&(e.type!=="wheel"||e.ctrlKey||e.metaKey)).on("zoom",e=>{tf=e.transform;draw()});
  d3.select(cv).call(zb).on("dblclick.zoom",null);
  cv.addEventListener("pointerdown",e=>{moved=0;if(is3()){drag=[e.clientX,e.clientY,yaw,pitch];spin=false;cancelAnimationFrame(raf);cv.setPointerCapture(e.pointerId)}});
  cv.addEventListener("pointermove",e=>{
    if(drag&&(is3())){moved+=Math.abs(e.movementX)+Math.abs(e.movementY);yaw=drag[2]+(e.clientX-drag[0])*.008;pitch=Math.max(isMan()?-1.4:.25,Math.min(1.45,drag[3]+(e.clientY-drag[1])*.005));mode()==="3d"?render3():renderMan();return}
    hit(e)});
  cv.addEventListener("pointerup",()=>{drag=null});
  cv.addEventListener("wheel",e=>{if((is3())&&(e.ctrlKey||e.metaKey)){e.preventDefault();zoom3=Math.max(.5,Math.min(4,zoom3*Math.exp(-e.deltaY*.001)));mode()==="3d"?render3():renderMan()}},{passive:false});
  cv.addEventListener("pointerleave",()=>{tip.hidden=true});
  function nearest(e){const d=st.d;if(!d||!d.L||!fit)return null;const r=cv.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=null,bd=150;
    const list=is3()?proj.map(p=>[p.n,p.x,p.y]):d.L.nodes.map(n=>[n,sx(n),sy(n)]);
    for(const [n,X,Y] of list){const dd=(X-x)**2+(Y-y)**2;if(dd<bd){bd=dd;best=[n,X,Y]}}return best}
  function hit(e){const b=nearest(e);if(!b){tip.hidden=true;return}const [n,X,Y]=b,w=st.d.web;
    if(isMan()){const p=proj.find(q=>q.x===X&&q.y===Y),m=p.m,ii=st.d.byConcept[m.c]||[];tip.innerHTML=`<b>${esc(m.name)}</b><br>in ${m.deg} of the ${mode()==="spec"?fmt(SPECN):MANN} strongest predictions; ${fmt(ii.length)} of the ${fmt(st.d.preds.length)} listed<br>${fmt(ii.filter(i=>st.d.preds[i].n>0).length)} of those came true`;tip.hidden=false;tip.style.left=Math.max(4,Math.min(W-290,X+14))+"px";tip.style.top=Math.max(4,Math.min(H-120,Y-10))+"px";return}
    tip.innerHTML=`<b>${esc(n.name)}</b><br>${fmt(n.h)} papers in ${st.y-1}, ${fmt(n.n)} in ${st.y}<br>in ${fmt(n.p)} of the ${fmt(w.npred)} predictions<br>forecast against last year: ${pch(n.fr)}<br>what happened: ${pch(n.ar)}`;
    tip.hidden=false;tip.style.left=Math.max(4,Math.min(W-290,X+14))+"px";tip.style.top=Math.max(4,Math.min(H-120,Y-10))+"px"}
  cv.addEventListener("click",e=>{if(moved>4)return;const b=nearest(e);if(!b||!opts.onPick)return;if(isMan()){const p=proj.find(q=>q.x===b[1]&&q.y===b[2]);opts.onPick({id:p.m.c});return}opts.onPick(b[0])});
  new ResizeObserver(()=>{if(st.d&&cv.offsetParent!==null){W=0;draw()}}).observe(cv.parentElement);
  return{draw};
}
const M1=MapView($("cv"),$("tip"),$("leg"),{onPick:n=>{st.node=st.node===n.id?null:n.id;$("q").value="";st.sel=null;search()}});

const M0=MapView($("cv0"),$("tip0"),$("leg0"),{mode:()=>"man",col:()=>"group",noSel:true,onPick:n=>{st.node=n.id;st.yy=2025;st.mv="man";$("q").value="";keep=true;location.hash="#map"}});
const M3=MapView($("cv3"),$("tip3"),$("leg3"),{mode:()=>"3d",col:()=>"group",noSel:true,onPick:n=>{st.node=n.id;st.yy=2025;st.mv="3d";$("q").value="";keep=true;location.hash="#map"}});
let keep=false;

/* ---------- line graphs of the start and investing views: S = [{n, c, w, name}], M = [{x, t, s, up}] marks ---------- */
function plot(el,{x,S,M=[],unit,fx=String,fy=fmt,ticks,W=640,H=360,label}){
  if(el.clientWidth<520)W=400;
  const L=46,R=S.length>1?104:22,T=M.length?74:30,B=32,mx=Math.max(...S.flatMap(s=>s.n))*1.06,X=i=>L+(W-L-R)*i/(x.length-1),Y=v=>H-B-(H-T-B)*v/mx,yt=d3.ticks(0,mx,4);
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}"><text x="${L}" y="16" class="ax">${esc(unit)}</text>${yt.map(v=>`<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" class="gr"/><text x="${L-8}" y="${Y(v)+4}" text-anchor="end" class="ax">${fy(v)}</text>`).join("")}${ticks.map(i=>`<text x="${X(i)}" y="${H-8}" text-anchor="middle" class="ax">${fx(x[i])}</text>`).join("")}${M.map(m=>{const e=m.x>x.length*.6;return`<line x1="${X(m.x)}" x2="${X(m.x)}" y1="${m.up}" y2="${H-B}" class="mk${m.s?" on":""}"/><text x="${X(m.x)+(e?-7:7)}" y="${m.up+10}" text-anchor="${e?"end":"start"}" class="${m.s?"on":"ml"}">${esc(m.t)}</text>`}).join("")}${S.map(s=>`<path d="${s.n.map((v,i)=>(i?"L":"M")+X(i).toFixed(1)+","+Y(v).toFixed(1)).join("")}" fill="none" stroke="${s.c}" stroke-width="${s.w||3}" stroke-linejoin="round"/><circle cx="${X(x.length-1)}" cy="${Y(s.n[x.length-1])}" r="4.5" fill="${s.c}"/>${s.name?`<text x="${W-R+10}" y="${Y(s.n[x.length-1])+1}" fill="${s.c}" class="nm">${esc(s.name)}</text><text x="${W-R+10}" y="${Y(s.n[x.length-1])+17}" class="ax">${fy(s.n[x.length-1])}</text>`:""}`).join("")}<line class="cx" y1="${T}" y2="${H-B}" visibility="hidden"/></svg><div class="tip" hidden></div>`;
  const sv=el.firstChild,tip=el.lastChild,cx=sv.querySelector(".cx");
  sv.onpointermove=e=>{const r=sv.getBoundingClientRect(),i=Math.max(0,Math.min(x.length-1,Math.round(((e.clientX-r.left)/r.width*W-L)/(W-L-R)*(x.length-1))));cx.setAttribute("x1",X(i));cx.setAttribute("x2",X(i));cx.setAttribute("visibility","visible");tip.hidden=false;tip.innerHTML=`<b>${esc(String(x[i]))}</b>${S.map(s=>`<br>${s.name?esc(s.name)+": ":""}${fy(s.n[i])}${s.name?"":" papers"}`).join("")}`;tip.style.left=Math.min(r.width-170,X(i)/W*r.width+12)+"px";tip.style.top="30px"};
  sv.onpointerleave=()=>{tip.hidden=true;cx.setAttribute("visibility","hidden")};
}
async function growth(){
  const g=await getJSON("data/growth.json"),y=g.days.map(d=>d.slice(0,4)),tk=y.map((v,i)=>i&&v!==y[i-1]&&v%2===1?i:-1).filter(i=>i>0);
  for(const el of document.querySelectorAll("[data-growth]"))if(el.offsetParent!==null)plot(el,{x:g.days,S:[{n:g.spy.map(v=>v*1000),c:"#98a1ab",name:"S&P 500",w:2.5},{n:g.port.map(v=>v*1000),c:"#ff8a55",name:"Forecast"}],unit:"Growth of $1,000",fx:d=>d.slice(0,4),fy:v=>"$"+fmt(Math.round(v/10)*10),ticks:tk,W:el.classList.contains("big")?1100:640,H:el.classList.contains("big")?440:380,label:"Growth of $1,000 in the forecast portfolio and in the S&P 500, 2018 to 2026"});
}
const drug=()=>plot($("g1"),{x:[2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025],S:[{n:[0,5,11,17,14,19,24,26,36,33,58],c:"#6ea8fe"}],M:[{x:2,t:"Forecast flags it",s:1,up:58},{x:6,t:"Approved for early cancer",up:36},{x:10,t:"Shown to save lives",up:58}],unit:"Papers on abemaciclib in the sample",ticks:[0,2,4,6,8,10],H:380,label:"Papers on abemaciclib by year, flagged by the forecast in 2017"});
/* where to go from each view */
const NEXT={predictions:["concepts","","Next: which topics will rise and fade"],concepts:["invest","","Next: how a rising concept becomes an investment"],map:null,invest:["predictions","l:spec,yy:2027","Next: what is predicted for 2027"],examples:["paper","","Next: check any paper yourself"],paper:["record","","Next: how often the forecast is right"],record:["design","","Next: how the forecast was built"]};
const MAPNEXT={"3d":["map","mv:man","Next: the predictions on this ground, as a cloud"],man:["map","mv:spec","Next: the communities behind the cloud"],spec:["predictions","l:spec,yy:2027","Next: the predictions for 2027, in words"],web:["map","mv:3d","Next: the same field as a landscape"],topo:["map","mv:3d","Next: the same field as a landscape"]};
function next(){const n=cur==="map"?MAPNEXT[st.mv]:NEXT[cur],a=$("next");a.hidden=!n;if(n){a.href="#"+n[0];a.dataset.go=n[0];a.dataset.set=n[1];a.textContent=n[2]}}
document.addEventListener("click",e=>{const a=e.target.closest("[data-to]");if(a){e.preventDefault();$(a.dataset.to).scrollIntoView({behavior:"smooth"})}});

/* ---------- start: what is worth seeing, already moving ---------- */
async function start(){
  const f=st.f,same=()=>cur==="start"&&st.f===f;
  drug();growth().catch(()=>{});
  $("s0").hidden=false;$("s0").textContent="Loading the cloud…";
  (async()=>{try{const u=`data/${f}_2025.json`,d=await getJSON(u);if(!d.byPaper)prep(d);if(!same())return;await new Promise(r=>setTimeout(r,20));layout(d);if(!same())return;st.d=d;$("s0").hidden=true;M0.draw(true);M3.draw(true)}catch(e){if(same())$("s0").textContent=fail("The cloud",e)}})();
  const T=(window.STORIES||[]).map((e,i)=>({...e,i})).filter(e=>e.fk===f),up=T.filter(e=>e.dir==="up").sort((a,b)=>Math.max(...b.n)/b.n[2]-Math.max(...a.n)/a.n[2]).slice(0,2),fall=e=>Math.max(...e.n.slice(-3))/e.n[2],dn=T.filter(e=>e.dir==="down").sort((a,b)=>fall(a)-fall(b)).slice(0,1);
  $("s2").innerHTML=[...up,...dn].map(e=>`<button class="tile" data-story="${e.i}"><b>${esc(e.t)}</b>${spark(e.y,e.n,e.flag,e.dir==="up",300,96)}<span>${e.dir==="up"?"Called to rise":"Called to fade"} in ${e.flag}: ${fmt(e.n[2])} papers then, ${fmt(e.n[e.n.length-1])} in ${e.y[e.y.length-1]}</span></button>`).join("");
  try{const R=(await getJSON("data/impact.json")).filter(r=>r.f===f).slice(0,2);if(same())$("s1").innerHTML=R.map(r=>{const u=link(r.id,r.f);return`<article class="tile"><small>Predicted for ${r.y}, rank ${fmt(r.r)}</small>${dots(r.c.map(c=>con(esc(c))))}<p>${u?`<a href="${u}" target="_blank" rel="noopener">${esc(r.t)}</a>`:esc(r.t)}</p></article>`}).join("")}catch(e){}
  deal(same);
}
/* three predictions for 2027: first the preset ones (data/picks.json), then others from the specific list, before the cutoff */
const COVER={br:"Covers breast cancer papers on PubMed that deal with biomarkers.",alz:"Covers all Alzheimer's disease papers on PubMed.",ph:"Covers papers on PubMed whose main topic is public health practice.",astro:"Covers cosmology and galaxies beyond our own, the arXiv section astro-ph.CO.",ml:"Covers the machine learning sections of arXiv, cs.LG and stat.ML."};
const dealt={};
async function deal(same=()=>cur==="start"){
  try{const f=st.f,d=await list27(f,"spec");if(!same()||st.f!==f)return;
    // each of the three: of 40 random predictions, the one whose concepts are least common in the list
    if(!d.use){d.use=new Uint32Array(d.cn.length);for(const r of d.rows)for(const c of r)d.use[c]++}
    const I=new Set(),pre=((await getJSON("data/picks.json"))[f]||[]),at=dealt[f]||0;if(!same()||st.f!==f)return;pre.slice(at,at+3).forEach(r=>I.add(r-1));dealt[f]=at+3;
    for(let k=I.size;k<3;k++){let b=-1,bv=1e18;for(let q=0;q<40;q++){const i=Math.floor(Math.random()*d.cutoff);if(I.has(i)||pre.includes(i+1)||(d.first&&d.first[i]!==i)||(d.idea&&new Set(d.rows[i].map(c=>d.idea[c])).size<4))continue;const v=d.rows[i].reduce((s,c)=>s+Math.log(d.use[c]),0);if(v<bv){bv=v;b=i}}if(b>=0)I.add(b)}
    $("s3").innerHTML=[...I].map(i=>`<div class="tile"><small>Rank ${fmt(i+1)}</small>${set27(d,i,!!d.idea,()=>false)}</div>`).join("")}catch(e){$("s3").textContent=fail("The 2027 list",e)}
}
$("again").addEventListener("click",()=>deal());
$("s2").addEventListener("click",e=>{const b=e.target.closest("[data-story]");if(!b)return;location.hash="#concepts";setTimeout(()=>{window.drawTopic(+b.dataset.story);$("v-takeoff").scrollIntoView({block:"center"})},60)});
/* a small line graph: grey up to the call, coloured after it */
function spark(y,n,flag,up,w=150,h=34,mark=true){
  const mx=Math.max(...n,1e-9),X=k=>3+(w-6)*k/(Math.max(1,y.length-1)),Y=v=>h-4-(h-8)*v/mx,k=y.indexOf(flag),c=up?"#6ea8fe":"#ff7a45",P=(a,b)=>n.slice(a,b).map((v,i)=>(i?"L":"M")+X(a+i).toFixed(1)+","+Y(v).toFixed(1)).join("");
  return`<svg class="sp" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true"><line x1="${X(k)}" x2="${X(k)}" y1="0" y2="${h}" stroke="#eef1f4" stroke-width="1.2" stroke-dasharray="3 3" opacity=".75"/><path d="${P(0,k+1)}" fill="none" stroke="#98a1ab" stroke-width="2"/>${k<n.length-1?`<path d="${P(k,n.length)}" fill="none" stroke="${c}" stroke-width="2.5"/>`:""}${mark?`<circle cx="${X(k)}" cy="${Y(n[k])}" r="3.5" fill="${c}"/>`:""}</svg>`}

/* ---------- predictions, every year in the same table ---------- */
const PN=100;let pn=PN,tm,all=false,want="";
/* Which predictions say the same thing: same ideas as an earlier one. Only for display; numbers are always those of the locked file. x = <field>_2027_<list>_ideas.json, used only if it was made for this very file. */
function y7ideas(d,x){
  if(!x||x.sha256!==d.sha256||x.idea.length!==d.cn.length||x.name.length!==d.cn.length)return;
  d.idea=x.idea;d.name=x.name;d.first=[];d.vars={};const seen=new Map();
  d.rows.forEach((r,i)=>{const k=[...new Set(r.map(c=>x.idea[c]))].sort((a,b)=>a-b).join();if(seen.has(k)){const h=seen.get(k);d.first[i]=h;(d.vars[h]=d.vars[h]||[]).push(i)}else{seen.set(k,i);d.first[i]=i}});
  d.folded=d.rows.length-seen.size;d.open=new Set();
}
/* a concept matches a search if any name of its idea does */
function y7match(d,words){const own=d.cn.map((s,i)=>words.every(x=>d.lc[i].includes(x)||(d.name&&d.name[i].toLowerCase().includes(x))));if(!d.idea)return new Set(own.map((v,i)=>v?i:-1).filter(i=>i>=0));
  const I=new Set(d.idea.filter((v,i)=>own[i]));return new Set(d.idea.map((v,i)=>I.has(v)?i:-1).filter(i=>i>=0))}
/* folded view: one chip an idea, readable name. Otherwise the names of the locked file; a bare number gets its meaning. */
function y7chips(d,i,fold,hit){const bare=/^(MESH:)?[CDQ]?\d{2,}$|^OMIM \d+$/,r=d.rows[i];
  if(!fold)return r.map(c=>`<span class="chip${hit(c)?" hit":""}">${esc(d.name&&bare.test(d.cn[c])?d.name[c]:d.cn[c])}</span>`).join("");
  const g=new Map();r.forEach(c=>{const k=d.idea[c];g.has(k)?g.get(k).push(c):g.set(k,[c])});
  return [...g.values()].map(cs=>`<span class="chip${cs.some(hit)?" hit":""}"${cs.length>1?` title="${esc(cs.map(c=>d.cn[c]).join(" = "))}"`:""}>${esc(d.name[cs[0]])}${cs.length>1?` <small>${cs.length} names</small>`:""}</span>`).join("")}
const Y7={};
const dots=a=>`<span class="set">${a.join(' <i aria-hidden="true">+</i> ')}</span>`;
const con=(name,hit,title)=>`<span class="c${hit?" hit":""}"${title?` title="${esc(title)}"`:""}>${name}</span>`;
const terms=()=>$("pq").value.toLowerCase().split(",").map(x=>x.trim()).filter(x=>x.length>=2);
async function predictions(){
  const f=st.f,l=st.l,yy=st.yy,same=()=>cur==="predictions"&&st.f===f&&st.l===l&&st.yy===yy,locked=yy===2027;
  $("ph").textContent=locked?`${fname()}: predictions for 2027`:`${fname()}: predictions for ${yy}${yy===2026?", checked so far":", checked"}`;
  $("pnote").textContent=COVER[st.f]+" "+(locked?"Made from papers up to December 2026. ":`Made only from papers published before ${yy}. `)+(hasMain(yy)?(l==="main"?"The main list holds the strongest combinations of the field. For bolder ones, switch to Specific.":"The specific list holds narrower combinations: fewer papers can match each one, so a hit says more."):"");
  $("wantw").hidden=locked;$("allw").hidden=true;$("pout").hidden=locked;$("plock").hidden=!locked;$("pdown").hidden=true;$("pmore").hidden=true;
  $("prows").innerHTML="";$("pstats").innerHTML="";$("pstat").textContent="Loading…";
  try{locked?await locked27(f,l,same):await checked(same)}catch(e){if(same())$("pstat").textContent=fail("This list",e)}
}
async function list27(f,l){
  let d=Y7[f+l];if(d)return d;
  const base=`data/${f}_2027_${l==="main"?"list":"spec"}`;d=await getJSON(base+".json");d.lc=d.cn.map(s=>s.toLowerCase());
  try{const x=await getJSON(base+"_ideas.json");if(!d.idea)y7ideas(d,x)}catch(e){}
  return Y7[f+l]=d}
const BARE=/^(MESH:)?[CDQ]?\d{2,}$|^OMIM \d+$/;
function set27(d,i,fo,hit){const r=d.rows[i];if(!fo)return dots(r.map(c=>con(esc(d.name&&BARE.test(d.cn[c])?d.name[c]:d.cn[c]),hit(c))));
  const g=new Map();r.forEach(c=>{const k=d.idea[c];g.has(k)?g.get(k).push(c):g.set(k,[c])});
  return dots([...g.values()].map(cs=>con(esc(d.name[cs[0]])+(cs.length>1?` <small>${cs.length} names</small>`:""),cs.some(hit),cs.length>1?cs.map(c=>d.cn[c]).join(" = "):"")))}
async function locked27(f,l,same){
  const d=await list27(f,l);
  if(!same())return;
  $("pstats").innerHTML=stat([[fmt(d.cutoff),st.l==="main"?"predictions before the cutoff, the length expected to work best":"predictions before the cutoff, up to three for each expected paper"],[fmt(d.rows.length),"predictions in the full list"],[fmt(d.expected),"papers expected in 2027"]]);
  const T=terms(),sets=T.map(t=>y7match(d,t.split(/\s+/))),fold=!!d.folded&&!all,hit=c=>sets.some(S=>S.has(c));
  $("allw").hidden=!d.folded;$("all").checked=all;
  const out=[];d.rows.forEach((r,i)=>{if(sets.every(S=>r.some(c=>S.has(c))))out.push(i)});
  const top=fold?out.filter(i=>d.first[i]===i||!out.length):out,inside=out.filter(i=>i<d.cutoff).length;
  $("pstat").textContent=T.length?(out.length?`${fmt(out.length)} match, ${fmt(inside)} of them before the cutoff.`:"No prediction matches. Try a shorter or more general word, or another field."):"";
  const set=(i,fo)=>set27(d,i,fo,hit);
  let cut=false;
  $("prows").innerHTML=top.slice(0,pn).map(i=>{const line=!cut&&i>=d.cutoff?(cut=true,`<tr class="cut"><td colspan="2">Cutoff at ${fmt(d.cutoff)}. Predictions below it are less certain.</td></tr>`):"";
    const v=fold&&d.vars[i]||[],open=v.length&&d.open.has(i),b=v.length?`<button class="more" data-v="${i}" aria-expanded="${!!open}">${open?"hide":"show"} ${v.length} similar</button>`:"";
    return line+`<tr><td>${fmt(i+1)}</td><td>${set(i,fold&&!open)}${b}</td></tr>`+(open?v.map(j=>`<tr class="var"><td>${fmt(j+1)}</td><td>${set(j,false)}</td></tr>`).join(""):"")}).join("");
  $("pmore").hidden=top.length<=pn;$("pdown").hidden=false;$("phash").textContent=d.sha256;
}
async function checked(same){
  const d=await loadYear();if(!same())return;st.d=d;const so=st.y===2026,m=d.preds.filter(p=>p.n>0).length,a=d.main;
  $("pstats").innerHTML=stat(a?[[pct1(a.came_true),`of the predictions came true${so?" so far":""}`],[pct1(a.named),`of the field's papers were named: ${fmt(a.hits)} of ${fmt(a.N)}`],[fmt(a.best),"predictions in the list*"]]
    :[[pct(m/d.preds.length),`of the strongest ${fmt(d.preds.length)} came true${so?" so far":""}`],[fmt(d.missed?d.missed.covered:d.matchedPapers),`papers named, of ${fmt(d.n_papers)}`],[fmt(d.list_size),"predictions in the list"]]);
  $("pfoot").textContent=a?`* The list ends at a length worked out from the papers of ${st.y} themselves${so?" (so far)":""}. The predictions and their order use earlier papers only.`:"";
  const T=terms(),sets=T.map(t=>{const w=t.split(/\s+/),cs=new Set(d.lc.map((s,i)=>w.every(x=>s.includes(x))?i:-1).filter(i=>i>=0));return{cs,ok:p=>p.c.some(c=>cs.has(c))||p.p.some(id=>w.every(x=>String(d.titles[id]||"").toLowerCase().includes(x)))}});
  const out=d.preds.filter(p=>(!want||(want==="yes")===(p.n>0))&&sets.every(S=>S.ok(p)));
  $("pstat").textContent=T.length||want?`${fmt(out.length)} of ${fmt(d.preds.length)} predictions shown.`:"";
  $("prows").innerHTML=out.slice(0,pn).map(p=>{const id=p.p[0],u=id&&link(id,st.f),t=esc(d.titles[id]||"(title not available)");
    const res=p.n?`${u?`<a href="${u}" target="_blank" rel="noopener">${t}</a>`:t}${p.n>1?` <small>and ${fmt(p.n-1)} more</small>`:""}`:`<span class="none">${so?"No paper yet":p.later?"Studied in "+p.later:"No match found (in the current database)"}</span>`;
    return`<tr><td>${fmt(p.r)}</td><td>${dots(p.c.map(c=>con(esc(d.concepts[c]),sets.some(S=>S.cs.has(c)))))}</td><td class="res">${res}</td></tr>`}).join("");
  $("pmore").hidden=out.length<=pn;
}
$("pq").addEventListener("input",()=>{clearTimeout(tm);tm=setTimeout(()=>{pn=PN;predictions()},180)});
$("want").addEventListener("change",e=>{want=e.target.value;pn=PN;predictions()});
$("all").addEventListener("change",e=>{all=e.target.checked;pn=PN;predictions()});
$("pmore").addEventListener("click",()=>{pn+=PN;const y=scrollY;predictions().then(()=>scrollTo(0,y))});
$("prows").addEventListener("click",e=>{const b=e.target.closest("button[data-v]");if(!b)return;const d=Y7[st.f+st.l],i=+b.dataset.v,y=scrollY;d.open.has(i)?d.open.delete(i):d.open.add(i);predictions().then(()=>{scrollTo(0,y);const n=$("prows").querySelector(`button[data-v="${i}"]`);if(n)n.focus({preventScroll:true})})});
const q2=s=>`"${String(s).replace(/"/g,'""')}"`;
function csv(name,t){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["\ufeff"+t],{type:"text/csv"}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
$("pdown").addEventListener("click",()=>{const d=Y7[st.f+st.l];if(d)csv(`${st.f}_2027_${st.l==="main"?"main":"specific"}_predictions.csv`,"rank,before_cutoff,concept_1,concept_2,concept_3,concept_4\n"+d.rows.map((r,i)=>[i+1,i<d.cutoff?"yes":"no",...r.map(c=>q2(d.cn[c]))].join(",")).join("\n"))});

/* ---------- rising and fading concepts: versions A and B; past calls with the years after them ---------- */
const AB={A:{who:"Concepts with fewer than 30 papers in the year of the call.",up:"its share of the field's papers is at least 25% higher in any of the next five years",down:"its share is at least 20% lower in any of them",ago:"The graphs show the years the call was made on and the next year."},
  B:{who:"Concepts of any size.",up:"its average share of the field's papers over the next five years is above its average over the three years before",down:"that average is below",ago:"The graphs show the three years the call was made on and the five years after."}};
let cn=15;
async function calls(){
  const f=st.f,v=st.ab,t=st.cy,[P,D]=await Promise.all([getJSON(`data/${f}_past_calls.json`),getJSON(`data/${f}_2027_concepts.json`)]);
  const k0=P.first,share=(c,y)=>c.map((n,i)=>1000*n/P.papers[y[i]-k0]),R={};
  for(const w of ["rising","fading"]){
    if(t===2027){const y=[2024,2025,2026];R[w]=D[v+"_"+w].map((r,i)=>({r:i+1,name:r[0],y,c:r.slice(1),n:share(r.slice(1),y)}));continue}
    const last=v==="A"?t+1:Math.min(t+5,2026),y=[];for(let a=t-2;a<=last;a++)y.push(a);
    R[w]=P.calls[`${t} ${v} ${w}`].rows.map(([i,ok],k)=>{const c=y.map(a=>P.n[i][a-k0]);return{r:k+1,name:P.names[i].replace(/^n:/,""),y,c,n:share(c,y),ok}})}
  const score=w=>{let a=0,b=0,q=0;for(const s of t===2027?[2018,2019,2020,2021]:[t]){const x=P.calls[`${s} ${v} ${w}`];a+=x.right;b+=x.total;q+=x.all*x.total}return[pct(a/b),pct(q/b)]};
  return{R,total:w=>t===2027?D[v+"_"+w].length:P.calls[`${t} ${v} ${w}`].total,score,sha:D.sha256,papers:P.papers,k0}
}
let CK=null;
async function concepts(){
  const f=st.f,v=st.ab,t=st.cy,same=()=>cur==="concepts"&&st.f===f&&st.ab===v&&st.cy===t,Z=AB[v];
  $("ch").textContent=t===2027?`${fname()}: what will rise and fade from 2027`:`${fname()}: calls made at the end of ${t}, checked`;
  $("cnote").textContent=`${Z.who} A rising call comes true when ${Z.up}; a fading call, when ${Z.down}.${f==="ph"?" Papers on COVID-19 are left out.":""} ${t===2027?"":Z.ago}`;
  let K;try{K=await calls()}catch(e){if(same())$("cstat").textContent=fail("The concepts",e);return}
  if(!same())return;CK=K;
  const [u,ua]=K.score("rising"),[d,da]=K.score("fading"),when=t===2027?"of past rising":"of these rising",wh2=t===2027?"of past fading":"of these fading";
  $("cstats").innerHTML=stat([[u,`${when} calls came true; ${ua} of all concepts did`],[d,`${wh2} calls came true; ${da} of all concepts did`]]);
  const w=$("cq").value.toLowerCase().trim().split(/\s+/).filter(Boolean);let more=false,none=0;
  const big=$("csort").value==="big"&&t!==2027,gain=r=>{const m=a=>a.reduce((x,y)=>x+y,0)/a.length;return Math.log((m(r.n.slice(3))+.2)/((v==="A"?r.n[2]:m(r.n.slice(0,3)))+.2))};
  $("w-csort").hidden=t===2027;
  for(const k of ["rising","fading"]){const s=k==="rising"?1:-1;let S=K.R[k].filter(r=>w.every(x=>r.name.toLowerCase().includes(x)));if(big)S=[...S].sort((a,b)=>s*(gain(b)-gain(a)));more=more||S.length>cn;none+=S.length;
    $("c"+k).innerHTML=S.slice(0,cn).map(r=>`<tr><td>${fmt(r.r)}</td><td><button class="lk" data-w="${k}" data-r="${r.r}">${esc(r.name)}</button></td><td>${spark(r.y,r.n,t===2027?2026:t,s>0,150,34)}</td><td>${r.ok==null?`${fmt(r.c[2])}`:r.ok?'<span class="yes" title="came true">✓</span>':'<span class="no" title="did not come true">✗</span>'}</td></tr>`).join("");$("n"+k).textContent=fmt(K.total(k));$("o"+k).textContent=t===2027?"2026 papers":"Right"}
  $("cstat").textContent=w.length&&!none?"No called concept matches. Try a shorter word, or another field.":"";$("cmore").hidden=!more;$("clock").hidden=t!==2027;$("cdown").hidden=t!==2027;$("chash").textContent=K.sha;
  $("cfoot").textContent=t===2027?"Final score in January 2032. Past calls are those of 2018 to 2021.":`The page holds the 200 strongest calls of each kind; the percentages count all of them.${t===2021?" 2026 holds papers to late in the year.":""}`;
}
$("cq").addEventListener("input",()=>{cn=15;concepts()});$("csort").addEventListener("change",()=>{cn=15;concepts()});
$("cmore").addEventListener("click",()=>{cn+=50;concepts()});
for(const k of ["rising","fading"])$("c"+k).addEventListener("click",e=>{const tr=e.target.closest("tr"),b=tr&&tr.querySelector("button");if(!b||!CK)return;const r=CK.R[k][+b.dataset.r-1],t=st.cy,up=k==="rising",m=a=>a.reduce((x,y)=>x+y,0)/a.length,fl=t===2027?2026:t;
  const means=st.ab==="B"?[[fl-2,fl,m(r.n.slice(0,3)),0],...(r.n.length>3?[[fl+1,r.y[r.y.length-1],m(r.n.slice(3)),1]]:[])]:null;
  window.drawTopic({dir:up?"up":"down",fk:st.f,t:r.name,flag:fl,y:r.y,n:r.n,c:r.c,unit:"Papers with the concept in 1,000 papers of the field",means,until:t===2027?(st.ab==="A"?2027:2031):0,call:`end of ${fl}, number ${fmt(r.r)} of ${fmt(CK.total(k))} calls`,
    pay:`${r.name}: called to ${up?"rise":"fade"} at the end of ${fl}.${r.ok==null?"":r.ok?" The call came true.":" The call did not come true."}${!means?"":means.length>1?" Dashed lines: averages before and after the call.":` Dashed line: the average ${up?"it has to beat":"it should fall below"}.`}`});
  $("v-takeoff").scrollIntoView({block:"center",behavior:"smooth"})});
$("cdown").addEventListener("click",async()=>{const d=await getJSON(`data/${st.f}_2027_concepts.json`);csv(`${st.f}_2027_concepts_${st.ab}.csv`,"call,rank,concept,papers_2024,papers_2025,papers_2026\n"+["rising","fading"].flatMap(k=>d[st.ab+"_"+k].map((r,i)=>[k,i+1,q2(r[0]),...r.slice(1)].join(","))).join("\n"))});

/* ---------- map ---------- */
const ABOUT={man:"Each see-through tetrahedron is one prediction, its corners the four concepts. Predictions that share concepts pull together into clouds.",spec:"The same predictions placed by the spectrum of the hypergraph: its main directions of variation. Arms are research communities; bridges are ideas between them.",web:"The most frequent concepts and the links between them, coloured by research community.","3d":"The field as a landscape. Peaks are its busiest topics, valleys the ground between them. Drag to turn it, click a point to see its links.",topo:"The landscape from above."};
const about=()=>{$("mabout").textContent=ABOUT[st.mv]};
async function map(){
  const f=st.f,l=st.l,y=st.y,same=()=>cur==="map"&&st.f===f&&st.l===l&&st.y===y;
  about();$("mh").textContent=`${fname()}: the ${y} forecast in space`;$("mload").hidden=false;$("mload").textContent="Loading the map…";
  try{const d=await loadYear();if(!same())return;$("mload").textContent="Laying out the map…";await new Promise(r=>setTimeout(r,20));if(!same())return;layout(d);st.d=d;$("mload").hidden=true;search();M1.draw(true)}
  catch(e){if(same())$("mload").textContent=fail("The map",e)}
}
function card(p,hits){
  const d=st.d,id=p.p[0],u=id&&link(id,st.f),t=esc(d.titles[id]||"(title not available)");
  return`<button class="card${st.sel===p.i?" on":""}" data-i="${p.i}"><span class="rk">${fmt(p.r)}</span><span>${dots(p.c.map(c=>con(esc(d.concepts[c]),hits&&hits.has(c))))}<span class="res">${p.n?t:`<span class="none">${st.y===2026?"No paper yet":p.later?"Studied in "+p.later:"No match found (in the current database)"}</span>`}</span></span></button>`;
}
function search(){
  const d=st.d,q=$("q").value.trim().toLowerCase();let out,note,hits=null;
  if(st.node!=null&&!q){out=(d.byConcept[st.node]||[]).map(i=>d.preds[i]);hits=new Set([st.node]);note=`${fmt(out.length)} predictions with \u201c${d.concepts[st.node]}\u201d. Click it again to clear.`}
  else if(q.length>=2){const w=q.split(/\s+/),s=new Set();hits=new Set(d.lc.map((s,i)=>w.every(x=>s.includes(x))?i:-1).filter(i=>i>=0));hits.forEach(c=>(d.byConcept[c]||[]).forEach(i=>s.add(i)));out=[...s].map(i=>d.preds[i]);note=`${fmt(out.length)} predictions use a matching concept.`}
  else{out=d.preds.filter(p=>p.n>0).slice(0,60);note="Strongest predictions that came true. Click one to see it on the map."}
  out.sort((a,b)=>a.r-b.r);$("qnote").textContent=note;$("res").innerHTML=out.slice(0,150).map(p=>card(p,hits)).join("")||`<p class="none">Nothing matches in this field and year.</p>`;M1.draw();
}
$("q").addEventListener("input",()=>{if(!st.d)return;st.node=null;search()});
$("res").addEventListener("click",e=>{const c=e.target.closest(".card");if(!c)return;const i=+c.dataset.i;st.sel=st.sel===i?null:i;for(const x of $("res").querySelectorAll(".card"))x.classList.toggle("on",+x.dataset.i===st.sel);M1.draw()});

/* ---------- find a paper: every field and year at once ---------- */
const LK={rows:null,busy:false};
async function gunzipJSON(url){
  const r=await fetch(url);if(!r.ok)throw new Error(r.status);const buf=new Uint8Array(await r.arrayBuffer());
  if(buf[0]===0x1f&&buf[1]===0x8b){const t=await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).text();return JSON.parse(t)}
  return JSON.parse(new TextDecoder().decode(buf));
}
async function lookLoad(){
  if(LK.rows||LK.busy)return;LK.busy=true;const rows=[],files=[];
  for(const [f] of FIELDS)for(const y of YEARS)files.push([f,y]);
  let k=0;
  for(const [f,y] of files){$("lnote").textContent=`Loading the paper database… ${++k} of ${files.length}`;
    try{const d=await (await fetch(`data/${f}_${y}${hasMain(y)?"_main":""}_papers.json`)).json();for(const r of d.rows)rows.push({f,y,id:r[0],t:r[1],lt:String(r[1]).toLowerCase(),r:r[2]||0,c:(r[3]||[]).map(i=>d.cn[i]),L:d.list_size})}catch(e){}
    if(k%4===0&&$("lq").value.trim().length>=3){LK.rows=rows;look();LK.rows=null}}
  LK.rows=rows;LK.busy=false;$("lnote").textContent=`${fmt(rows.length)} papers in the database (${fmt(rows.filter(r=>r.r>0).length)} predicted).`;look();
}
function look(){
  if(!LK.rows){lookLoad();return}
  const q=$("lq").value.trim().toLowerCase();if(q.length<3){$("lres").innerHTML="";$("lnote").textContent=`${fmt(LK.rows.length)} papers in the database (${fmt(LK.rows.filter(r=>r.r>0).length)} predicted). Type at least three letters.`;return}
  const w=q.split(/\s+/),hit=LK.rows.filter(r=>w.every(x=>r.lt.includes(x)));
  const fn=k=>FIELDS.find(x=>x[0]===k)[1];
  $("lnote").textContent=hit.length?`${fmt(hit.length)} paper${hit.length===1?"":"s"} found; ${fmt(hit.filter(r=>r.r>0).length)} predicted.${hit.length>100?" Showing 100.":""}`:"";
  $("lres").innerHTML=hit.length?hit.sort((a,b)=>(b.r>0)-(a.r>0)||a.r-b.r).slice(0,100).map(r=>{const u=link(r.id,r.f),t=esc(r.t);
    return`<div class="card flat"><div class="meta" style="margin:0 0 6px"><span style="color:var(--ink);font-weight:600">${fn(r.f)} · ${r.y}</span>${r.r?`<span style="color:var(--warm)">Matches prediction ${fmt(r.r)} of ${fmt(r.L)} in that year's list</span>`:`<span style="color:var(--cool)">Not predicted: a target paper of ${r.y}, but no prediction in the list named it</span>`}</div>
    <div class="paper${r.r?"":" no"}" style="margin-top:0">${u?`<a href="${u}" target="_blank" rel="noopener">${t}</a>`:t}</div>${r.r?`<div class="chips" style="margin-top:8px">${r.c.map(c=>`<span class="chip">${esc(c.replace(/^n:/,""))}</span>`).join("")}</div>`:""}</div>`}).join("")
    :`<div class="empty">Not in the database. The paper is from a year that was not forecast here, is outside these five fields, or had fewer than four concepts and so was not a forecast target.</div>`;
}
$("lq").addEventListener("input",()=>{clearTimeout(LK.tm);LK.tm=setTimeout(look,200)});

/* ---------- examples ---------- */
async function examples(){
  $("eh").textContent=`${fname()}: what a prediction would let someone do a year early`;
  let R;try{R=await getJSON("data/impact.json")}catch(e){$("enote").textContent=fail("The examples",e);return}
  if(cur!=="examples")return;const rows=R.filter(r=>r.f===st.f);
  $("ex").innerHTML=rows.map(r=>{const lk=link(r.id,r.f),t=esc(r.t);return`<article class="ex"><div><p class="when">Predicted for ${r.y}, rank ${fmt(r.r)} in the list</p>${dots(r.c.map(c=>con(esc(c))))}<p class="pt">${lk?`<a href="${lk}" target="_blank" rel="noopener">${t}</a>`:t}</p></div><div><p><b>${esc(r.who)}</b></p><p>${esc(r.act)}</p><p class="why">${esc(r.why)}</p></div></article>`}).join("");
}

/* ---------- views ---------- */
function view(){
  let h=(location.hash||"#start").slice(1);h=MOVED[h]||h;cur=VIEWS.includes(h)?h:"start";
  for(const k of VIEWS)$("v-"+k).hidden=k!==cur;
  for(const a of $("tabs").querySelectorAll("a"))a.getAttribute("href")==="#"+cur?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current");
  bar();({predictions,start,concepts,map,paper:look,record(){},invest:growth,design(){},examples})[cur]();
  next();
}
addEventListener("hashchange",()=>{pn=PN;st.sel=null;if(!keep)st.node=null;keep=false;view();scrollTo(0,Math.min(scrollY,$("tabs").offsetTop-12))});
addEventListener("load",()=>{view();document.dispatchEvent(new CustomEvent("field",{detail:st.f}))});
}
