// Takeoff chart: papers per year on one real topic, the year the model flagged it
// as rising (backtest, data up to that year only) and the year it took off
// (first year with at least three times the papers of the flag year).
// Source: both forecaster versions (owner D248): scripts/takeoff.py (diary R542, R577) and scripts/rise_fall_ctx.py (R583); the page does not say which.
{
const FN={ml:"Machine learning",alz:"Alzheimer's disease",br:"Breast cancer",ph:"Public health",astro:"Astronomy"};
const RAW=[
["ml", "Federated learning", 2017, 140, 2085, [1, 8, 10, 48, 180, 493, 813, 1061, 1282, 1477, 1404], "Spotting that early could help hospitals and funders back ways to train medical AI without sharing patients' records, so better diagnostic tools reach patients sooner."],
["ml", "Large language models", 2019, 115, 6991, [0, 3, 13, 32, 69, 279, 2072, 5561, 8314], "Flagged at 13 papers, three years before chat assistants reached the public; schools and employers could have prepared much earlier."],
["ml", "Language models", 2016, 99, 1414, [17, 59, 60, 95, 135, 348, 510, 621, 912, 1604, 2525, 3180], "Flagged six years before chat assistants reached the public; schools and employers could have prepared much earlier."],
["ml", "Pre-trained models", 2017, 150, 2085, [0, 5, 9, 28, 108, 135, 182, 223, 312, 412, 310], "Models trained once and reused for many tasks cut the cost of AI for hospitals and small labs; funders could back shared models early."],
["ml", "Self-attention", 2019, 229, 6991, [2, 17, 68, 97, 140, 182, 167, 231, 235], "Attention is the core of today's language models; seeing it rise would have pointed funders at the technology behind them."],
["ml", "Reinforcement learning", 2016, 17, 1414, [65, 96, 203, 388, 757, 1569, 1851, 1962, 2196, 2431, 2865, 4148], "Reinforcement learning later shaped robotics and the training of chat assistants; universities could have grown courses in time."],
["ml", "Knowledge distillation", 2016, 6, 1414, [1, 7, 10, 24, 58, 143, 241, 278, 355, 413, 514, 592], "Shrinking big models to run on phones and hospital devices makes AI usable where there is no data centre."],
["ml", "Explainable deep learning", 2018, 298, 3583, [1, 6, 9, 45, 41, 43, 51, 51, 36, 41], "Doctors and regulators need to see why a model decides; early warning helps them prepare rules and training before such tools arrive."],
["ml", "Self-supervised learning", 2018, 298, 3583, [4, 18, 36, 142, 350, 483, 658, 715, 718, 624], "Models that learn from unlabelled data cut the cost of expert labelling, which matters most for medical images and rare languages."],
["ml", "Graph neural networks", 2018, 87, 3583, [6, 32, 97, 364, 746, 1041, 1373, 1593, 1971, 1866], "Graph methods went on to power drug discovery and protein design; an early signal tells labs where to hire and train."],
["ml", "Attention mechanism", 2017, 172, 2085, [30, 37, 75, 177, 458, 565, 580, 605, 657, 1012, 1296], "Attention is the core of today's language models; seeing it rise in 2017 would have pointed funders at the technology behind them."],
["ml", "Explainable AI", 2017, 30, 2085, [3, 19, 32, 85, 254, 297, 335, 444, 521, 650, 713], "Doctors and regulators need to see why a model decides; early warning helps them prepare rules and training before such tools arrive."],
["ml", "Code generation", 2019, 369, 6990, [5, 17, 22, 23, 38, 62, 145, 270, 440], "AI that writes software changed programming work; an early signal helps companies and schools retrain people in time."],
["alz", "Aducanumab", 2017, 1, 2429, [5, 15, 9, 3, 10, 27, 112, 115, 67, 82, 50], "An early signal like that helps clinics and funders prepare trials and care for the first antibody drugs that target the disease itself."],
["alz", "Gut microbiome", 2017, 139, 2429, [2, 10, 11, 25, 52, 59, 79, 92, 95, 155, 180], "Gut bacteria may shape the ageing brain; an early signal helps labs and funders set up the studies that test it."],
["alz", "Phosphorylated tau 181 (p-tau181)", 2018, 163, 2584, [13, 20, 12, 18, 19, 35, 55, 77, 89, 113], "p-tau181 became one of the first blood tests for Alzheimer's; labs can prepare cheap blood tests in place of brain scans."],
["alz", "Glial fibrillary acidic protein (GFAP)", 2016, 54, 2480, [36, 39, 30, 33, 39, 29, 46, 48, 82, 114, 168, 240], "GFAP became one of the blood markers for Alzheimer's; an early signal helps labs prepare cheap blood tests in place of brain scans."],
["alz", "Subjective cognitive decline", 2017, 217, 2429, [12, 21, 28, 33, 37, 69, 68, 103, 99, 74, 91], "People who notice their own memory slipping are the group where prevention can start; early attention helps clinics set up screening."],
["alz", "Metabolomics", 2016, 138, 2480, [24, 16, 13, 22, 22, 43, 40, 39, 24, 38, 60, 84], "Measuring the body's small molecules gives new clues for diagnosis; labs can plan equipment and training ahead."],
["alz", "Disease-modifying treatment", 2016, 228, 2480, [12, 12, 9, 13, 18, 27, 27, 30, 33, 41, 63, 40], "The shift from easing symptoms to slowing the disease changed what trials and clinics prepare for."],
["alz", "Anti-amyloid therapy", 2018, 250, 2584, [21, 25, 17, 24, 29, 65, 48, 72, 85, 76], "Clinics needed scanners, infusion capacity and safety monitoring for these drugs; knowing early gives time to build them."],
["alz", "Tau hyperphosphorylation", 2020, 228, 3145, [7, 13, 8, 20, 31, 23, 36, 43], "Tau is a main target for the next drugs after amyloid; funders can back the labs that test them sooner."],
["alz", "All-cause dementia", 2021, 258, 3279, [16, 15, 10, 40, 49, 31, 31], "Studies of dementia from any cause guide care planning for ageing populations; health systems can budget for it earlier."],
["br", "Circulating tumour DNA", 2017, 146, 1470, [16, 29, 16, 28, 37, 41, 42, 59, 51, 65, 96], "Seeing that early helps hospitals plan for blood tests that track a patient's cancer without a biopsy."],
["br", "PD-L1 expression", 2016, 1, 1537, [2, 10, 13, 25, 25, 44, 52, 47, 44, 39, 52, 52], "Ranked first of 1,537 topics; PD-L1 decides who benefits from immunotherapy, so labs could prepare the tests before the drugs were approved for breast cancer."],
["br", "Long non-coding RNA", 2017, 10, 1470, [19, 30, 17, 34, 37, 76, 54, 23, 19, 29, 47], "A new class of molecules to study for diagnosis and treatment; labs can retool early."],
["br", "Abemaciclib", 2017, 3, 1470, [0, 5, 11, 17, 14, 19, 24, 26, 36, 33, 58], "Ranked third of 1,470 topics the year the drug was approved; hospitals can prepare to give it and to manage its side effects."],
["br", "Tumour immune microenvironment", 2018, 16, 1412, [19, 31, 21, 29, 63, 55, 56, 66, 100, 127], "The immune cells around a tumour decide how well immunotherapy works; labs can plan the tissue tests that measure them."],
["br", "Immune cell infiltration", 2018, 14, 1412, [4, 9, 8, 17, 33, 41, 45, 41, 85, 118], "How many immune cells enter a tumour predicts response to treatment; pathology services can prepare to score it."],
["br", "Deep learning", 2021, 73, 1401, [8, 14, 8, 9, 13, 27, 40], "AI that reads mammograms and tissue slides; screening programmes can plan for it and train staff."],
["ph", "Pandemic preparedness", 2019, 85, 5397, [29, 32, 14, 431, 207, 32, 20, 67, 95], "Flagged from papers up to 2019, the year before COVID-19; health agencies could have checked their plans and stockpiles."],
["ph", "Oral PrEP", 2019, 19, 5397, [9, 20, 8, 11, 10, 25, 23, 39, 61], "Pills that prevent HIV; health departments can plan clinics, supply and outreach before demand rises."],
["ph", "PrEP access", 2017, 523, 5255, [5, 10, 9, 17, 30, 14, 24, 31, 26, 29, 45], "Getting HIV prevention pills to the people who need them; clinics can plan outreach and supply."],
["astro", "JWST (James Webb Space Telescope)", 2016, 95, 1282, [21, 20, 11, 23, 29, 29, 31, 28, 99, 169, 229, 254], "Flagged six years before the telescope's first images; universities could train the people who would analyse its data."],
["astro", "Pulsar timing arrays", 2016, 8, 1282, [13, 17, 18, 19, 22, 19, 32, 32, 40, 143, 129, 122], "Pulsar timing gave the first evidence for a background of gravitational waves in 2023; observatories can plan radio-telescope time early."],
["astro", "Axion-like particles", 2016, 79, 1282, [18, 18, 9, 30, 32, 37, 44, 45, 38, 47, 63, 72], "A leading dark-matter candidate; funders can back the detectors that search for it sooner."],
["astro", "Gravitational wave background", 2016, 32, 1282, [12, 22, 25, 26, 35, 29, 66, 77, 75, 142, 138, 134], "The slow hum of merging black holes across the universe; an early signal helps plan the telescopes and data teams that listen for it."],
["astro", "Cosmic dawn", 2017, 62, 1193, [25, 25, 16, 53, 52, 41, 49, 53, 68, 67, 72], "Knowing that early lets observatories and funders plan radio-telescope time and train the people who search for the first stars' faint signal."],
["astro", "Reheating", 2019, 2, 1278, [40, 39, 9, 27, 20, 24, 28, 31, 37], "Ranked second of 1,278 topics; theory groups can steer students to a question about how the early universe filled with matter."],
["astro", "NANOGrav", 2022, 11, 1411, [16, 19, 9, 59, 31, 18], "Flagged the year before NANOGrav reported evidence for a background of gravitational waves; observatories can plan follow-up time."],
["astro", "Cosmological tensions", 2020, 32, 1295, [19, 41, 22, 27, 36, 54, 67, 69], "Disagreements in how fast the universe expands drive new surveys; agencies can plan which ones to fund."],
];
// Fading examples (owner D241; hypergraph model, diary R583): flagged in the bottom tenth, counts from two years before the flag.
const FADE=[
["ml", "Gibbs sampler", 2018, 268, 3583, [11, 12, 19, 8, 10, 11, 7, 13, 18, 10], "An older sampling method lost ground as the field grew around deep learning; courses can update what they teach in time."],
["ml", "Hinge loss", 2018, 210, 3583, [9, 4, 18, 15, 15, 9, 12, 8, 13, 6], "The loss function of older support-vector methods kept losing ground to deep learning; courses can update what they teach in time."],
["alz", "Nicotinic acetylcholine receptors", 2016, 54, 2480, [6, 3, 17, 11, 7, 6, 6, 5, 2, 7, 5, 8], "Several drugs aimed at these receptors failed in trials in the mid-2010s; seeing the work fade tells funders where not to add money."],
["alz", "Han Chinese population", 2016, 135, 2480, [14, 5, 20, 4, 4, 2, 2, 3, 2, 3, 1, 2], "A burst of gene studies in one population was not repeated; planners can tell a one-off from a lasting line of work."],
["br", "TWIST1 (gene)", 2017, 141, 1470, [14, 7, 18, 13, 12, 6, 7, 0, 1, 4, 2], "A gene once studied as a driver of tumour spread drew less work after its peak year; funders can move money to the targets that replace it."],
["br", "EpCAM (cell adhesion molecule)", 2017, 74, 1470, [12, 6, 19, 9, 10, 6, 5, 6, 7, 9, 11], "Work on a surface marker used to catch tumour cells in blood fell back after a peak; labs planning such tests can weigh newer markers."],
["br", "MammaPrint (gene test)", 2016, 107, 1537, [9, 8, 18, 8, 4, 4, 6, 12, 9, 5, 11, 16], "Studies of a 70-gene test for breast cancer risk peaked in 2016, the year its large trial reported, then fell back; planners can tell a trial-year burst from a trend."],
["ph", "Antimicrobial resistance surveillance", 2017, 169, 5255, [12, 8, 31, 9, 9, 8, 4, 3, 0, 0, 5], "A burst of surveillance reports in 2017 was not sustained; planners can tell a one-year burst from a lasting trend."],
["ph", "Translational research", 2018, 429, 5536, [12, 8, 21, 14, 4, 2, 2, 0, 3, 3], "Papers framed as moving lab results into practice fell away after 2018; funders can see such a label lose its pull."],
["ph", "Antibodies, bacterial", 2017, 509, 5255, [38, 13, 40, 25, 22, 10, 18, 1, 2, 11, 12], "Work on antibodies against bacteria dropped after its peak; vaccine and test makers can see the turn a year early."],
["astro", "Swampland conjectures", 2018, 1, 1209, [0, 0, 31, 24, 16, 11, 6, 8, 4, 6], "Ranked first of 1,209 topics to fall; a burst of string-theory papers in 2018 faded year by year, so theory groups can tell a passing debate from a lasting direction."],
["astro", "GW150914 (first gravitational wave)", 2016, 16, 1282, [0, 1, 42, 6, 4, 3, 3, 0, 2, 2, 3, 1], "The first gravitational-wave detection drew 42 papers in 2016; the field then moved on to newer events, as the forecast expected."],
];
const RISE_C="#6ea8fe",FADE_C="#ff7a45";
// accuracy per field, forecasts for 2017 to 2019 (diary R583, hypergraph model): rising flags that grew, fading flags that shrank, and all topics
// D250: one measure: flags of 2016-2018 that came true in any of the next five years (rising: share +25% or more; fading: -20% or more), with all concepts (diary R585)
const FACC={br:[67,39,94,78],alz:[63,35,91,73],ph:[67,42,97,87],astro:[57,38,90,74],ml:[40,28,91,75]};
const low=t=>/^[A-Z][a-z]/.test(t)?t[0].toLowerCase()+t.slice(1):t;
const rankTxt=(rk,of)=>of?rk.toLocaleString()+" of "+of.toLocaleString():(rk===1?"first":rk.toLocaleString());
const TK=RAW.map(([f,t,flag,rk,of,n,why])=>{const y=n.map((_,k)=>flag-2+k),b=n[2],ti=n.findIndex((v,k)=>k>2&&v>=3*b);
 return{dir:"up",fk:f,f:FN[f],t,flag,rank:rankTxt(rk,of),y,n,
  pay:`The model flagged ${low(t)} as rising in ${flag}, ranked ${rank(rk,of)} topics, when ${b} papers in the sample used it; by ${y[ti]} there were ${n[ti].toLocaleString()}. ${why}`}}).concat(
 FADE.map(([f,t,flag,rk,of,n,why])=>{const y=n.map((_,k)=>flag-2+k),b=n[2],ti=n.findIndex((v,k)=>k>2&&v<=b/2);
 return{dir:"down",fk:f,f:FN[f],t,flag,rank:rankTxt(rk,of),y,n,
  pay:`The model flagged ${low(t)} as fading in ${flag}, ranked ${rk.toLocaleString()} for expected fall among ${of?of.toLocaleString():"all the field's"} topics, when ${b} papers in the sample used it; by ${y[ti]} there were ${n[ti].toLocaleString()}. ${why}`}}));
function rank(rk,of){return of?`${rk.toLocaleString()} of ${of.toLocaleString()}`:(rk===1?"first of all":rk.toLocaleString()+" of all")}
const root=document.getElementById("v-takeoff");
if(root){
 root.innerHTML=`<h2 id="tkhead"></h2>
 <p class="note" id="tknote"></p>
 <div class="pick" id="tkpick" role="group" aria-label="Topic" style="margin-top:8px"></div>
 <figure class="tkfig"><svg id="tksvg" viewBox="0 0 760 380" role="img"></svg><div class="tktip" id="tktip" hidden></div></figure>
 <p class="tkpay" id="tkpay"></p>
 <details class="tktab"><summary>Table</summary><div id="tktab"></div></details>`;
 const pick=root.querySelector("#tkpick"),svg=root.querySelector("#tksvg"),tip=root.querySelector("#tktip");
 // owner D241: no field picker of its own; the tab follows the page's field buttons (#fields, st.f)
 // the page keeps its state inside a block (st is not global), so read the pressed field button
 const pageField=()=>{const b=document.querySelector('#fields button[aria-pressed="true"]');return b&&FN[b.dataset.f]?b.dataset.f:"br"};
 function header(fk){const a=FACC[fk];
  root.querySelector("#tkhead").textContent=`${FN[fk]}: within five years of the flag, ${a[0]}% of topics flagged as rising grew by a quarter or more (${a[1]}% of all topics), and ${a[2]}% of those flagged as fading lost a fifth or more (${a[3]}%).`;
  root.querySelector("#tknote").innerHTML=`Each year the model read only the papers published up to then, both each topic's own past and how the topics it appears with were moving, and flagged the tenth of topics it expected to grow fastest (<span style="color:${RISE_C}">\u25B2 rise</span>) and the tenth it expected to shrink most (<span style="color:${FADE_C}">\u25BC fade</span>). Across all topics in ${FN[fk].toLowerCase().replace("alzheimer's","Alzheimer's")}, ${a[1]}% grew and ${a[3]}% shrank. A rising topic "took off" in the first year with at least three times the papers of its flag year; a fading topic "faded" in the first year with half or fewer.`}
 function topics(fk){pick.innerHTML="";header(fk);TK.forEach((e,i)=>{if(e.fk!==fk)return;const b=document.createElement("button");b.dataset.i=i;
  b.innerHTML=`<span style="color:${e.dir==="up"?RISE_C:FADE_C}">${e.dir==="up"?"\u25B2 rise":"\u25BC fade"}</span> ${e.t}`;b.onclick=()=>draw(i);pick.appendChild(b)})}
 const NS="http://www.w3.org/2000/svg";
 function el(n,a,txt){const x=document.createElementNS(NS,n);for(const k in a)x.setAttribute(k,a[k]);if(txt!=null)x.textContent=txt;svg.appendChild(x);return x}
 function niceMax(v){const p=Math.pow(10,Math.floor(Math.log10(v)));for(const m of[1,1.5,2,2.5,3,4,5,6,8,10])if(m*p>=v)return m*p}
 function draw(i){
  const e=TK[i],C=e.dir==="up"?RISE_C:FADE_C,up=e.dir==="up";topics(e.fk);[...pick.children].forEach(b=>b.setAttribute("aria-pressed",+b.dataset.i===i));svg.innerHTML="";
  const L=56,R=28,T=58,B=40,W=760-L-R,H=380-T-B;
  const x0=e.y[0],x1=e.y[e.y.length-1],ym=4*niceMax(Math.max(...e.n)*1.08/4);
  const X=y=>L+(y-x0)/(x1-x0)*W,Y=v=>T+H-v/ym*H;
  const fi=e.y.indexOf(e.flag),base=e.n[fi];
  const ti=e.y.findIndex((y,k)=>k>fi&&(up?e.n[k]>=3*base:e.n[k]<=base/2)),took=e.y[ti];
  svg.setAttribute("aria-label",`${e.t}: papers per year from ${x0} to ${x1}. Model flagged it in ${e.flag}; it ${up?"took off":"faded"} in ${took}.`);
  for(let k=0;k<=4;k++){const v=ym*k/4,yy=Y(v);el("line",{x1:L,x2:L+W,y1:yy,y2:yy,stroke:"#22262c","stroke-width":1});el("text",{x:L-8,y:yy+4,"text-anchor":"end",fill:"#98a1ab","font-size":12},Math.round(v).toLocaleString())}
  e.y.forEach(y=>{if((x1-y)%2===0)el("text",{x:X(y),y:T+H+22,"text-anchor":"middle",fill:"#98a1ab","font-size":12},y)});
  el("text",{x:L,y:T-40,fill:"#98a1ab","font-size":12},"Papers per year");
  // flag line and label (label sits above the plot, clear of the data line)
  el("line",{x1:X(e.flag),x2:X(e.flag),y1:T-16,y2:T+H,stroke:"#eef1f4","stroke-width":1.5,"stroke-dasharray":"5 4"});
  el("text",{x:X(e.flag)+8,y:T-22,fill:"#eef1f4","font-size":13,"font-weight":600},up?"Model predicted the rise here":"Model predicted the fall here");
  el("text",{x:X(e.flag)+8,y:T-6,fill:"#98a1ab","font-size":12},`${e.flag}, ranked ${e.rank}`);
  // data line
  el("path",{d:e.y.map((y,k)=>(k?"L":"M")+X(y)+","+Y(e.n[k])).join(""),fill:"none",stroke:C,"stroke-width":2.5,"stroke-linejoin":"round","stroke-linecap":"round"});
  e.y.forEach((y,k)=>el("circle",{cx:X(y),cy:Y(e.n[k]),r:k===fi||k===ti?5:3,fill:k===fi||k===ti?C:"#0c0e11",stroke:C,"stroke-width":2}));
  // takeoff label: first candidate box that touches neither the data line, the flag line nor the frame
  const tx=X(took),ty=Y(e.n[ti]),l1=up?"Topic took off here":"Topic faded here",l2=up?`${took}: ${e.n[ti].toLocaleString()} papers, ${(e.n[ti]/base).toFixed(1)}× the flag year`:`${took}: ${e.n[ti].toLocaleString()} papers, down from ${base} in the flag year`;
  const bw=Math.max(l1.length*7.4,l2.length*6.6)+6,bh=34;
  const segs=e.y.slice(1).map((y,k)=>[X(e.y[k]),Y(e.n[k]),X(y),Y(e.n[k+1])]);segs.push([X(e.flag),T-16,X(e.flag),T+H]);
  const segHit=(b,[x1,y1,x2,y2])=>{for(let q=0;q<=40;q++){const px=x1+(x2-x1)*q/40,py=y1+(y2-y1)*q/40;if(px>=b[0]-4&&px<=b[2]+4&&py>=b[1]-4&&py<=b[3]+4)return true}return false};
  const ok=b=>b[0]>=L+4&&b[2]<=L+W&&b[1]>=T&&b[3]<=T+H-6&&!segs.some(sg=>segHit(b,sg))&&!e.y.some((y,k)=>X(y)>=b[0]-8&&X(y)<=b[2]+8&&Y(e.n[k])>=b[1]-8&&Y(e.n[k])<=b[3]+8);
  let best=null,bd=1e9;
  for(let by=T+4;by<=T+H-bh-6;by+=6)for(let bx=L+6;bx<=L+W-bw;bx+=6){const b=[bx,by,bx+bw,by+bh];
   const cx=Math.max(b[0],Math.min(b[2],tx)),cy=Math.max(b[1],Math.min(b[3],ty)),d=Math.hypot(cx-tx,cy-ty);
   if(d>=18&&d<bd&&ok(b)){bd=d;best=b}}
  if(best){
   const cx=Math.max(best[0],Math.min(best[2],tx)),cy=Math.max(best[1],Math.min(best[3],ty));
   el("line",{x1:tx,y1:ty,x2:cx,y2:cy,stroke:"#98a1ab","stroke-width":1,"stroke-dasharray":"2 3"});
   el("text",{x:best[0]+3,y:best[1]+13,fill:"#eef1f4","font-size":13,"font-weight":600},l1);
   el("text",{x:best[0]+3,y:best[1]+29,fill:"#98a1ab","font-size":12},l2);
  }
  // redraw the marked points over the leader
  [fi,ti].forEach(k=>el("circle",{cx:X(e.y[k]),cy:Y(e.n[k]),r:5,fill:C,stroke:"#0c0e11","stroke-width":2}));
  // hover layer
  const cross=el("line",{y1:T,y2:T+H,stroke:"#5b636d","stroke-width":1,visibility:"hidden"});
  const hit=el("rect",{x:L,y:T,width:W,height:H,fill:"transparent"});
  hit.addEventListener("pointermove",ev=>{const r=svg.getBoundingClientRect(),px=(ev.clientX-r.left)/r.width*760;
   let k=Math.round((px-L)/W*(x1-x0));k=Math.max(0,Math.min(e.y.length-1,k));
   cross.setAttribute("x1",X(e.y[k]));cross.setAttribute("x2",X(e.y[k]));cross.setAttribute("visibility","visible");
   tip.hidden=false;tip.innerHTML=`<b>${e.y[k]}</b><br>${e.n[k].toLocaleString()} papers`;
   tip.style.left=(X(e.y[k])/760*100)+"%";tip.style.top=(Y(e.n[k])/380*100)+"%"});
  hit.addEventListener("pointerleave",()=>{tip.hidden=true;cross.setAttribute("visibility","hidden")});
  root.querySelector("#tkpay").textContent=e.pay;
  root.querySelector("#tktab").innerHTML="<table><tr><th>Year</th><th>Papers</th></tr>"+e.y.map((y,k)=>`<tr><td>${y}${y===e.flag?" (flagged)":y===took?(up?" (took off)":" (faded)"):""}</td><td>${e.n[k]}</td></tr>`).join("")+"</table>";
 }
 const first=fk=>{const i=TK.findIndex(e=>e.fk===fk);return i<0?0:i};
 draw(first(pageField()));
 const fb=document.getElementById("fields");
 if(fb)fb.addEventListener("click",ev=>{if(ev.target.closest("button"))setTimeout(()=>draw(first(pageField())),0)});
}
}
