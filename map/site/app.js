'use strict';
const $=s=>document.querySelector(s), cv=$('#map'), lb=$('#labels'), g=lb.getContext('2d'), body=$('#body');
const TYPES=['Concept','Grammar','Formatting'], VARS=['concept','grammar','formatting'];
const STARTERS=[37879,37291,3505,47451,35350,13011];
const TAN=Math.tan(20*Math.PI/180), DOT=.46;   // half the field of view; dot radius in map units
let D,N,T,nb,byTheme,byId,byPeak=[],order=[],C={},W=0,H=0,dpr=1,F=1,RB=1;
const TILT={yaw:.6,pitch:.25};
// cam.m blends the two layouts: 0 is 3D, 1 is flat. flat is the view asked for, so cam.m is on its way there
let flat=false, cam={x:0,y:0,z:0,...TILT,d:200,m:0}, V={}, homeD=200, ctl=[0,0];
let on=[true,true,true], sel=null, theme=null, hits=null, hover=null, frame=0, anim=0, spin=false, exCache={}, from='';
const still=matchMedia('(prefers-reduced-motion: reduce)');

const el=(tag,props={},...kids)=>{const e=Object.assign(document.createElement(tag),props);e.append(...kids.filter(k=>k!=null));return e};
const dot=t=>{const i=el('i',{className:'dot'});i.style.background=`var(--${VARS[t]})`;return i};
const fmt=n=>n.toLocaleString('en');
const plural=(n,w)=>`${fmt(n)} ${w}${n===1?'':'s'}`;
const redraw=()=>{if(!frame)frame=requestAnimationFrame(t=>{frame=0;draw(t)})};

/* ---------- camera ---------- */
function setView(){const{yaw,pitch}=cam,cy=Math.cos(yaw),s=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  V={dir:[cp*s,sp,cp*cy],right:[cy,0,-s],up:[-sp*s,cp,-sp*cy]}}
function project(x,y,z){x-=cam.x;y-=cam.y;z-=cam.z;const{dir:d,right:r,up:u}=V,depth=cam.d-(x*d[0]+y*d[1]+z*d[2]);
  return depth<1?null:[W/2+F*(x*r[0]+z*r[2])/depth,H/2-F*(x*u[0]+y*u[1]+z*u[2])/depth,depth]}
const mix=(a,b)=>a+(b-a)*cam.m;
const at=i=>project(mix(D.x[i],D.x2[i]),mix(D.y[i],D.y2[i]),mix(D.z[i],0)), atT=i=>{const t=T[i];return project(mix(t.x,t.x2),mix(t.y,t.y2),mix(t.z,0))}, radT=i=>mix(T[i].r,T[i].r2);
// where things sit in the view asked for, even while the dots are still moving
const spot=i=>flat?[D.x2[i],D.y2[i],0]:[D.x[i],D.y[i],D.z[i]];
const fitDist=r=>r/Math.sin(Math.atan(Math.min(W,H)/2/F));
const homeDist=()=>flat?F*Math.max(...T.map(t=>Math.max((Math.abs(t.x2)+t.r2+3)/W,(Math.abs(t.y2)+t.r2+3)/H)))*2:fitDist(RB)*.86;
function resize(){const r=cv.parentElement.getBoundingClientRect(),whole=cam.d>=homeD*.999;W=r.width;H=r.height;dpr=Math.min(devicePixelRatio||1,2);
  for(const c of[cv,lb]){c.width=Math.round(W*dpr);c.height=Math.round(H*dpr)}
  F=H/2/TAN;homeD=homeDist();const c=$('#controls');ctl=[c.offsetLeft+c.offsetWidth+8,H-c.offsetTop+8];if(whole)cam.d=homeD;redraw()}
function fly(to){
  cancelAnimationFrame(anim);spin=false;to={...cam,...to,...(flat?{yaw:0,pitch:0,m:1}:{m:0})};to.d=Math.max(6,Math.min(homeD*1.5,to.d));to.yaw=cam.yaw+Math.atan2(Math.sin(to.yaw-cam.yaw),Math.cos(to.yaw-cam.yaw));
  if(still.matches){cam=to;return redraw()}
  const a={...cam},t0=performance.now();
  const step=t=>{const p=Math.max(0,Math.min(1,(t-t0)/700)),e=p<.5?4*p*p*p:1-Math.pow(-2*p+2,3)/2;for(const k of['x','y','z','yaw','pitch','m'])cam[k]=a[k]+(to[k]-a[k])*e;cam.d=a.d*Math.pow(to.d/a.d,e);if(p===1)cam=to;redraw();if(p<1)anim=requestAnimationFrame(step)};
  anim=requestAnimationFrame(step)}
const home=to=>fly({x:0,y:0,z:0,d:homeD,...to});
const facing=(x,y,z)=>{const l=Math.hypot(x,y,z)||1;return{yaw:Math.atan2(x,z),pitch:Math.max(-1.2,Math.min(1.2,Math.asin(y/l)))}};
// direction that spreads a feature's links flattest across the screen
function flattest(i){const P=nb[i].map(([j])=>[D.x[j]-D.x[i],D.y[j]-D.y[i],D.z[j]-D.z[i]]);if(P.length<2)return{};
  let best=null;for(let a=0;a<240;a++){const y=1-2*(a+.5)/240,r=Math.sqrt(1-y*y),t=a*2.39996,v=[r*Math.cos(t),y,r*Math.sin(t)];if(Math.abs(y)>.8)continue;
    const cost=P.reduce((s,p)=>s+Math.abs(p[0]*v[0]+p[1]*v[1]+p[2]*v[2]),0)*(1.15-.15*(v[0]*V.dir[0]+v[1]*V.dir[1]+v[2]*V.dir[2]));if(!best||cost<best[0])best=[cost,v]}
  return facing(...best[1])}

function flyTheme(i){const t=T[i];fly(flat?{x:t.x2,y:t.y2,z:0,d:fitDist(t.r2+2.2)}:{x:t.x,y:t.y,z:t.z,...facing(t.x,t.y,t.z),d:fitDist(t.r+2.2)})}
function flyFeature(i){const P=[i,...nb[i].map(l=>l[0])].map(spot),[x,y,z]=[0,1,2].map(k=>{const v=P.map(p=>p[k]);return(Math.min(...v)+Math.max(...v))/2});
  const far=Math.max(9,...P.map(p=>Math.hypot(p[0]-x,p[1]-y,p[2]-z)));fly({x,y,z,...(flat?{}:flattest(i)),d:Math.min(homeD,fitDist(far*1.2))})}
const hint=()=>flat?'Drag to pan. Scroll or pinch to zoom.':'Drag to rotate. Scroll or pinch to zoom. Right-drag to pan.';
function showView(){$('#v2').setAttribute('aria-pressed',flat);$('#v3').setAttribute('aria-pressed',!flat);
  cv.setAttribute('aria-label',`${flat?'2D':'3D'} map of features grouped into themes. Arrow keys ${flat?'move':'rotate'}, plus and minus zoom. The search box and lists reach every feature.`);const h=$('#hint');if(h)h.textContent=hint()}
function setFlat(f){if(f===flat||!D)return;flat=f;try{localStorage.setItem('view',f?'2d':'3d')}catch{}
  homeD=homeDist();setHover(null);showView();if(sel!=null)flyFeature(sel);else if(theme!=null)flyTheme(theme);else home(flat?{}:TILT)}

/* ---------- WebGL ---------- */
const COMMON=`uniform vec3 uC,uDir,uRight,uUp;uniform float uD,uF,uRB,uNear,uM;attribute vec3 p;attribute vec2 p2;uniform vec2 uWH;varying vec4 vC;
vec4 place(out float z){vec3 v=mix(p,vec3(p2,0.),uM)-uC;z=uD-dot(v,uDir);return vec4(dot(v,uRight)*uF/(uWH.x*.5),dot(v,uUp)*uF/(uWH.y*.5),z*1.002-2.,z);}
float fog(float z){return (1.-uM)*.72*smoothstep(-.35,1.2,(z-uD)/uRB);}`;
const PV=`attribute vec4 c;uniform float uR,uDpr,uMin;uniform vec3 uBg;varying float vS;${COMMON}
void main(){float z;gl_Position=place(z);gl_PointSize=c.a<.01?0.:clamp(uR*uF/max(z,.1)*2.,uMin,34.)*uDpr;vS=gl_PointSize;vC=vec4(mix(c.rgb,uBg,fog(z)),c.a*smoothstep(1.,1.+uNear,z));}`;
const PF=`precision mediump float;varying vec4 vC;varying float vS;uniform float uLit;void main(){vec2 q=gl_PointCoord*2.-1.;float r=length(q);if(r>1.||vC.a<.01)discard;
float s=uLit*(.16*(1.-length(q-vec2(-.3,-.35)))-.1*r);gl_FragColor=vec4(clamp(vC.rgb+s,0.,1.),vC.a*(1.-smoothstep(1.-3./max(vS,4.),1.,r)));}`;
const LV=`uniform vec4 uInk;${COMMON}
void main(){float z;gl_Position=place(z);vC=vec4(uInk.rgb,uInk.a*(1.-fog(z))*smoothstep(1.,8.,z));}`;
const LF=`precision mediump float;varying vec4 vC;void main(){gl_FragColor=vC;}`;
let gl,pp,lp,bufP,bufP2,bufC,bufL,bufI,nLines=0;
function program(v,f){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}
  gl.linkProgram(p);const u={};for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){const n=gl.getActiveUniform(p,i).name;u[n]=gl.getUniformLocation(p,n)}return{p,u,a:n=>gl.getAttribLocation(p,n)}}
function initGL(){
  gl=cv.getContext('webgl',{alpha:false,antialias:true});if(!gl)return false;
  pp=program(PV,PF);lp=program(LV,LF);const P=new Float32Array(N*3),P2=new Float32Array(N*2);for(let i=0;i<N;i++){P.set([D.x[i],D.y[i],D.z[i]],i*3);P2.set([D.x2[i],D.y2[i]],i*2)}
  bufP=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,bufP);gl.bufferData(gl.ARRAY_BUFFER,P,gl.STATIC_DRAW);bufP2=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,bufP2);gl.bufferData(gl.ARRAY_BUFFER,P2,gl.STATIC_DRAW);bufC=gl.createBuffer();bufI=gl.createBuffer();
  gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);return true}
const rgb=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
function colours(){const s=getComputedStyle(document.documentElement);for(const k of['sea','ink','dim',...VARS])C[k]=s.getPropertyValue('--'+k).trim();dirty()}
let stale=true;const dirty=()=>{stale=true;redraw()};
// which dots are bright, faint or hidden, and which links to draw
function restyle(){
  stale=false;const focus=sel!=null?new Set([sel,...nb[sel].map(l=>l[0])]):hits?hits.set:null, ht=lit(), A=new Uint8Array(N*4), cols=VARS.map(v=>rgb(C[v]));
  for(let i=0;i<N;i++){const t=D.type[i],full=focus?focus.has(i):ht!=null?D.theme[i]===ht:true;A.set(cols[t],i*4);A[i*4+3]=!on[t]?0:full?255:focus?30:theme!=null?14:40}
  gl.bindBuffer(gl.ARRAY_BUFFER,bufC);gl.bufferData(gl.ARRAY_BUFFER,A,gl.DYNAMIC_DRAW);
  const I=[];if(sel==null&&!hits)for(const[a,b]of D.links)if(on[D.type[a]]&&on[D.type[b]]&&(ht==null||(theme!=null?D.theme[a]===ht&&D.theme[b]===ht:D.theme[a]===ht||D.theme[b]===ht)))I.push(a,b);
  nLines=I.length;gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,bufI);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,new Uint16Array(I),gl.DYNAMIC_DRAW);
}
const lit=()=>sel!=null||hits?null:theme!=null?theme:hover?.theme!=null?hover.theme:null;
function uniforms(q){const u=q.u;gl.useProgram(q.p);gl.uniform3f(u.uC,cam.x,cam.y,cam.z);gl.uniform3fv(u.uDir,V.dir);gl.uniform3fv(u.uRight,V.right);gl.uniform3fv(u.uUp,V.up);gl.uniform1f(u.uD,cam.d);gl.uniform1f(u.uF,F);gl.uniform1f(u.uRB,RB);gl.uniform1f(u.uM,cam.m);attr(q.a('p'),bufP,3,gl.FLOAT,false);attr(q.a('p2'),bufP2,2,gl.FLOAT,false);gl.uniform2f(u.uWH,W,H);if(u.uNear)gl.uniform1f(u.uNear,theme!=null||sel!=null?cam.d*.55:5)}
function attr(loc,buf,n,type,norm){gl.bindBuffer(gl.ARRAY_BUFFER,buf);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,n,type,norm,0,0)}

/* ---------- drawing ---------- */
function wrap(s,n){const out=[];let l='';for(const w of s.split(' ')){if(l&&(l+' '+w).length>n){out.push(l);l=w}else l=l?l+' '+w:w}out.push(l);return out}
const boxes=[];
const free=(x,y,w,h)=>{for(const b of boxes)if(x<b[0]+b[2]&&b[0]<x+w&&y<b[1]+b[3]&&b[1]<y+h)return false;boxes.push([x,y,w,h]);return true};
const font=(size,weight)=>g.font=`${weight} ${size}px Hanken, system-ui, sans-serif`;
function text(s,x,y,size,weight,color,force,align='center'){
  const ls=Array.isArray(s)?s:[s];font(size,weight);
  const w=Math.max(...ls.map(l=>g.measureText(l).width)),h=ls.length*size*1.12,left=align==='center'?x-w/2:x;
  if(!free(left-3,y-h/2-1,w+6,h+2)&&!force)return false;
  g.textAlign=align;g.textBaseline='middle';g.lineJoin='round';g.lineWidth=4;g.strokeStyle=C.sea;g.fillStyle=color;
  ls.forEach((l,i)=>{const yy=y-h/2+(i+.5)*size*1.12;g.strokeText(l,x,yy);g.fillText(l,x,yy)});return true}
const clip=(s,n)=>s.length>n?s.slice(0,n).replace(/[\s('",:;]+\S*$/,'')+'…':s;
const inside=(x,half)=>Math.max(half+8,Math.min(W-half-8,x));
let last=0;
function draw(now=0){
  if(!D||!gl)return;
  if(spin){cam.yaw+=Math.min(50,now-last)*.00006;redraw()}last=now;
  setView();if(stale)restyle();
  const bg=rgb(C.sea).map(v=>v/255),ink=rgb(C.ink).map(v=>v/255),ht=lit();
  gl.viewport(0,0,cv.width,cv.height);gl.clearColor(...bg,1);gl.depthMask(true);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  uniforms(lp);gl.depthMask(false);gl.uniform4f(lp.u.uInk,...ink,(ht!=null?.3:mix(.05,.016))*(dpr>1?1.15:1));gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,bufI);gl.drawElements(gl.LINES,nLines,gl.UNSIGNED_SHORT,0);
  uniforms(pp);attr(pp.a('c'),bufC,4,gl.UNSIGNED_BYTE,true);gl.uniform1f(pp.u.uR,DOT);gl.uniform1f(pp.u.uDpr,dpr);gl.uniform1f(pp.u.uMin,sel!=null||hits?3:2);gl.uniform3f(pp.u.uBg,...bg);gl.uniform1f(pp.u.uLit,1-cam.m);
  gl.depthMask(sel==null&&!hits&&ht==null);gl.drawArrays(gl.POINTS,0,N);gl.disableVertexAttribArray(pp.a('c'));
  overlay(ht)}
const rad=z=>Math.max(1.5,Math.min(17,DOT*F/z));
function overlay(ht){
  g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);boxes.length=0;boxes.push([0,H-ctl[1],...ctl]);
  if(sel!=null){const s=at(sel);if(s){
    const ends=nb[sel].filter(l=>on[D.type[l[0]]]).map(l=>[l,at(l[0])]).filter(e=>e[1]).sort((a,b)=>b[1][2]-a[1][2]);g.strokeStyle=C.ink;
    for(const[[j,cos,sh],p]of ends){g.globalAlpha=Math.max(.3,Math.min(.9,.85-(p[2]-cam.d)/RB*.45));g.lineWidth=cos?1.2+Math.min(3,(cos-.1)*9):1.2+sh*.12;g.setLineDash(cos?[]:[5,4]);g.beginPath();g.moveTo(s[0],s[1]);g.lineTo(p[0],p[1]);g.stroke()}
    g.setLineDash([]);g.globalAlpha=1;
    for(const[[j],p]of ends){g.fillStyle=C[VARS[D.type[j]]];g.beginPath();g.arc(p[0],p[1],Math.max(3.5,rad(p[2])),0,7);g.fill()}
    const R=Math.max(7,rad(s[2])*1.25);g.fillStyle=C[VARS[D.type[sel]]];g.beginPath();g.arc(s[0],s[1],R,0,7);g.fill();g.lineWidth=2.5;g.stroke();
    const ls=wrap(clip(D.label[sel],70),30),off=R+6+ls.length*8;text(ls,inside(s[0],115),s[1]<off*2?s[1]+off:s[1]-off,14,700,C.ink,true);
    for(const[[j],p]of ends.reverse()){const t=clip(D.label[j],34);font(12,500);const lw=g.measureText(t).width,r=Math.max(4,rad(p[2]))+5;text(t,p[0]+r+lw>W-6?p[0]-r-lw:p[0]+r,p[1],12,500,C.ink,false,'left')}
    const seen=new Set();for(const[[j],p]of ends){const t=D.theme[j];if(seen.has(t))continue;seen.add(t);const q=atT(t);if(q)text(T[t].name,q[0],q[1]-radT(t)*F/q[2]-10,12,700,C.dim,false)}}}
  else{
    if(ht!=null){const c=atT(ht);if(c){g.strokeStyle=C.ink;g.lineWidth=1.5;g.globalAlpha=.5;g.beginPath();g.arc(c[0],c[1],(radT(ht)+1.6)*F/c[2],0,7);g.stroke();g.globalAlpha=1;
      text(T[ht].name,inside(c[0],90),Math.max(18,c[1]-(radT(ht)+1.6)*F/c[2]-14),16,700,C.ink,true)}}
    if(theme!=null&&!hits){let k=0;const zoomed=radT(theme)*F/cam.d>120;
      if(zoomed)for(const[i,p]of byTheme[theme].filter(i=>on[D.type[i]]).map(i=>[i,at(i)]).filter(e=>e[1]).sort((a,b)=>a[1][2]-b[1][2])){if(k>45)break;const ls=wrap(clip(D.label[i],44),22);if(text(ls,p[0],p[1]+rad(p[2])+3+ls.length*6.5,11.5,500,C.ink,false))k++}
    }
    if(hits)for(const i of hits.set){const p=on[D.type[i]]&&at(i);if(!p)continue;g.fillStyle=C[VARS[D.type[i]]];g.strokeStyle=C.sea;g.lineWidth=1.5;g.beginPath();g.arc(p[0],p[1],Math.max(hits.set.size>300?3:5,rad(p[2])),0,7);g.fill();g.stroke()}
    // theme names, nearest and largest first
    const linked=hits?.set.size?new Set([...hits.set].map(i=>D.theme[i])):ht!=null?new Set(D.themeLinks.filter(l=>l[0]===ht||l[1]===ht).map(l=>l[0]===ht?l[1]:l[0])):null;
    const L=T.map((t,i)=>[i,atT(i)]).filter(([i,p])=>p&&i!==ht&&(!linked||linked.has(i))&&p[2]>cam.d*(theme!=null?.5:.2)).map(([i,p])=>[i,p,radT(i)*F/p[2]]).sort((a,b)=>b[2]-a[2]);
    for(const[i,p,r]of L){const near=mix(1-Math.max(0,Math.min(1,.5+(p[2]-cam.d)/RB/2)),1);if(!linked&&near<.22)continue;g.globalAlpha=linked?.9:.35+.65*Math.min(1,near*1.5);
      const ls=wrap(T[i].name,16),big=Math.max(11,Math.min(16,8+r*.14));if(p[0]>0&&p[0]<W&&p[1]>0&&p[1]<H){font(big,600);text(ls,inside(p[0],Math.max(...ls.map(l=>g.measureText(l).width))/2),p[1],big,600,C.ink,false)}}
    g.globalAlpha=1}
  if(hover?.i!=null&&hover.i!==sel){const i=hover.i,p=at(i);if(p){g.strokeStyle=C.ink;g.lineWidth=2;g.beginPath();g.arc(p[0],p[1],Math.max(rad(p[2]),4)+2,0,7);g.stroke();
    const ls=wrap(clip(D.label[i],90),34),off=rad(p[2])+10+ls.length*8;text(ls,inside(p[0],115),p[1]<off*2?p[1]+off:p[1]-off,13,600,C.ink,true)}}
}

/* ---------- panel ---------- */
function show(...nodes){body.replaceChildren(...nodes.filter(Boolean));body.scrollTop=0}
function row(i,right){const b=el('button',{className:'row'},dot(D.type[i]),el('span',{textContent:D.label[i]}),right!=null?el('b',{textContent:right}):null);
  b.onclick=()=>openFeature(i);b.onmouseenter=()=>setHover({i});b.onmouseleave=()=>setHover(null);return el('li',{},b)}
function list(items,make,cap=12){const u=el('ul');items.slice(0,cap).forEach(x=>u.append(make(x)));if(items.length<=cap)return u;
  const more=el('button',{className:'text',textContent:`Show all ${fmt(items.length)}`});more.onclick=()=>{const first=u.children.length;items.slice(cap).forEach(x=>u.append(make(x)));more.remove();u.children[first].firstChild.focus()};return el('div',{},u,more)}
const back=(label,fn)=>{const b=el('button',{className:'back',textContent:'← '+label});b.onclick=fn;return b};

function openHome(move=true){
  sel=theme=hits=null;from='';setHash('');if(move)home();dirty();
  const about=el('details',{},el('summary',{textContent:'How it was made'}));
  about.innerHTML+=`<p>The features come from <a href="https://huggingface.co/rhizomatous/gemma-loupe">gemma-loupe</a>, a tool that splits the model’s activity into 49,152 features per layer. This map covers layer 17 of 35.</p>
  <p>Claude Sonnet labelled 6,998 features and I labelled two, using the texts that activate them most. ${fmt(D.score.filter(s=>s>=0).length)} of the labels shown passed a blind test. The other ${fmt(D.score.filter(s=>s<0).length)} scored 5/5 for confidence and were spot-checked as a group. Labels that failed or had no clear pattern are left out.</p>
  <p>Themes group features by their connections and the meaning of their labels. Connections show association, not cause.</p>`;
  show(el('h1',{textContent:'Inside Gemma 4 E2B'}),
    el('p',{textContent:`Each dot is a feature: a pattern the AI model responds to, such as spy fiction or distracted driving. This map groups ${fmt(N)} of them into ${T.length} themes, with lines showing connections.`}),
    el('p',{id:'hint',className:'dim',textContent:hint()}),
    el('p',{className:'links'},el('a',{href:'chat/',textContent:'Chat with Gemma on your Mac'}),el('a',{href:'https://github.com/notKivon/gemma-neurons',textContent:'Code on GitHub'})),
    el('h3',{textContent:'Try one'}),list(STARTERS.map(f=>byId.get(f)).filter(i=>i!=null),i=>row(i)),
    el('h3',{textContent:'Themes'}),list([...order],i=>themeRow(i,plural(byTheme[i].length,'feature'))),about);
}
function themeRow(i,right){const b=el('button',{className:'row'},el('span',{textContent:T[i].name}),el('b',{textContent:right}));b.onclick=()=>openTheme(i);
  b.onmouseenter=()=>setHover({theme:i});b.onmouseleave=()=>setHover(null);return el('li',{},b)}
function openTheme(i,move=true){
  sel=hits=null;hover=null;from='';theme=i;setHash('theme='+i);const t=T[i];if(move)flyTheme(i);dirty();
  const linked=D.themeLinks.filter(l=>l[0]===i||l[1]===i).sort((a,b)=>b[3]-a[3]), f=byTheme[i].filter(j=>on[D.type[j]]);
  show(back('Whole map',()=>openHome()),el('h2',{textContent:t.name}),
    linked.length?el('h3',{textContent:'Connected themes'}):null,linked.length?list(linked,l=>themeRow(l[0]===i?l[1]:l[0],plural(l[3],'link')),6):null,
    el('h3',{textContent:plural(f.length,'feature')}),el('p',{className:'dim',textContent:'Strongest peaks first'}),list(f,j=>row(j),25));
}
async function openFeature(i,move=true){
  hits=null;hover=null;sel=i;theme=D.theme[i];setHash('feature='+D.id[i]);
  if(move)flyFeature(i);dirty();
  const dir=nb[i].filter(l=>l[1]).sort((a,b)=>b[1]-a[1]), same=nb[i].filter(l=>l[2]>=2).sort((a,b)=>b[2]-a[2]), s=D.score[i];
  const dl=el('dl',{},...[['Type',TYPES[D.type[i]]],['Feature ID',String(D.id[i])],['Peak strength',D.peak[i].toFixed(1)],['Label check',s>=0?`Passed blind test, ${s}%`:'5/5 confidence, group spot-check only']].flatMap(([a,b])=>[el('dt',{textContent:a}),el('dd',{textContent:b})]));
  const ex=el('div',{},el('p',{className:'dim',textContent:'Loading…'}));
  const head=(cls,t)=>el('h3',{},el('span',{className:'key '+cls}),t);
  show(from?back('Search results',()=>search(from)):back(T[D.theme[i]].name,()=>openTheme(D.theme[i])),el('h2',{textContent:D.label[i]}),dl,
    dir.length?head('','Similar direction in the model'):null,dir.length?el('p',{className:'dim',textContent:'A score of 1 means identical directions. Unrelated directions score near 0.'}):null,dir.length?list(dir,l=>row(l[0],l[1].toFixed(2)),8):null,
    same.length?head('dash','Shared texts'):null,same.length?el('p',{className:'dim',textContent:'Texts that made both features’ top 20.'}):null,same.length?list(same,l=>row(l[0],`${l[2]} of 20`),8):null,
    dir.length||same.length?null:el('p',{className:'dim',style:'margin-top:20px',textContent:'No strong connections on this map.'}),
    el('h3',{textContent:'What activates it'}),ex);
  try{const t=D.theme[i];exCache[t]??=fetch(`data/examples/${t}.json`).then(r=>{if(!r.ok)throw 0;return r.json()});const got=(await exCache[t])[D.id[i]];
    ex.replaceChildren(...got.map(([,s])=>{const q=el('blockquote');s.split(/([«»⏎])/).reduce((m,p)=>p==='«'?true:p==='»'?false:(p==='⏎'?q.append(el('span',{className:'br',textContent:'⏎'})):p&&q.append(m?el('mark',{textContent:p}):p),m),false);return q}))}
  catch{delete exCache[D.theme[i]];const r=el('button',{className:'text',textContent:'Couldn’t load the examples. Try again'});r.onclick=()=>openFeature(i,false);ex.replaceChildren(r)}
}
function search(q){
  q=q.trim().toLowerCase();if(!q){if(hits)openHome(false);return}
  const ws=q.split(/\s+/), found=/^\d+$/.test(q)&&byId.has(+q)?[byId.get(+q)]:[];
  for(const i of byPeak)if(on[D.type[i]]&&ws.every(w=>low[i].includes(w))&&!found.includes(i))found.push(i);
  if(!hits)home();sel=theme=null;hover=null;from=q;hits={set:new Set(found)};setHash('');dirty();
  show(el('h2',{textContent:found.length?plural(found.length,'match').replace('matchs','matches'):'No matches'}),found.length?list(found,i=>row(i),30):el('p',{className:'dim',textContent:'Try a broader term or enable all feature types.'}));
}
let low=[];
let setting=false;function setHash(h){setting=true;history.replaceState(null,'',h?'#'+h:location.pathname+location.search);setting=false}
function route(){const m=location.hash.match(/^#(theme|feature)=(\d+)$/);if(m&&m[1]==='theme'&&T[+m[2]])openTheme(+m[2]);else if(m&&m[1]==='feature'&&byId.has(+m[2]))openFeature(byId.get(+m[2]));else openHome()}

/* ---------- pointer ---------- */
function pick(px,py,touch){
  const f=sel!=null?new Set([sel,...nb[sel].map(l=>l[0])]):hits?hits.set:theme!=null?new Set(byTheme[theme]):null;let best=null,bz=1e9;const slack=touch?14:5;
  if(f||cam.d<homeD*.6)for(const i of f||D.id.keys()){if(!on[D.type[i]])continue;const p=at(i);if(!p||p[2]>cam.d+RB*.6&&!f)continue;const d=Math.hypot(p[0]-px,p[1]-py)-rad(p[2]);if(d<slack&&p[2]+Math.max(0,d)*4<bz){bz=p[2]+Math.max(0,d)*4;best=i}}
  if(best!=null)return{i:best};if(sel!=null||hits)return null;
  let bt=null;T.forEach((t,i)=>{const p=atT(i);if(p&&i!==theme&&Math.hypot(p[0]-px,p[1]-py)<(radT(i)+.8)*F/p[2]&&p[2]<bz){bz=p[2];bt=i}});
  if(theme!=null){const p=atT(theme);if(p&&Math.hypot(p[0]-px,p[1]-py)<(radT(theme)+1)*F/p[2])return null}
  return bt==null?null:{theme:bt}}
const pts=new Map();let moved=0,pinch=null,button=0;
const xy=e=>{const r=cv.getBoundingClientRect();return[e.clientX-r.left,e.clientY-r.top]};
const stop=()=>{spin=false;if(cam.m===+flat)cancelAnimationFrame(anim)};   // a view change always finishes
function turn(dx,dy){if(flat)return pan(dx,dy);cam.yaw-=dx*.0055;cam.pitch=Math.max(-1.5,Math.min(1.5,cam.pitch+dy*.0055));redraw()}
function pan(dx,dy){const k=cam.d/F;for(const[i,a]of['x','y','z'].entries())cam[a]+=(-dx*V.right[i]+dy*V.up[i])*k;redraw()}
function zoom(k){cam.d=Math.max(6,Math.min(homeD*1.5,cam.d/k));redraw()}
const setHover=h=>{if(h?.i===hover?.i&&h?.theme===hover?.theme)return;const was=lit();hover=h;cv.classList.toggle('hit',!!h);lit()!==was?dirty():redraw()};
cv.oncontextmenu=e=>e.preventDefault();
cv.onpointerdown=e=>{stop();cv.setPointerCapture(e.pointerId);pts.set(e.pointerId,xy(e));if(pts.size===1){moved=0;button=e.button||(e.shiftKey?2:0)}pinch=null};
cv.onpointermove=e=>{
  const p=xy(e),o=pts.get(e.pointerId);if(!o){if(e.pointerType!=='touch'){spin=false;setHover(pick(...p,false))}return}
  if(pts.size===1){moved+=Math.hypot(p[0]-o[0],p[1]-o[1]);if(moved>5){cv.classList.add('drag');if(hover)setHover(null);(button?pan:turn)(p[0]-o[0],p[1]-o[1])}pts.set(e.pointerId,p);return}
  pts.set(e.pointerId,p);moved=99;const[a,b]=[...pts.values()],q=[Math.hypot(a[0]-b[0],a[1]-b[1]),(a[0]+b[0])/2,(a[1]+b[1])/2];if(pinch){zoom(q[0]/pinch[0]);pan(q[1]-pinch[1],q[2]-pinch[2])}pinch=q};
const up=(e,ok)=>{if(!pts.delete(e.pointerId))return;pinch=null;cv.classList.remove('drag');if(!ok||pts.size||moved>5||button)return;const h=pick(...xy(e),e.pointerType==='touch');
  if(h?.i!=null)openFeature(h.i);else if(h)openTheme(h.theme);else if(sel!=null)openTheme(D.theme[sel],false);else if(theme!=null)openHome()};
cv.onpointerup=e=>up(e,true);cv.onpointercancel=e=>up(e,false);cv.onpointerleave=()=>{if(!pts.size)setHover(null)};
cv.addEventListener('wheel',e=>{e.preventDefault();stop();zoom(Math.exp(-e.deltaY*(e.deltaMode?.05:e.ctrlKey?.01:.0018)))},{passive:false});
cv.onkeydown=e=>{const k={ArrowLeft:[-30,0],ArrowRight:[30,0],ArrowUp:[0,-30],ArrowDown:[0,30]}[e.key];if(k){e.preventDefault();stop();flat?pan(-k[0],-k[1]):turn(...k)}else if(e.key==='+'||e.key==='=')fly({d:cam.d/1.4});else if(e.key==='-')fly({d:cam.d*1.4})};
$('#in').onclick=()=>fly({d:cam.d/1.6});$('#out').onclick=()=>fly({d:cam.d*1.6});$('#fit').onclick=()=>home();$('#v2').onclick=()=>setFlat(true);$('#v3').onclick=()=>setFlat(false);
let timer;$('#q').oninput=e=>{clearTimeout(timer);timer=setTimeout(()=>search(e.target.value),120)};
addEventListener('keydown',e=>{if(e.key==='/'&&document.activeElement!==$('#q')){e.preventDefault();$('#q').focus()}else if(e.key==='Escape'){$('#q').value='';openHome()}});
addEventListener('hashchange',()=>{if(!setting)route()});
cv.addEventListener('webglcontextlost',e=>{e.preventDefault();gl=null});cv.addEventListener('webglcontextrestored',()=>{initGL();dirty()});

fetch('data/map.json').then(r=>{if(!r.ok)throw 0;return r.json()}).then(async d=>{
  D=d;N=D.id.length;T=D.themes;low=D.label.map(s=>s.toLowerCase());byId=new Map(D.id.map((f,i)=>[f,i]));
  nb=D.id.map(()=>[]);for(const[a,b,c,s]of D.links){nb[a].push([b,c,s]);nb[b].push([a,c,s])}
  byPeak=D.id.map((_,i)=>i).sort((a,b)=>D.peak[b]-D.peak[a]);byTheme=T.map(()=>[]);for(const i of byPeak)byTheme[D.theme[i]].push(i);
  order=T.map((_,i)=>i).sort((a,b)=>byTheme[b].length-byTheme[a].length);for(let i=0;i<N;i++)RB=Math.max(RB,Math.hypot(D.x[i],D.y[i],D.z[i]));
  TYPES.forEach((n,t)=>{const b=el('button',{},dot(t),n);b.setAttribute('aria-pressed','true');b.onclick=()=>{on[t]=!on[t];b.setAttribute('aria-pressed',on[t]);if(hits)search($('#q').value);else if(sel==null&&theme!=null)openTheme(theme,false);dirty()};$('#types').append(b)});
  setView();if(!initGL())$('#stage').append(el('p',{className:'nogl',textContent:'WebGL is unavailable. Search and lists still work.'}));
  colours();matchMedia('(prefers-color-scheme: dark)').onchange=colours;
  new ResizeObserver(resize).observe(cv.parentElement);try{flat=localStorage.getItem('view')==='2d'}catch{}if(flat)Object.assign(cam,{yaw:0,pitch:0,m:1});showView();cam.d=homeD=1;resize();await document.fonts.load('600 12px Hanken').catch(()=>{});route();if(!location.hash&&!flat&&!still.matches){spin=true;redraw()}
}).catch(()=>show(el('p',{textContent:'The map couldn’t load. Refresh to try again.'})));
