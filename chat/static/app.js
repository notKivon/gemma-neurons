'use strict';
const $=s=>document.querySelector(s), log=$('#log'), box=$('#box'), panel=$('#panel'), send=$('#send');
const MAX=2, STEP=.1, START=1.5;
// Filled with mixes that were tested against the real model.
const TRY=[
  {ask:'What makes a good leader?',mix:[[9558,1.2]]},
  {ask:'Tell me a short story about a dog.',mix:[[29117,1.5]]},
  {ask:'Give me advice for my first day at work.',mix:[[12394,1.5]]},
  {ask:'Tell me a ghost story.',mix:[[29117,-1.5]]},
];
let F=new Map(), chat=[], mix=new Map(), busy=null, ready=false, open=null, query='';

const el=(tag,props={},...kids)=>{const {style,...p}=props,e=Object.assign(document.createElement(tag),p);if(style)for(const k in style)e.style.setProperty(k,style[k]);e.append(...kids.filter(k=>k!=null));return e};
const signed=n=>(n>0?'+':n<0?'−':'')+Math.abs(n).toFixed(1);
const name=f=>F.get(f).label;
const short=f=>name(f).split(/[:(,;]/)[0].trim();
const mixText=m=>m.length?m.map(([f,s])=>`${short(f)} ${signed(s)}`).join(', '):'No mix applied';

/* ---------- replies ---------- */
function inline(s,into){ // **bold**, *italic*, `code`
  let i=0;for(const m of s.matchAll(/\*\*(.+?)\*\*|\*(?!\s)(.+?)\*|`(.+?)`/g)){into.append(s.slice(i,m.index));into.append(el(m[1]?'strong':m[2]?'em':'code',{textContent:m[1]||m[2]||m[3]}));i=m.index+m[0].length}
  into.append(s.slice(i));return into;
}
function markdown(src,into){
  into.replaceChildren();let list=null,para=null,pre=null;
  for(const l of src.split('\n')){
    if(/^\s*```/.test(l)){if(pre)pre=null;else into.append(pre=el('pre'));list=para=null;continue}
    if(pre){pre.append(l+'\n');continue}
    let m;
    if(!l.trim()){para=null;continue}
    if(/^\s*([-*_])\1\1+\s*$/.test(l)){list=para=null;continue}
    if(m=l.match(/^#{1,6}\s+(.*)/)){into.append(inline(m[1],el('h3')));list=para=null;continue}
    if(m=l.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/)){const tag=m[1]?'OL':'UL';if(!list||list.tagName!==tag){list=el(tag.toLowerCase());if(m[1])list.start=+m[1];into.append(list)}list.append(inline(m[2],el('li')));para=null;continue}
    list=null;if(para){para.append(el('br'));inline(l,para)}else into.append(para=inline(l,el('p')));
  }
}
function renderReply(m){
  const t=m.node.querySelector('.text'),foot=m.node.querySelector('.foot');
  t.classList.toggle('raw',open?.m===m);
  if(open?.m===m)tokens(m,t);
  else if(m.content)markdown(m.content,t);
  else t.replaceChildren(el('span',{className:'wait',textContent:busy===m.ctl?(ready?'Thinking…':'Loading Gemma…'):m.error?'':'No reply generated.'}));
  foot.replaceChildren(el('span',{textContent:mixText(m.mix)}));
  if(m.stopped==='length')foot.append(el('span',{textContent:'Reply length limit reached'}));
  if(m.error)foot.append(el('span',{className:'err',textContent:m.error}));
  if(m.fired){const b=el('button',{textContent:open?.m===m?'Hide what fired':'See what fired'});b.onclick=()=>inspect(open?.m===m?null:m);foot.append(b)}
}
function tokens(m,t){
  const acts=new Map(open.f!=null?m.fired[open.f]:[]);
  t.replaceChildren(...m.pieces.map((p,i)=>{
    const s=el('span',{textContent:p,tabIndex:0,role:'button',ariaPressed:String(open.tok===i)}),a=acts.get(i);
    if(a)s.style.background=`rgba(var(--mark),${Math.min(1,.2+a*.8)})`;
    s.onclick=()=>{open.tok=open.tok===i?null:i;open.f=null;renderReply(m);drawPanel()};
    s.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();s.click()}};
    return s}));
}
function inspect(m){const old=open?.m;open=m?{m,tok:null,f:rank(m)[0]?.f??null}:null;if(old)renderReply(old);if(m){renderReply(m);document.body.classList.add('panel')}drawPanel();panel.scrollTop=0}
function rank(m,tok=null){
  const out=[];
  for(const k in m.fired){const a=m.fired[k];
    if(tok!=null){const h=a.find(x=>x[0]===tok);if(h)out.push({f:+k,v:h[1]});continue}
    const top=a.map(x=>x[1]).sort((x,y)=>y-x).slice(0,4);out.push({f:+k,v:top.reduce((x,y)=>x+y,0)/4});
  }
  return out.sort((a,b)=>b.v-a.v).slice(0,30);
}

/* ---------- panel ---------- */
function drawPanel(){
  if(open)return panel.replaceChildren(...firedView());
  const input=el('input',{type:'search',className:'search',placeholder:'Search features',value:query,autocomplete:'off',spellcheck:false,ariaLabel:'Search features'});
  const results=el('div');input.oninput=()=>{query=input.value;results.replaceChildren(...found())};results.append(...found());
  const mixBox=el('div',{id:'mix'});panel.replaceChildren(closer(),input,mixBox,results);drawMix();
}
const closer=()=>{const b=el('button',{className:'link closer',textContent:'Back to chat'});b.onclick=()=>document.body.classList.remove('panel');b.hidden=!matchMedia('(max-width:860px)').matches;b.style.margin='0 -6px 8px';return b};
function drawMix(){
  const at=$('#mix');$('#open').textContent=mix.size?`Features (${mix.size})`:'Features';if(!at)return;
  if(!mix.size)return at.replaceChildren();
  const clear=el('button',{className:'link',textContent:'Clear'});clear.onclick=()=>{mix.clear();drawPanel()};
  at.replaceChildren(el('div',{className:'head'},el('h2',{textContent:'Your mix'}),clear),...[...mix].map(([f,s])=>fader(f,s)));
}
function fader(f,s){
  const out=el('output'),r=el('input',{type:'range',id:'f'+f,min:-MAX,max:MAX,step:STEP,value:s}),x=el('button',{className:'x',textContent:'Remove',ariaLabel:'Remove '+name(f)});
  const paint=()=>{const v=+r.value,p=(v+MAX)/(2*MAX)*100;out.textContent=signed(v);out.style.color=v>0?'var(--up)':v<0?'var(--down)':'';r.style.setProperty('--c',v>0?'var(--up)':'var(--down)');r.style.setProperty('--a',Math.min(50,p)+'%');r.style.setProperty('--b',Math.max(50,p)+'%')};
  r.oninput=()=>{mix.set(f,+r.value);paint()};x.onclick=()=>{mix.delete(f);drawPanel()};paint();
  return el('div',{className:'fader'},el('div',{className:'top'},el('label',{htmlFor:'f'+f,textContent:name(f)}),out),el('div',{className:'low'},r,x));
}
function add(f){if(!mix.has(f))mix.set(f,START);const at=panel.scrollTop;drawPanel();panel.scrollTop=open?at:0}
function row(f,{onpick,meter,on}={}){
  const have=mix.has(f),main=el('button',{},name(f),meter!=null?el('span',{className:'meter',style:{width:Math.max(3,Math.min(100,meter*100))+'%'}}):null);
  const b=el('button',{className:'add',textContent:have?'Added':'Add',disabled:have,ariaLabel:(have?'Added: ':'Add ')+name(f)});
  b.onclick=()=>add(f);main.onclick=onpick||(()=>add(f));if(on!=null)main.ariaPressed=String(on);
  return el('li',{className:'row'+(on?' on':'')},main,b);
}
function found(){
  const ws=query.toLowerCase().split(/\s+/).filter(Boolean);if(!ws.length)return mix.size?[]:[el('p',{className:'dim',textContent:'Add a feature. Drag right to amplify, left to suppress.',style:{'margin-top':'14px'}})];
  const hits=[];
  for(const [f,x] of F){let s=0;for(const w of ws){const i=x.low.indexOf(w);if(i<0){s=-1;break}s+=new RegExp('(^|[^a-z])'+w.replace(/[^\w]/g,'\\$&')).test(x.low)?2:0;if(i===0)s++}if(s>=0)hits.push([s+(x.type==='concept'?.5:0),f])}
  hits.sort((a,b)=>b[0]-a[0]);
  if(!hits.length)return[el('p',{className:'dim',textContent:'No matches.',style:{'margin-top':'14px'}})];
  return[el('ul',{className:'rows'},...hits.slice(0,60).map(h=>row(h[1]))),hits.length>60?el('p',{className:'dim',textContent:`Showing 60 of ${hits.length} matches.`}):null].filter(Boolean);
}
function firedView(){
  const {m,tok}=open,list=rank(m,tok),back=el('button',{className:'link',textContent:'Done'});back.onclick=()=>{inspect(null);document.body.classList.remove('panel')};
  const word=tok!=null?m.pieces[tok].trim():'';
  const all=el('button',{className:'link',textContent:'Whole reply'});all.onclick=()=>{open.tok=null;open.f=rank(m)[0]?.f??null;renderReply(m);drawPanel()};
  return[el('div',{className:'head'},el('h2',{textContent:tok==null?'What fired':word?`What fired on “${word}”`:'What fired here'}),back),
    tok==null?el('p',{className:'dim',textContent:'Pick a feature to see where it fired, or a word to see what fired on it.'}):all,
    list.length?el('ul',{className:'rows'},...list.map(({f,v})=>row(f,{meter:v,on:open.f===f,onpick:()=>{open.f=open.f===f?null:f;renderReply(m);const at=panel.scrollTop;drawPanel();panel.scrollTop=at}}))):el('p',{className:'dim',textContent:'No labelled features fired strongly.'})];
}

/* ---------- chat ---------- */
function empty(){
  log.replaceChildren(el('div',{className:'empty'},el('h1',{textContent:'Turn Gemma’s features up or down, then chat'}),...TRY.map(t=>{
    const b=el('button',{className:'try'},el('b',{textContent:t.ask}),el('span',{className:'dim',textContent:mixText(t.mix)}));
    b.onclick=()=>{mix=new Map(t.mix);drawPanel();ask(t.ask)};return b})));
}
function buttons(){send.textContent=busy?'Stop':'Send'}
async function ask(text){
  if(busy||!text.trim())return;
  if(!chat.length)log.replaceChildren();
  if(open)inspect(null);
  document.body.classList.remove('panel');
  const ctl=busy=new AbortController(),used=[...mix].filter(([,s])=>s),me={role:'user',content:text.trim()};
  const m={role:'assistant',content:'',mix:used,ctl,node:el('div',{},el('div',{className:'text'}),el('div',{className:'foot'}))};
  chat.push(me,m);log.append(el('div',{className:'me'},el('div',{textContent:me.content})),m.node);buttons();renderReply(m);log.scrollTop=log.scrollHeight;
  try{
    while(!ready){await new Promise(r=>setTimeout(r,500));ctl.signal.throwIfAborted()}
    renderReply(m);
    const past=chat.slice(0,-1).filter((x,i,a)=>x.role==='user'?a[i+1]===undefined||a[i+1].content:x.content);
    const r=await fetch('/api/chat',{method:'POST',signal:ctl.signal,headers:{'Content-Type':'application/json'},body:JSON.stringify({messages:past.map(({role,content})=>({role,content})),mix:Object.fromEntries(used)})});
    if(!r.ok)throw Error((await r.json()).error||'Request failed.');
    const rd=r.body.pipeThrough(new TextDecoderStream()).getReader();let buf='';
    for(;;){const {done,value}=await rd.read();if(done)break;buf+=value;const ls=buf.split('\n');buf=ls.pop();
      const stick=log.scrollHeight-log.scrollTop-log.clientHeight<60;
      for(const l of ls){const d=JSON.parse(l);if(d.error)throw Error(d.error);if(d.text!=null)m.content+=d.text;else Object.assign(m,d)}
      renderReply(m);if(stick)log.scrollTop=log.scrollHeight}
  }catch(e){if(e.name!=='AbortError')m.error=e instanceof TypeError?'Can’t reach the server. Check that it’s running.':e.message}
  busy=null;buttons();if(m.node.isConnected){const stick=log.scrollHeight-log.scrollTop-log.clientHeight<60;renderReply(m);if(stick)log.scrollTop=log.scrollHeight}
}
const grow=()=>{box.style.height='auto';box.style.height=box.scrollHeight+'px'};
box.oninput=grow;
box.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!busy)$('#form').requestSubmit()}};
$('#form').onsubmit=e=>{e.preventDefault();if(busy)return busy.abort();const t=box.value;if(!t.trim())return;box.value='';grow();ask(t)};
$('#new').onclick=()=>{busy?.abort();chat=[];open=null;empty();drawPanel();box.focus()};
$('#open').onclick=()=>{document.body.classList.add('panel');drawPanel()};
matchMedia('(max-width:860px)').onchange=()=>drawPanel();

(async()=>{
  for(const [f,label,type] of await(await fetch('/api/features')).json())F.set(f,{label,type,low:label.toLowerCase()});
  empty();drawPanel();box.focus();
  while(!(ready=await fetch('/api/ready').then(r=>r.json()).catch(()=>false)))await new Promise(r=>setTimeout(r,1000));
})();
