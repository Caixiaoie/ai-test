const $ = selector => document.querySelector(selector);
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
let me, page, generation=0;
function showError(msg='') { $('#error').hidden=!msg; $('#error').textContent=msg; }
async function api(url, body) {
  const res=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  if (!res.ok) {
    const info=await res.json();
    throw Error(typeof info.detail==='string'?info.detail:'请检查输入参数');
  }
  return res.json();
}
function details(title,data) {
  const el=node('details');
  el.append(node('summary',title), node('pre',JSON.stringify(data,null,2)));
  return el;
}
function audit(a,text) {
  const box=node('div'), line=node('div',undefined,'row between');
  const names={normal:'正常',privacy:'隐私',ad:'广告',abuse:'攻击性言论'};
  const ok=a.label==='normal';
  line.append(node('strong',(ok?'已发布':'已拦截')+' · '+names[a.label],ok?'tag':'tag bad'),
      node('small','置信度 '+Math.round(a.confidence*100)+'%'));
  const p=node('p'), chars=Array.from(text);
  p.append(chars.slice(0,a.start).join(''),node('mark',a.evidence,ok?'ok':''),chars.slice(a.end).join(''));
  box.append(line,p,node('small',(ok?'原文上下文':'风险证据')+' ['+a.start+', '+a.end+') · '+
    (a.fallback?'离线降级':a.source==='mock'?'离线规则':a.source==='gguf'?'本地 Qwen':a.source)+' · 模型请求 '+a.attempts+' 次'),
    details('查看审核 JSON',a));
  if(a.rule_override)box.insertBefore(node('small','模型初判为 '+names[a.model_label]+'，触发词规则已修正结果。'),box.lastChild);
  return box;
}
async function go(next) {
  page=me?next:'login';
  const token=++generation;
  showError();
  document.querySelectorAll('section').forEach(el=>el.hidden=el.id!==page);
  $('nav').hidden=$('#exit').hidden=!me;
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.go===page));
  window.scrollTo(0,0);
  try {
    if (page==='feed') {
      $('#strategy').textContent='历史互动 '+me.known+' 条 · '+(me.known<3?'冷启动推荐':'物品近邻推荐')+' · 已过滤读过的内容';
      const box=$('#cards');
      box.replaceChildren(node('p','推荐生成中…'));
      const list=await api('/api/recommend?user_id='+me.user_id+'&k='+$('#k').value);
      if (token!==generation) return;
      box.replaceChildren();
      if (!list.length) box.append(node('p','已读完全部内容。试试 u0301，或等待新帖通过审核。'));
      for (const r of list) {
        const card=node('article'), row=node('div',undefined,'row between');
        row.append(node('b',r.category,'tag'),node('small',r.item_id+(r.score===null?' · 最新发布':' · 得分 '+r.score.toFixed(3))));
        card.append(row,node('h3',r.title),node('p',r.reason),details('核验推荐依据',r.proof));
        box.append(card);
      }
    } else if(page==='log') {
      const box=$('#logs');
      box.replaceChildren();
      const rows=await api('/api/audit?user_id='+me.user_id);
      if (token!==generation) return;
      if(!rows.length) box.append(node('p','暂无记录，发布一条内容后再来查看。'));
      for(const a of rows) {
        const el=node('article');
        el.append(audit(a,a.text));
        box.append(el);
      }
    }
  } catch(error) {if(token===generation)showError(error.message);}
}
$('#enter').onsubmit=async e=>{
  e.preventDefault();
  try{
    me=await api('/api/login',{user_id:$('#uid').value.trim()});
    document.querySelectorAll('.person').forEach(el=>el.textContent=me.user_id+' · '+me.name);
    await go('feed');
  }catch(error){showError(error.message);}
};
$('#exit').onclick=()=>{
  me=null;
  $('#feedback').replaceChildren(node('p','提交后将显示审核结果。'));
  $('#logs').replaceChildren();$('#cards').replaceChildren();
  $('#txt').value='';$('#length').textContent='0 / 500';go('login');
};
document.querySelectorAll('[data-uid]').forEach(b=>b.onclick=()=>$('#uid').value=b.dataset.uid);
document.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>go(b.dataset.go));
$('#refresh').onclick=$('#k').onchange=()=>go('feed');
$('#reload').onclick=()=>go('log');
$('#txt').oninput=()=>$('#length').textContent=Array.from($('#txt').value).length+' / 500';
$('#compose').onsubmit=async e=>{
  e.preventDefault();
  const text=$('#txt').value, owner=me;
  showError();
  $('#send').disabled=true;
  $('#feedback').replaceChildren(node('p','审核中…'));
  try {
    const r=await api('/api/publish',{user_id:owner.user_id,text,category:$('#cat').value});
    if(owner!==me)return;
    $('#feedback').replaceChildren(audit(r.audit,text));
    if(r.published){$('#txt').value='';$('#txt').oninput();}
  }catch(error){if(owner===me){showError(error.message);$('#feedback').replaceChildren(node('p','未提交，请检查后重试。'));}}
  finally{$('#send').disabled=false;}
};
api('/api/stats').then(s=>{
  $('#status').textContent=s.llm_backend==='mock'?'离线规则模式':s.llm_backend==='gguf'?'本地 Qwen + 规则':s.llm_backend+' · '+s.llm_model;
  for(const x of s.categories)$('#cat').append(node('option',x));
  $('#cat').value='社团活动';
  for(const [name,n] of [['用户',s.users],['内容',s.items],['互动',s.interactions]]){
    const el=node('small');el.append(node('strong',n.toLocaleString('en-US')),name);$('#counts').append(el);
  }
}).catch(e=>showError(e.message));
