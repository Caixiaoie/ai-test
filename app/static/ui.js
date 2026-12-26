"use strict";
const $ = s => document.querySelector(s);
const labels = {normal:"正常",ad:"营销推广",privacy:"个人隐私",abuse:"人身攻击"};
const sources = {mock:"离线规则",gguf:"本地 Qwen",fallback:"离线降级",rule_correction:"规则修正"};
let profile, catalog, version=0;
const escapeText = t => String(t).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
function error(msg="") { $("#error").hidden=!msg; $("#error").textContent=msg; }
async function api(path, body) {
  const res=await fetch(path,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});
  const data=await res.json();
  if(!res.ok) throw Error(data.error||"请求失败");
  return data;
}
function card(x) {
  const p=x.proof, fresh=x.score===null;
  const title=fresh?x.title:catalog[x.category][Math.floor((Number(x.item_id.slice(1))-1)/5)];
  const proof=fresh?"公开新帖按发布时间排序，作者本人不可见。":
      "物品共现贡献 "+p.item_score.toFixed(6)+" ＋ 社交因子贡献 "+p.factor_score.toFixed(6)+"<br>历史交互 "+p.history+" 条，预测内积 "+p.dot;
  return '<article class="paper"><div class="row"><span class="tag t'+Object.keys(catalog).indexOf(x.category)+'">'+escapeText(x.category)+'</span><small>'+x.item_id+'　/　'+x.owner_id+'</small></div><h2>'+escapeText(title)+'</h2><p>'+escapeText(x.reason)+'</p><details><summary>查看依据　'+(fresh?"新帖":x.score.toFixed(6))+'</summary><p>'+proof+'</p></details></article>';
}
function review(x) {
  const a=x.audit, chars=Array.from(x.text), piece=(s,e)=>escapeText(chars.slice(s,e).join(""));
  const quote=piece(0,a.start)+"<mark>"+piece(a.start,a.end)+"</mark>"+piece(a.end);
  const raw=a.initial?"模型初判为"+labels[a.initial]+"。":"";
  return '<article class="paper"><div class="row"><span class="tag '+(x.published?"":"bad")+'">'+(x.published?"已发布":"未发布")+" · "+labels[a.label]+'</span><small>记录 #'+x.id+'</small></div><p class="quote">'+quote+'</p><p>'+raw+'依据来源为'+escapeText(sources[a.source]||a.source)+'。</p><small>原文区间 ['+a.start+", "+a.end+")　模型请求 "+a.attempts+' 次</small><details><summary>查看审核 JSON</summary><pre>'+escapeText(JSON.stringify(a,null,2))+'</pre></details></article>';
}
function empty(text){return '<div class="paper">'+text+'</div>';}
async function show(name) {
  const id=++version;
  error(); window.scrollTo(0,0);
  for (const s of document.querySelectorAll("section")) s.hidden=s.id!==name;
  for(const b of document.querySelectorAll("nav button")) b.classList.toggle("active",b.dataset.view===name);
  $("nav").hidden=$("#logout").hidden=name==="login";
  try {
    if(name==="feed"){
      $("#profile").textContent=profile.dept+"　/　"+profile.user_id+"　·　"+profile.count+" 条历史交互";
      $("#cards").textContent="正在获取推荐…";
      const data=await api("/api/recommend?user_id="+profile.user_id);
      if(id===version) $("#cards").innerHTML=data.map(card).join("")||empty("当前没有未读内容，稍后再来看看新帖。");
    }
    if(name==="history"){
      $("#records").textContent="正在读取…";
      const rows=await api("/api/audit?user_id="+profile.user_id);
      if(id===version) $("#records").innerHTML=rows.map(review).join("")||empty("还没有审核记录。发布一条动态试试。");
    }
    if(name==="write") $("#feedback").innerHTML=empty("审核方式 · "+escapeText(sources[profile.backend]||profile.backend)+"<p>提交后可在此查看原文证据。通过审核的动态会进入其他用户的推荐流。</p>");
  } catch(e){ if(id===version) error(e.message); }
}
document.addEventListener("click", e=>{
  const d=e.target.dataset;
  if(d.view) show(d.view);
  if(d.user) $("#uid").value=d.user;
  if(d.example){ $("#body").value=d.example; $("#body").oninput(); }
});
$("#body").oninput=()=>$("#length").textContent=Array.from($("#body").value).length+" / 500";
$("#signin").onsubmit=async e=>{
  e.preventDefault();
  try{
    catalog=await api("/catalog.json");
    profile=await api("/api/login",{user_id:$("#uid").value.trim()});
    await show("feed");
  }catch(e){error(e.message);}
};
$("#logout").onclick=()=>{profile=null;$("#body").value="";$("#body").oninput();show("login");};
$("#refresh").onclick=()=>show("feed");
$("#publish").onsubmit=async e=>{
  e.preventDefault(); error();
  const uid=profile.user_id;
  $("#submit").disabled=true; $("#submit").textContent="正在审核…";
  try{
    const record=await api("/api/publish",{user_id:uid,text:$("#body").value});
    if(profile?.user_id===uid){
      $("#feedback").innerHTML=review(record);
      if(record.published){$("#body").value="";$("#body").oninput();}
    }
  }catch(e){error(e.message);}
  finally{$("#submit").disabled=false; $("#submit").textContent="审核并发布";}
};
api("/api/stats").then(s=>$("#status").textContent=s.users+" 个演示账号　·　"+(sources[s.backend]||s.backend)).catch(e=>error(e.message));
