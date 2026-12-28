"use strict";
const query = new URLSearchParams(location.search);
let projectHome = location.pathname === "/projects";
let draft = projectHome || query.has("new");
let session = draft ? "draft-"+crypto.randomUUID() : query.get("session") || "";
let signature = "";
let sending = false;
let retry = null;
let loading = 0;
let projects=[], projectFilter=query.get("project") || "all";
let previous = [], oldest = 0, accessRevision=null;
let attachments=[];
let pendingPreview=null, stopActive=null, itemNodes=new Map();
const to = (path,extra={}) => path+"?"+new URLSearchParams({session,...extra});
const scroll=el("scroll");
const nearBottom=()=>scroll.scrollHeight-scroll.clientHeight-scroll.scrollTop<48;
function updateLatest(){ el("jump-latest").hidden=projectHome || nearBottom(); }
function followBottom(){ scroll.scrollTop=scroll.scrollHeight;updateLatest(); }
function keepScroll(change){
  const follow=nearBottom();
  change();
  if(follow)followBottom();else updateLatest();
}
scroll.addEventListener("scroll",updateLatest,{passive:true});
el("jump-latest").onclick=followBottom;
const closeOptions = event=>{
  const options=el("composer-options");
  if(options.open && (event.key==="Escape" || event.type==="click" && !options.contains(event.target)))options.open=false;
};
document.addEventListener("click",closeOptions);
document.addEventListener("keydown",closeOptions);
workspaceSidebar.onChange(async()=>{signature="";await refresh();});
function showError(error) {
  el("notice").textContent = error instanceof TypeError ? "无法连接本地服务，请检查启动窗口后刷新。" : error.message;
}
function renderDraftMedia(){
  el("draft-media").replaceChildren(...attachments.map(item=>{
    const card=mediaTile(item,item.url),remove=node("button","移除");
    remove.type="button";remove.onclick=()=>{
      URL.revokeObjectURL(item.url);attachments=attachments.filter(a=>a!==item);retry=null;renderDraftMedia();
    };
    card.append(remove);return card;
  }));
}
el("attach").onchange=e=>{
  const files=Array.from(e.target.files);e.target.value="";
  const all=[...attachments,...files];
  if(all.length>4 || all.reduce((n,f)=>n+f.size,0)>8*1024*1024 || files.some(f=>!["image/png","image/jpeg","image/webp","audio/wav","audio/x-wav","video/mp4"].includes(f.type))){
    el("notice").textContent="请选择 PNG、JPEG、WebP、PCM WAV 或 H.264 MP4。每条最多 4 个附件，共 8 MiB。";return;
  }
  attachments.push(...files.map(file=>({file,name:file.name,mime:file.type,size:file.size,url:URL.createObjectURL(file)})));
  retry=null;renderDraftMedia();el("notice").textContent="";
};
function encodeAttachment(item){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>resolve({name:item.name,data:reader.result.split(",")[1]});
    reader.onerror=()=>reject(new Error("无法读取附件 "+item.name));
    reader.readAsDataURL(item.file);
  });
}
function placeComposer(atStart){
  const target=el(atStart?"start-composer":"chat-composer");
  if(el("composer-wrap").parentElement!==target)target.append(el("composer-wrap"));
  el("start-view").hidden=!atStart;
}
function answerMemories(rows, run) {
  const cited=rows.filter(row=>row.cited);
  const group=node("details",null,"answer-memories");
  const summary=node("summary"), arrow=icon("chevron");
  const title=cited.length ? "引用了 "+cited.length+" 条记忆" : "已提供 "+rows.length+" 条记忆";
  const topics=(cited.length ? cited : rows).map(row=>row.topic).join("、");
  summary.append(icon("memory"),node("span",title),node("span",topics,"memory-topics"),arrow);
  group.append(summary);
  const list=node("div",null,"memory-references");
  for(const row of rows){
    const item=node("div");
    const source=node("a",row.topic+" #"+row.id);
    source.href=to("/memory",{version:row.id});
    const via=row.via==="context"?"上下文提供":"工具读取";
    item.append(source,node("small",(row.cited?"回答引用":"已提供，未声明引用")+" · "+via),
      node("p",row.value));
    if(row.condition)item.append(node("small","适用条件 · "+row.condition));
    const votes=node("div",null,"memory-votes"), message=node("small");
    message.setAttribute("role","status");
    for(const [rating,label] of [["helpful","有帮助"],["review","需复核"]]){
      const button=node("button",label,"text-action");
      button.type="button";button.value=rating;
      button.setAttribute("aria-pressed",String(row.feedback===rating));
      button.onclick=async()=>{
        const next=row.feedback===rating?"clear":rating;
        for(const b of votes.children)b.disabled=true;
        try{
          await api("/api/memory/feedback",{session,source:run,version:row.id,rating:next});
          row.feedback=next;
          for(const b of votes.children)b.setAttribute("aria-pressed",String(b.value===next));
          message.textContent=next==="clear"?"已取消反馈":"已记录反馈";
        }catch(error){message.textContent=error.message;}
        finally{for(const b of votes.children)b.disabled=false;}
      };
      votes.append(button);
    }
    item.append(votes,message);
    list.append(item);
  }
  group.append(list);
  group.ontoggle=()=>{
    if(group.open)group.scrollIntoView({block:group.offsetHeight>scroll.clientHeight?"start":"nearest"});
  };
  return group;
}
function entry(item) {
  const card = node("article", null, item.kind);
  const label = item.kind==="user" ? "你" : "EvoMind";
  const stamp = new Date(item.time).toLocaleString("zh-CN", {month:"numeric", day:"numeric", hour:"2-digit", minute:"2-digit"});
  card.append(node("small", label + "  ·  " + stamp, "message-meta"));
  if(item.kind==="reply" && (item.calls?.length || item.context?.skill_matches?.length)){
    card.append(executionRecord(item.calls || [],item.context?.skill_matches || []));
  }
  card.append(item.kind==="reply" ? richText(item.text) : node("p", item.text ?? item.quote));
  for(const asset of item.attachments || [])card.append(mediaTile(asset));
  if (item.reason === "partial_answer") card.append(node("small", "本次答复已达长度上限，可发消息继续。"));
  else if (item.kind === "reply" && item.reason && !["final_answer", "model_output_limit"].includes(item.reason)) {
    const reasons={user_cancelled:"已停止生成",context_budget_exhausted:"模型输入超过上下文预算",model_budget_exhausted:"模型预算已用尽或待结算",tool_budget_exhausted:"本轮工具次数已用尽",model_transport_error:"连接模型失败",model_protocol_error:"模型回执未能完成"};
    card.append(node("small",reasons[item.reason] || "回合已停止"));
  }
  if(item.kind==="reply" && item.reason){
    if(item.memories?.length)card.append(answerMemories(item.memories,item.source));
    const bar=node("div",null,"reply-actions");bar.append(copyButton(item.text,"复制回答"));
    if(item.source){
      const inspect=node("button","查看记忆使用","text-action");inspect.type="button";
      inspect.onclick=()=>memoryInspector.open(item.source);bar.append(inspect);
    }
    if(item.reason==="final_answer" && item.source && !item.context?.skill_candidate){
      const save=node("a","提取方法");save.href=to("/skills",{source:item.source});bar.append(save);
      const task=node("a","保存检查点");task.href=to("/settings",{checkpoint:item.source});bar.append(task);
    }
    for(const skill of item.context?.used_skills || (item.context?.used_skill?[item.context.used_skill]:[])){
      const method=node("a","已读取技能 · v"+skill.version);
      method.title="技能 #"+skill.id;
      method.href=to("/skills",{run:item.source});bar.append(method);
    }
    if(item.context?.workspace){
      const state=item.context.workspace;
      card.append(node("small","写入 "+state.changed.length+" 次 · 隔离单测 "+
        ({passed:"通过",failed:"未通过",not_run:"未验证"}[state.unittest])));
    }
    if(item.learning){
      if(item.learning.method){
        const a=node("a","审核复盘候选 · v"+item.learning.version);
        a.href=to("/skills",{skill:item.learning.method});bar.append(a);
      }else{
        const status={skipped:"单次常规读取，已跳过技能复盘。",noop:"本次复盘未发现可复用的新方法。",
          failed:"技能复盘未完成。",rejected:"复盘未通过来源、版本或局部修改检查。"}[item.learning.status];
        if(status)card.append(node("small",status));
      }
    }
    if(item.context?.skill_candidate){
      const link=node("a","审核或查看技能");link.href=to("/skills",{skill:item.context.skill_candidate.id});bar.append(link);
    }
    const mediaSources=(item.calls || []).filter(a=>item.context?.inspector?.tool_ids.includes(a.provider_id) && ["search_media","read_media"].includes(a.tool)).flatMap(a=>a.result.items || []);
    for(const asset of new Map(mediaSources.map(r=>[r.id,r])).values()){
      const link=node("a","附件 · "+asset.name);link.href="/memory?"+new URLSearchParams({session:asset.session,source:asset.source});bar.append(link);
    }
    for(const hit of item.context?.history_sources || []){
      const a=node("a",(hit.role==="user"?"原话":"答复")+" #"+hit.source);
      a.href="/memory?"+new URLSearchParams({session:hit.session,source:hit.source});bar.append(a);
    }
    card.append(bar);
  }
  if (item.retry_text) {
    const retryButton = node("button", "重新编辑问题", "text-action");
    retryButton.onclick = () => {
      const input = el("message");
      if (input.readOnly || (input.value && input.value !== item.retry_text)) {
        el("notice").textContent = "请先处理输入框里的消息。";
        return;
      }
      input.value = item.retry_text;
      resizeMessage();
      input.focus();
    };
    card.append(retryButton);
  }
  if (item.extraction === "failed") card.append(node("small", "本轮记忆提取失败 · " + item.extraction_error));
  if (item.auto_saved) card.append(node("small", "本轮自动保存了 " + item.auto_saved + " 条长期记忆。"));
  if (localStorage.getItem("evomind-dev")==="on" && item.kind === "reply" && item.reason && (item.context || item.calls?.length)) {
    const detail = node("details");
    detail.append(node("summary", "回合记录 · " + item.calls.length + " 次工具调用"));
    if (item.context) {
      const ctx = item.context;
      if (ctx.memory_strategy?.startsWith("adaptive")) detail.append(node("p", "按需读取 · 本轮剩余记忆条目额度 " +
        ctx.memory_bytes_remaining + " 字节" + (ctx.extraction_eligible ? "" : " · 原话未满足提取条件")));
      for (const hit of ctx.history_sources || []) {
        const link = node("a", "当时的" + (hit.role === "user" ? "用户原话" : "助手答复") + " · " + hit.session + " #" + hit.source);
        link.href = "/memory?" + new URLSearchParams({session:hit.session, source:hit.source});
        detail.append(node("p", ""), link);
      }
      const versions = [...new Set((ctx.memory_sources || []).map(m => m.id))];
      const sources = versions.map(id => "#" + id).join("、") || "无";
      if (ctx.tools) detail.append(node("p", "可用工具：" + ctx.tools.join("、") + "；历史问答：" + ctx.history_pairs +
        " 对；入模记忆版本：" + sources));
      for (const id of versions) {
        const source = node("details");
        source.append(node("summary", "查看记忆 #" + id + " 与来源"));
        source.ontoggle = async () => {
          if (!source.open || source.childElementCount > 1) return;
          try {
            const v = await api("/api/memory?" + new URLSearchParams({session, version:id}));
            source.append(node("p", v.topic + " · " + v.value), node("small", v.origin + " · " + v.session));
            if (v.quote) source.append(node("blockquote", v.quote));
            else if (v.turn && v.session !== session) {
              const link = node("a", "到来源会话核对原话");
              link.href = "/memory?" + new URLSearchParams({session:v.session});
              source.append(link);
            }
          } catch (error) { source.append(node("p", error.message)); }
        };
        detail.append(source);
      }
    }
    for (const call of item.calls) detail.append(node("p", call.tool + " · " + (call.error || "已返回")),node("pre",JSON.stringify({arguments:call.arguments,result:call.result},null,2)));
    if (item.extraction) {
      const receipt = {complete:"已提取 " + item.candidates + " 条候选", pending:"尚未完成",
        failed:item.extraction_error || "提取失败"};
      detail.append(node("p", "记忆提取 · " + receipt[item.extraction]));
    }
    card.append(detail);
  }
  return card;
}
function syncTimeline(items){
  const list=el("items"), next=new Map();
  for(const item of items){
    const key=item.cursor+":"+item.kind;
    if(next.has(key))continue;
    const value=JSON.stringify(item), existing=itemNodes.get(key);
    const card=existing?.value===value ? existing.card : entry(item);
    next.set(key,{value,card});
  }
  for(const [key,old] of itemNodes){
    const card=next.get(key)?.card;
    if(!card)old.card.remove();else if(card!==old.card)old.card.replaceWith(card);
  }
  let position=list.firstChild;
  for(const {card} of next.values()){
    if(card!==position)list.insertBefore(card,position);
    position=card.nextSibling;
  }
  itemNodes=next;
}
async function refresh(scrollToEnd=false, finishTurn=pendingPreview) {
  const request = ++loading;
  const state = await api("/api/chat" + (session ? "?session=" + encodeURIComponent(session) : ""));
  if (request !== loading) return;
  session = state.session;
  const saved=finishTurn && state.items.some(item=>item.turn_id===finishTurn && item.kind==="reply" && item.reason);
  if(finishTurn && !saved)return false;
  if(previous.length && (state.access_revision!==accessRevision ||
      previous.some(row=>row.visible_until && Date.parse(row.visible_until)<=Date.now()))){
    previous=[];signature="";
  }
  accessRevision=state.access_revision;
  const next = JSON.stringify(state);
  if (next === signature && !saved) return;
  signature = next;
  const follow = nearBottom();
  const directory=state.directory;
  projects=state.projects;
  const current=directory.find(item=>item.id===session);
  if(!draft)projectFilter=String(current?.project ?? "all");
  const group=projects.find(item=>String(item.id)===projectFilter);
  if(projectHome && !group){location.replace("/?new=1");return;}
  const members=group ? directory.filter(item=>item.project===group.id) : [];
  const intended=query.get("session");
  const projectSession=members.find(item=>item.id===intended)?.id || members[0]?.id || intended || "";
  workspaceSidebar.update(state,{active:projectHome?projectSession:draft?"":session, projectHome, projectId:group?.id});
  const breadcrumb=el("breadcrumb");breadcrumb.replaceChildren();
  breadcrumb.hidden=projectHome || !group;
  if(!breadcrumb.hidden){
    const link=node("a",group.name);link.href="/projects?"+new URLSearchParams({project:group.id,session});breadcrumb.append(link);
  }
  const title=projectHome?group.name:draft?"新对话":current?.title || (session==="default"?"我的对话":session);
  el("title").textContent=title;
  const menu=el("current-actions");
  menu.hidden=!(projectHome || current);
  menu.setAttribute("aria-label",projectHome?"当前项目操作":"当前对话操作");
  menu.title=menu.getAttribute("aria-label");
  menu.onclick=()=>projectHome ? workspaceSidebar.projectMenu(menu,group) : workspaceSidebar.chatMenu(menu,current);
  el("inspect").hidden=projectHome;
  el("project-home").hidden=!projectHome;
  el("start-icon").hidden=!projectHome;
  el("start-title").textContent=projectHome?group.name:"开启新对话";
  el("message").placeholder=projectHome?"在「"+group.name+"」中开始对话…":"输入消息…";
  if(projectHome){
    const rows=members.map(item=>{
      const row=workspaceSidebar.chatRow(item);
      row.classList.add("project-chat");
      if(item.recent)row.append(node("time",new Date(item.recent).toLocaleDateString("zh-CN")));
      return row;
    });
    el("project-chats").replaceChildren(...(rows.length?rows:[node("p","项目内还没有对话。","hint")]));
  }
  el("mode").textContent=state.mode==="DeepSeek"?state.model || state.mode:state.mode;
  el("media-share").hidden=state.mode!=="DeepSeek";
  const scope=el("tool-scope"),value=scope.value;
  scope.replaceChildren(new Option("会话与记忆",""),...(state.tool_scopes || []).map(key=>new Option({local:"授权目录 · 只读",work:"任务目录 · 允许写入",web:"公开网页与技术检索"}[key],key)));
  scope.value=Array.from(scope.options).some(o=>o.value===value)?value:"";
  el("tool-scope-field").hidden=scope.options.length===1;
  updateScopeLabel();
  const visible=[...previous,...state.items];
  syncTimeline(visible);
  if(saved){el("outgoing").hidden=true;el("outgoing").replaceChildren();pendingPreview=null;}
  placeComposer(projectHome || (!sending && !visible.some(item=>item.kind==="user")));
  memoryInspector.update(session,visible,{available:!projectHome});
  if((query.get("focus")==="1" || query.get("new")==="1") && !visible.length && document.activeElement===document.body)el("message").focus();
  if(!previous.length){
    const users=visible.filter(x=>x.kind==="user");oldest=users[0]?.cursor;
    el("older").hidden=users.length<40;
  }
  el("pending").hidden = !state.pending;
  el("pending").textContent = state.pending ? "待确认记忆\n" + state.pending : "";
  if (!projectHome && (follow || scrollToEnd))followBottom();else updateLatest();
  return saved;
}
async function send(text, sessionOnly=false) {
  if (sending || (!text.trim() && !attachments.length) || !session) return;
  sending = true;
  if(draft){
    try{
      const project=/^\d+$/.test(projectFilter)?Number(projectFilter):null;
      const title=Array.from(text.trim().replace(/\s+/g," ") || attachments[0]?.name || "新对话").slice(0,40).join("");
      const created=await api("/api/session",{session,action:"create",title,project});
      session=created.session;projectHome=false;draft=false;
      history.replaceState(null,"",to("/",{project:projectFilter}));
      el("project-home").hidden=true;el("title").textContent=title;el("message").placeholder="输入消息…";
    }catch(e){sending=false;showError(e);return;}
  }
  el("send").disabled = true;el("attach").disabled=true;for(const b of el("draft-media").querySelectorAll("button"))b.disabled=true;
  el("message").readOnly = true;
  el("notice").textContent = "";
  memoryInspector.observe({tools: []});
  placeComposer(false);
  el("composer-options").open=false;
  const outgoing = el("outgoing");
  const status=node("p","正在等待答复…","run-status");status.setAttribute("role","status");
  const preview=node("div",null,"stream markdown");
  const reply=node("article",null,"reply");
  reply.append(node("small","EvoMind","message-meta"),status,preview);
  outgoing.replaceChildren(entry({kind:"user", text, time:new Date().toISOString()}),reply);
  outgoing.hidden = false;
  followBottom();
  const share=!el("media-share").hidden && el("share-media").checked;
  const scope=el("tool-scope").value;
  if (!retry || retry.text !== text || retry.session_only!==sessionOnly || retry.share_media!==share || retry.tool_scope!==scope) retry = {session, text, share_media:share, tool_scope:scope, session_only:sessionOnly,turn_id:crypto.randomUUID()};
  // A directory or network grant belongs only to the submitted turn, including on failure.
  el("tool-scope").value="";
  updateScopeLabel();
  el("stop").hidden=false;
  el("stop").disabled=false;
  const activeId=retry.turn_id;
  const output=new StreamPreview(preview,keepScroll);
  let stream,started=false,stopRequested=false,stopSent=false,saved=false,uncertain=false;
  const stop=async()=>{
    if(!started || stopSent)return;
    stopSent=true;
    try{
      const outcome=await api("/api/stop",{session,turn_id:activeId});
      if(outcome.active){status.hidden=false;status.textContent=outcome.status;}
    }catch(e){stopSent=stopRequested=false;el("stop").disabled=false;showError(e);}
  };
  stopActive=()=>{stopRequested=true;el("stop").disabled=true;stop();};
  function resumeInput(){
    for(const item of attachments)URL.revokeObjectURL(item.url);
    attachments=[];renderDraftMedia();el("share-media").checked=false;
    retry=null;el("message").value="";resizeMessage();
    el("notice").textContent="";
  }
  try {
    retry.attachments ??= await Promise.all(attachments.map(encodeAttachment));
    stream=new EventSource(to("/api/generation",{turn:activeId,stream:"1"}));
    let latestTool;
    stream.onmessage=event=>{
      const g=JSON.parse(event.data);
      started=true;
      if(stopRequested)stop();
      if(g.inspector){
        latestTool=g.inspector.tools?.at(-1);
        memoryInspector.observe(g.inspector);
      }
      const label=latestTool && !g.stopped && g.status==="已收到工具结果，正在整理答复"
        ? activityTitle(latestTool.name)+" · "+g.status : g.status;
      keepScroll(()=>{
        status.hidden=g.status==="正在回答";
        if(!status.hidden && status.textContent!==label)status.textContent=label;
      });
      output.push(g.epoch,g.delta);
      if(g.finished)stream.close();
    };
    stream.onerror=()=>{stream.close();started=true;if(stopRequested)stop();};
    await api("/api/turn", retry);
    saved=await refresh(false,activeId);
    if(saved)resumeInput();else uncertain=true;
  } catch (e) {
    if(e instanceof TypeError && stream){
      saved=await refresh(false,activeId).catch(()=>false);
      uncertain=!saved;
    }
    if(saved)resumeInput();else showError(e);
  }
  finally {
    stream?.close();output.close();memoryInspector.observe(null);el("stop").hidden=true;stopActive=null;
    pendingPreview=uncertain ? activeId : null;
    if(uncertain){status.hidden=false;status.textContent="等待确认保存。可刷新对话核对结果。";}
    else {outgoing.hidden=true;outgoing.replaceChildren();}
    if(!el("items").childElementCount)placeComposer(true);
    sending = false; el("send").disabled = false;el("attach").disabled=false;for(const b of el("draft-media").querySelectorAll("button"))b.disabled=false; el("message").readOnly = false;
    if(nearBottom())el("message").focus({preventScroll:true});
  }
}
el("session-only").onclick = () => send(el("message").value, true);
el("composer").onsubmit = e => { e.preventDefault(); send(el("message").value); };
function updateScopeLabel(){
  const scope=el("tool-scope").value;
  el("composer-options").querySelector("summary").textContent =
    {local:"本轮选项 · 授权目录",work:"本轮选项 · 可写任务目录",web:"本轮选项 · 公开资料"}[scope] || "本轮选项";
}
el("tool-scope").onchange=updateScopeLabel;
function resizeMessage(){
  const input=el("message");
  input.style.height="auto";
  input.style.height=input.scrollHeight+"px";
}
el("message").oninput=resizeMessage;
el("message").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault(); send(el("message").value);
  }
};
el("stop").onclick=()=>stopActive?.();
el("older").onclick=async()=>{
  const button=el("older");button.disabled=true;
  try{
    const s=await api(to("/api/chat",{before:oldest}));
    if(s.access_revision!==accessRevision){await refresh();return;}
    const list=s.items;
    previous=[...list,...previous];memoryInspector.prepend(session,list);const users=list.filter(x=>x.kind==="user");
    button.hidden=users.length<40;if(users.length)oldest=users[0].cursor;
    const h=scroll.scrollHeight,t=scroll.scrollTop;
    const cards=list.map(item=>{
      const card=entry(item);itemNodes.set(item.cursor+":"+item.kind,{value:JSON.stringify(item),card});return card;
    });
    el("items").prepend(...cards);scroll.scrollTop=t+scroll.scrollHeight-h;updateLatest();
  }catch(e){showError(e);}finally{button.disabled=false;}
};
function update() { if (!document.hidden && !sending) refresh().catch(showError); }
window.addEventListener("focus", update);
document.addEventListener("visibilitychange", update);
setInterval(update, 12000);
if(/^[1-9]\d{0,17}$/.test(query.get("resume") || "")){
  el("message").value="继续任务 #"+query.get("resume");resizeMessage();
}
if(/^[1-9]\d{0,17}$/.test(query.get("reflect") || "")){
  el("message").value="复盘技能 #"+query.get("reflect");resizeMessage();
}
if(query.has("resume") || query.has("reflect")){
  query.delete("resume");query.delete("reflect");
  history.replaceState(null,"",location.pathname+"?"+query);
}
refresh(true).catch(showError);
