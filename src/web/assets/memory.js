"use strict";
let session = new URLSearchParams(location.search).get("session") || "";
const types = {fact:"事实", plan:"兼容计划", preference:"偏好", experience:"经验"};
const statuses = {active:"有效", disabled:"已停用", expired:"已到期", invalidated:"已失效", superseded:"已替代"};
const transitions = {created:"建立长期记忆", changed:"长期记忆变化", corrected:"纠正旧值", temporary:"仅本次例外", expired:"阶段性偏好到期", renewed:"明确续期", legacy:"历史版本"};
let state;
function message(text) { el("notice").textContent = text; }
function action(title, handler) {
  const button = node("button", title);
  button.onclick = async () => {
    button.disabled = true;
    try { await handler(); } catch (error) { message(error.message); }
    finally { button.disabled = false; }
  };
  return button;
}
function reviewCard(row) {
  const card = node("article");
  card.append(node("h3", row.topic), node("p", row.value), node("blockquote", row.quote),
              node("small", types[row.type] + " · 来源会话 " + row.session));
  if (row.previous != null) card.append(node("p", "原有记忆 · " + row.previous));
  for (const [label, command] of [["确认","确认记住"], ["拒绝","不用记"]]) {
    card.append(action(label, async () => {
      const result = await api("/api/turn", {session:row.session, turn_id:crypto.randomUUID(), text:command + "第" + row.id + "条"});
      message(result.answer); await refresh();
    }));
  }
  return card;
}
function memoryCard(row) {
  const card = node("article");
  card.id="version-"+row.id;
  const heading = node("div", null, "memory-heading");
  heading.append(node("h3", row.topic));
  card.append(heading, node("p", row.value ?? "来源已不可用。"),
    node("small", [types[row.type], scopeLabel(row), statuses[row.status], "版本 #" + row.id, new Date(row.time).toLocaleString()].join(" · ")));
  if(row.condition) card.append(node("small", "适用条件 · " + row.condition));
  const use=state.version_usage?.[row.id];
  if(use)card.append(node("small","本会话 · 已提供 "+use.delivered+" 次 · 声明引用 "+use.cited+
    " 次 · 有帮助 "+use.helpful+" 次 · 需复核 "+use.review+" 次"));
  if(row.valid_until) card.append(node("small", "有效期截至 · " + new Date(row.valid_until).toLocaleString()));
  const details = node("details");
  details.append(node("summary", "来源与证据"));
  details.ontoggle = async () => {
    if (!details.open || details.childElementCount > 1) return;
    try {
      const v = await api("/api/memory?" + new URLSearchParams({version:row.id, session}));
      details.append(node("small", v.origin + " · " + v.session));
      if(v.evidence) details.append(node("blockquote", v.evidence.text));
      else if(v.origin === "聊天原话") details.append(node("p", "当前会话无法读取此来源。"));
    } catch (error) { message(error.message); }
  };
  const change = (op, extra) => api("/api/memory/change", {session, topic:row.topic, version:row.id, action:op, ...extra});
  card.append(details);
  if (row.renewable) card.append(action("续期", async () => {
    const deadline = window.prompt("输入新的截止时间（ISO 格式，需包含时区）");
    if (deadline === null) return;
    await change("renew", {valid_until:deadline.trim()});
    if (el("memory-status").value === "expired") el("memory-status").value = "active";
    await refresh(); message("已续期并生成新版本。");
  }));
  if (row.status !== "expired") card.append(action("纠正", async () => {
    const value = window.prompt("输入纠正后的内容", row.value ?? "");
    if (value === null) return;
    await change("correct", {value}); await refresh(); message("已保存纠正。");
  }));
  card.append(action("删除", async () => {
    const target = [row.topic, scopeLabel(row), row.condition || "无适用条件"].join(" · ");
    if (!window.confirm("删除「" + target + "」的所有版本？关联来源将停止用于记忆召回。原有聊天和执行轨迹保留。")) return;
    await change("forget"); await refresh(); message("已删除该主题的长期记忆。");
  }));
  if(row.status === "active" || row.status === "disabled") {
    const enabled = row.status === "active";
    card.append(action(enabled ? "停用" : "恢复", async () => {
      await change(enabled ? "disable" : "restore");
      await refresh();
      message(enabled ? "已停用记忆。" : "已恢复记忆。");
    }));
  }
  if(row.scope === state.scope){
    const graph = node("button","演化关系图","evo-open");
    graph.setAttribute("aria-haspopup","dialog");
    graph.prepend(icon("layers"));
    heading.append(graph);
    card.append(timeline(row, graph));
  }
  return card;
}
function timeline(row, graph) {
  const details = node("details",null,"memory-timeline");
  details.append(node("summary", "演化时间线"));
  const read = () => api("/api/memory?" + new URLSearchParams({version:row.id, session, timeline:1}));
  // Only an expanded timeline holds a shared snapshot of its authorized entries.
  let opened;
  graph.onclick = () => showEvolution(row, (details.open && opened) || read());
  details.ontoggle = async () => {
    if (!details.open) {
      opened = null;
      details.replaceChildren(details.firstElementChild);
      return;
    }
    const request = opened = read();
    try {
      const entries = await request;
      if (opened !== request || !details.open) return;
      const list = node("ol");
      for (const entry of entries) {
        const item = node("li");
        const versions = entry.kind === "temporary" ? "沿用版本 #" + entry.previous
          : entry.previous ? "#" + entry.previous + " → #" + entry.version : "版本 #" + entry.version;
        const label = entry.kind === "created" && entry.valid_until ? "建立阶段性偏好" : transitions[entry.kind];
        item.append(node("strong", label), node("small",
          [versions, statuses[entry.status], new Date(entry.time).toLocaleString()].filter(Boolean).join(" · ")));
        if (entry.valid_until) item.append(node("small", "有效期截至 · " + new Date(entry.valid_until).toLocaleString()));
        if (entry.value !== null) item.append(node("p", entry.value));
        if (entry.reason) item.append(node("p", "变化原因 · " + entry.reason));
        if (entry.evidence) item.append(node("blockquote", entry.evidence.text));
        else if (entry.kind === "temporary") item.append(node("p", "来源不可用。"));
        list.append(item);
      }
      details.append(list.childElementCount ? list : node("p", "没有可查看的变化记录。"));
    } catch (error) {
      if (opened === request) { opened = null; details.open = false; message(error.message); }
    }
  };
  return details;
}
async function showEvolution(row, request) {
  const dialog = el("evolution"), body = el("evo-body");
  const loading = node("p","正在读取演化记录…","evo-notice");
  loading.setAttribute("role","status");
  el("evo-title").textContent = row.topic;
  el("evo-scope").textContent = [types[row.type], scopeLabel(row), row.condition].filter(Boolean).join(" · ");
  body.replaceChildren(loading);
  dialog.showModal();
  try {
    const entries = await request;
    if (!dialog.open || !loading.isConnected) return;
    if (!entries.length) { loading.textContent = "当前会话没有可查看的演化记录。"; return; }
    drawEvolution(body, entries);
  } catch (error) { loading.textContent = error.message; }
}
el("evolution").onclose = event => {
  if (event.target.open) return;
  event.target.onkeydown = null;
  el("evo-body").replaceChildren();
  el("evo-title").textContent = el("evo-scope").textContent = "";
};
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) return;
  // A different tab may revoke access. Do not keep an old graph for the next visit.
  el("evolution").close();
  for (const list of document.querySelectorAll(".memory-timeline[open]")) list.open = false;
});

function evolutionDetail(entry, versions) {
  const change = node("div"), source = node("div");
  const prior = versions.get(entry.previous);
  const label = transitions[entry.kind] || transitions.legacy;
  const time = new Date(entry.time).toLocaleString();
  change.append(node("h3",label), node("small",time));
  if (entry.kind === "temporary") {
    change.append(node("p","仅适用于当次请求，未改写长期版本 #" + entry.previous + "。"));
  } else if (entry.kind === "expired") {
    change.append(node("p","版本 #" + entry.version + " 已到期，停止用于默认检索。"));
  } else {
    const values = node("div",null,"evo-values");
    if (prior) values.append(node("span","#" + prior.version + " " + (prior.value ?? "内容不可用")),node("span","→"));
    values.append(node("strong","#" + entry.version + " " + (entry.value ?? "内容不可用")));
    change.append(values);
    if (entry.valid_until) change.append(node("small","有效期截至 " + new Date(entry.valid_until).toLocaleString()));
  }
  if (entry.reason) change.append(node("p","变化原因 · " + entry.reason));
  const evidence = entry.evidence;
  if (entry.kind === "expired") {
    source.append(node("h3","到期依据"), node("p","按该版本保存的有效期判定，不产生新版本。"));
  } else if (evidence) {
    source.append(node("h3",entry.kind === "renewed" ? "沿用的原始证据" : "用户原话"),
      node("small",evidence.session + " · 回合 #" + evidence.run_id), node("blockquote",evidence.text));
  } else {
    source.append(node("h3","来源与证据"),node("p","当前没有可查看的原话。"));
  }
  return [change, source];
}

function drawEvolution(body, entries) {
  // Expiry shares a version ID, and a one-off exception has no ID of its own.
  // Use the chronological event index for selection and the version ID for edges.
  const versions = new Map(), columns = new Map();
  const stage = node("div",null,"evo-stage"), track = node("div",null,"evo-track");
  const controls = node("div",null,"evo-controls"), position = node("span",null,"evo-position");
  const detail = node("div",null,"evo-detail");
  detail.setAttribute("aria-live","polite");
  const edges = {changed:"变更", corrected:"纠正", renewed:"续期"};
  const buttons = entries.map((entry, index) => {
    const side = entry.kind === "temporary" || entry.kind === "expired";
    const button = node("button",null,side ? "evo-event" : "evo-version");
    button.dataset.kind = entry.kind;
    button.setAttribute("aria-pressed","false");
    const date = node("time",new Date(entry.time).toLocaleDateString("zh-CN",{month:"short",day:"numeric"}));
    date.dateTime = entry.time;
    if (side) {
      button.append(node("strong",entry.kind === "temporary" ? "仅本次例外" : "偏好到期"), date);
    } else {
      versions.set(entry.version,entry);
      const meta = node("span");
      meta.append(node("b","#" + entry.version),node("span",entry.status === "active" ? "当前有效" : statuses[entry.status]));
      button.dataset.status = entry.status;
      button.append(meta, node("strong",entry.value ?? "内容不可用"),date);
      const column = node("div",null,"evo-column");
      column.dataset.version = entry.version;
      column.append(button);
      columns.set(entry.version,column);
    }
    button.onclick = () => select(index);
    return button;
  });
  let previous;
  for (const [id, entry] of versions) {
    // Never invent a transition across a missing link in a legacy record.
    if (previous && entry.previous === previous) {
      track.append(node("span",edges[entry.kind] || "更新","evo-edge"));
    }
    track.append(columns.get(id));
    previous = id;
  }
  entries.forEach((entry, index) => {
    if (entry.kind === "temporary" || entry.kind === "expired") {
      const owner = entry.kind === "temporary" ? entry.previous : entry.version;
      (columns.get(owner) || track).append(buttons[index]);
    }
  });
  const back = node("button"), next = node("button");
  for (const [button, name] of [[back,"上一个事件"],[next,"下一个事件"]]) {
    button.append(icon("chevron"));
    button.setAttribute("aria-label",name);
    button.title = name;
  }
  controls.append(node("span",versions.size + " 个版本 · " + entries.length + " 个事件"));
  if (entries.length > versions.size) {
    const legend = node("span",null,"evo-legend");
    legend.append(node("span","版本演化"),node("span","例外或到期"));
    controls.append(legend);
  }
  controls.append(back,position,next);
  stage.append(track);
  body.replaceChildren(controls,stage,detail);
  let selected = -1;
  function select(index) {
    if (index < 0 || index >= entries.length) return;
    buttons[selected]?.setAttribute("aria-pressed","false");
    selected = index;
    const button = buttons[index];
    button.setAttribute("aria-pressed","true");
    back.disabled = index === 0;
    next.disabled = index === entries.length - 1;
    position.textContent = (index + 1) + " / " + entries.length;
    detail.replaceChildren(...evolutionDetail(entries[index], versions));
    detail.scrollTop = 0;
    button.scrollIntoView({block:"nearest",inline:"center"});
  }
  back.onclick = () => select(selected - 1);
  next.onclick = () => select(selected + 1);
  el("evolution").onkeydown = event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const target = {ArrowLeft:selected - 1, ArrowRight:selected + 1, Home:0, End:entries.length - 1}[event.key];
    if (!Number.isInteger(target)) return;
    event.preventDefault();
    select(target);
    buttons[selected].focus({preventScroll:true});
  };
  select(entries.length - 1);
}

function scopeLabel(row) {
  return row.project || (row.scope === "workspace" ? "未分组" : "已解散项目 " + row.scope.split(":")[1]);
}
function renderMemories() {
  const query = el("search").value.trim().toLowerCase();
  const kind = el("memory-kind").value, scope = el("memory-scope").value, status = el("memory-status").value;
  const condition = el("memory-condition").value;
  const rows = state.memories.filter(r => (!kind || kind === r.type) && (!scope || scope === r.scope)
    && (!status || status === r.status) && (!condition || condition === "condition:" + r.condition)
    && [r.topic, r.value ?? "", r.condition].join(" ").toLowerCase().includes(query));
  el("memories").replaceChildren(...(rows.length ? rows.map(memoryCard) : [node("p", "没有匹配的记忆。")]));
}

let mediaData;
const query = new URLSearchParams(location.search);
let tab=query.has("source") || query.has("browse")?"history":"confirmed";
let cursor=null, sequence=0;
function option(value,label){const o=node("option",label);o.value=value;return o;}
async function originals(next){
  const seq=++sequence, p=new URLSearchParams({session,workspace:1,filter_session:el("history-session").value,
    project:el("history-project").value,since:el("since").value,until:el("until").value});
  if(query.has("source"))p.set("source",query.get("source"));
  if(next)p.set("cursor",next);
  const data=await api("/api/history?"+p);if(seq!==sequence)return;
  if(!next)el("original-rows").replaceChildren();
  for(const row of data.items){
    const card=node("article");card.append(node("small","#"+row.run_id+" · "+row.session+" · "+new Date(row.started_at).toLocaleString()),
      node("p","用户原话 · "+row.user_text),node("p","当时的助手答复 · "+row.answer));
    for(const item of row.attachments || [])card.append(mediaTile(item));
    if(row.blocked)card.append(node("small","已停止用于 Agent 上下文"));
    else card.append(action("停止使用这一回合",async()=>{
      if(confirm("停止在 Agent 上下文中使用此回合及关联确认值？")){
        await api("/api/history/access",{session:row.session,source:row.run_id,action:"block"});await refresh();
      }}));
    el("original-rows").append(card);
  }
  if(!el("original-rows").childElementCount)el("original-rows").append(node("p","当前范围没有历史记录。"));
  cursor=data.next_cursor;el("next-page").hidden=!cursor;
}
function renderMedia(){
  const terms=el("media-search").value.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const kind=el("media-kind").value, project=el("media-project").value;
  const rows=mediaData.items.filter(m=>{
    const content=[m.name,m.description,m.transcript].join(" ").toLowerCase();
    return (!kind || m.mime.startsWith(kind+"/")) && (!project || String(m.project_id ?? 0)===project)
      && terms.every(term=>content.includes(term));
  });
  el("media-list").replaceChildren(...rows.map(m=>{
    const card=node("article");card.append(mediaTile(m),node("p",(m.project ? m.project+" · " : "")+m.session+" · "+new Date(m.created).toLocaleString()+
      " · "+Math.ceil(m.size/1024)+" KiB"+(m.seconds?" · "+Math.ceil(m.seconds)+" 秒":"")));
    if(m.source){
      const source=node("a","查看来源回合 #"+m.source);source.href="/memory?"+new URLSearchParams({session:m.session,source:m.source});
      card.append(source);
    }
    if(m.description)card.append(node("p",m.description));
    if(m.transcript!=null){
      const transcript=node("details");transcript.append(node("summary","语音转录"),node("p",m.transcript || "回执中没有可显示的语音。"));card.append(transcript);
    }else if(m.asr_state)card.append(node("p","转录请求待核对"));
    const change=(action,extra={})=>api("/api/media",{session,id:m.id,action,...extra});
    card.append(action("编辑描述",async()=>{
      const description=prompt("输入附件描述",m.description);
      if(description!==null){await change("describe",{description});await refresh();}
    }),action("删除附件",async()=>{
      if(confirm("删除本机原件、描述和转录？原对话会保留。")){
        await change("delete");await refresh();message("已删除附件。");
      }
    }));
    if(mediaData.online && m.seconds && !m.asr_state)card.append(action("转录语音",async()=>{
      if(confirm("将这份音频或视频音轨发送给 DeepSeek 转录？按时长单独计费，每次最多 60 秒。")){
        await change("transcribe",{consent:true});await refresh();
      }
    }));
    return card;
  }));
  if(!rows.length)el("media-list").append(node("p",terms.length || kind || project?"没有匹配的资料。":"还没有附件。可在对话中添加图片、音频或视频。"));
}
el("media-search").oninput=()=>{if(mediaData)renderMedia();};
for(const id of ["media-kind","media-project"])el(id).onchange=()=>{if(mediaData)renderMedia();};
async function selectTab(id){
  tab=id;
  for(const button of el("memory-tabs").children){
    const selected=button.dataset.tab===id;el(button.dataset.tab).hidden=!selected;
    button.setAttribute("aria-pressed",String(selected));
  }
  if(id==="history")await originals(null);
  if(id==="media")renderMedia();
}
async function refresh(){
  [state,mediaData]=await Promise.all([api("/api/memory?"+new URLSearchParams({session,search_hits:1})),api("/api/media")]);session=state.session;
  const c=state.counts;
  const categories=[["confirmed","确认记忆",c.active,"条"],["history","历史记录",state.history_count,"轮"],["media","会话附件",mediaData.count,"个"]];
  el("memory-tabs").replaceChildren(...categories.map(([id,label,count,unit])=>{
    const b=action("",()=>selectTab(id));b.dataset.tab=id;b.setAttribute("aria-controls",id);
    b.append(node("span",label),node("strong",count+" "+unit));return b;
  }));
  el("memory-overview").textContent = "事实 "+c.fact+" · 偏好 "+c.preference+" · 经验 "+c.experience
    +" · 有效 "+c.active+" · 待审 "+c.pending+" · 停用 "+c.disabled+" · 到期 "+c.expired+" · 失效 "+c.invalidated+" · 历史版本 "+c.superseded;
  const scope = el("memory-scope"), selected = scope.value;
  const scopes = new Map(state.memories.map(row => [row.scope, scopeLabel(row)]));
  scope.replaceChildren(option("", "所有作用域"), ...Array.from(scopes, ([key,label]) => option(key,label)));
  scope.value = scopes.has(selected) ? selected : "";
  const condition = el("memory-condition"), selectedCondition = condition.value;
  const conditions = [...new Set(state.memories.map(row => row.condition).filter(Boolean))];
  conditions.sort((left, right) => left.localeCompare(right, "zh-CN"));
  condition.replaceChildren(option("", "所有条件"), option("condition:", "无适用条件"),
    ...conditions.map(value => option("condition:" + value, value)));
  if ([...condition.options].some(item => item.value === selectedCondition)) condition.value = selectedCondition;
  el("memory-markdown").textContent = state.views["MEMORY.md"];
  el("preferences-markdown").textContent = state.views["preferences.md"];
  const hits = state.search_hits.map(hit => node("li", [hit.topic, "版本 #" + hit.version,
    "回执 #" + hit.receipt_id, new Date(hit.time).toLocaleString()].join(" · ")));
  el("search-hit-list").replaceChildren(...(hits.length ? hits : [node("li", "当前会话暂无可查看的检索命中。")]));
  renderMemories();
  el("reviews").replaceChildren(...(state.pending.length?state.pending.map(reviewCard):[node("p","没有待审核候选。")]));
  if(!el("history-session").options.length){
    el("history-session").append(option("","所有会话"),...state.history_sessions.map(r=>option(r.session,r.title)));
    if(query.has("source") || query.has("browse"))el("history-session").value=session;
    const projects=await api("/api/projects");el("history-project").append(option("","所有项目"),option("0","未分组"),...projects.map(r=>option(r.id,r.name)));
    el("media-project").append(...projects.map(r=>option(r.id,r.name)));
  }
  await selectTab(tab);
}
el("next-page").onclick=()=>originals(cursor).catch(e=>message(e.message));
for(const id of ["history-project","history-session","since","until"])el(id).onchange=()=>{
  query.delete("source");originals(null).catch(e=>message(e.message));
};
el("search").oninput=()=>{if(state)renderMemories();};
for(const id of ["memory-kind","memory-scope","memory-condition","memory-status"])el(id).onchange=()=>{if(state)renderMemories();};
Promise.all([refresh(),workspaceSidebar.load()]).then(()=>{
  if(!query.has("version"))return;
  const target=state.memories.find(r=>String(r.id)===query.get("version") && r.scope===state.scope && r.status==="active");
  if(!target){message("这条记忆已变更或当前不可用。");return;}
  const card=el("version-"+target.id);
  if(card){
    card.classList.add("linked-version");
    card.querySelector("details").open=true;
    card.scrollIntoView({block:"center"});
  }
}).catch(e=>message(e.message));
