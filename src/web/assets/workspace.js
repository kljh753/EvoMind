"use strict";
const params=new URLSearchParams(location.search);
let session=params.get("session") || "";
const page=location.pathname.slice(1);
const endpoint=page;
const url=(path,extra={})=>path+"?"+new URLSearchParams({session,...extra});
const pane=el("content");
const titles={skills:"技能库",settings:"工作区设置"};
el("title").textContent=titles[page];
document.title=titles[page]+" · EvoMind";
function link(title,href){const a=node("a",title);a.href=href;return a;}
function panel(title,detail){
  const box=node("section",null,"panel");box.append(node("h2",title));
  if(detail)box.append(node("p",detail,"hint"));pane.append(box);return box;
}
function action(title,fn){
  const b=node("button",title);b.type="button";b.onclick=async()=>{
    b.disabled=true;try{await fn();}catch(e){el("notice").textContent=e.message;}finally{b.disabled=false;}
  };return b;
}
function input(form,title,value="",kind="text",required=true){
  const label=node("label",title), ctl=node(kind==="area"?"textarea":"input");
  if(kind!=="area")ctl.type=kind;
  ctl.value=value;ctl.required=required;label.append(ctl);form.append(label);return ctl;
}
function form(parent,title,fields,save){
  const d=node("details"),f=node("form");d.append(node("summary",title),f);parent.append(d);
  const inputs=fields.map(args=>input(f,...args));
  const submit=node("button",title,"primary");f.append(submit);
  f.onsubmit=async e=>{e.preventDefault();submit.disabled=true;try{
    await save(...inputs.map(x=>x.type==="number"?Number(x.value):x.value.trim()));
  }catch(err){el("notice").textContent=err.message;}finally{submit.disabled=false;}};
  return d;
}
async function change(path,data,notice="已保存"){
  await api(path,{session,...data});await refresh();el("notice").textContent=notice;
}
function downloadSkill(row){
  const meta=row.metadata || {};
  const markdown=meta.skill_md ?? ["---","name: evomind-method-"+row.id,
    "description: "+JSON.stringify(meta.description || row.steps.split("\n")[0]),"---","",
    "# "+row.name,"","## 适用场景","",meta.conditions || row.terms,"",
    "## 执行步骤","",row.steps,"","## 注意事项","",meta.notes || "按任务和当前工具授权调整。",
    "","## 所需工具","",JSON.parse(row.tools).join("、") || "无",""].join("\n");
  const target=URL.createObjectURL(new Blob([markdown],{type:"text/markdown;charset=utf-8"}));
  const a=node("a");a.href=target;a.download="SKILL.md";a.click();
  setTimeout(()=>URL.revokeObjectURL(target),1000);
}
function showSkillMetadata(parent, fields){
  const labels={compatibility:"兼容环境",license:"许可证","allowed-tools":"声明的工具（仅供查看）"};
  for(const [key,label] of Object.entries(labels)){
    if(fields[key])parent.append(node("p",`${label}　${fields[key]}`));
  }
  for(const [key,value] of Object.entries(fields.metadata || {})){
    parent.append(node("p",`${key}　${value}`,"hint"));
  }
}
function skillImportPanel(){
  const section=panel("导入技能","支持 SKILL.md、ZIP 或一个本地目录。最多 40 项、共 512 KiB。脚本只作文本资料。");
  const file=input(section,"选择 SKILL.md 或 ZIP","","file");
  file.accept=".md,.zip";
  const folder=input(section,"选择技能目录","","file");
  folder.webkitdirectory=true;folder.multiple=true;
  const view=node("div");
  for(const field of [file,folder])field.onchange=()=>{
    if(field.files.length)(field===file?folder:file).value="";
    view.replaceChildren();el("notice").textContent="";
  };
  async function encode(f){
    const bytes=new Uint8Array(await f.arrayBuffer());
    let s="";
    for(let i=0;i<bytes.length;i+=8192)s+=String.fromCharCode(...bytes.subarray(i,i+8192));
    return btoa(s);
  }
  section.append(action("校验并预览",async()=>{
    file.disabled=folder.disabled=true;
    view.replaceChildren();el("notice").textContent="";
    try{
      const files=Array.from(folder.files.length?folder.files:file.files);
      if(!files.length || files.length>40 || files.reduce((n,f)=>n+f.size,0)>512*1024)
        throw Error("请选择最多 40 个文件，共 512 KiB 以内的技能。");
      const upload=folder.files.length?
        {files:await Promise.all(files.map(async f=>({path:f.webkitRelativePath,content:await encode(f)})))}:
        {filename:files[0].name,content:await encode(files[0])};
      const parsed=await api("/api/skill",{session,action:"preview_import",...upload});
      const fields=parsed.frontmatter;
      view.append(node("h3",fields.name),node("p",fields.description));
      showSkillMetadata(view,fields);
      for(const r of parsed.resources)view.append(node("p",r.path+" · "+r.size+" 字节","hint"));
      const body=node("details");body.open=true;
      body.append(node("summary","技能正文"),node("pre",parsed.body));view.append(body);
      view.append(action("保存待审核候选",async()=>{
        const stored=await api("/api/skill",{session,action:"import",sha256:parsed.sha256,...upload});
        await refresh();
        el("notice").textContent=stored.created?"已保存待审核候选。":"技能库已收录这份文件。";
      }));
    }finally{file.disabled=folder.disabled=false;}
  }),action("添加内置修复流程",()=>change("/api/skill",{action:"builtin"})),view);
}
function skillVersionHistory(row, changeRow){
  const history=node("details");
  const labels={name:"名称",terms:"匹配词",description:"描述",conditions:"适用条件",notes:"注意事项",tools:"所需工具"};
  const display=value=>(Array.isArray(value)?value.join("、"):value) || "无";
  history.append(node("summary","版本历史 · "+row.versions.length));
  for(const version of row.versions){
    const card=node("article");
    const meta=version.metadata || {};
    card.id=`skill-${row.id}-version-${version.version}`;
    card.append(node("h3",`v${version.version} · ${version.name}`),node("small",meta.validation || "待独立验证"));
    if(meta.review==="rejected")card.append(node("small","此版本已被人工拒绝。"));
    if(meta.restored_from){
      card.append(link(`恢复自 v${meta.restored_from}`,`#skill-${row.id}-version-${meta.restored_from}`));
    }
    if(version.feedback_run){
      card.append(node("p",`修订依据 · 回合 #${version.feedback_run} · ${version.feedback_note}`,"hint"));
    }
    const comparison=version.comparison;
    if(comparison){
      const diff=node("details");
      diff.append(node("summary",`与 v${comparison.base_version} 比较`));
      for(const {field,before,after} of comparison.fields){
        diff.append(node("p",`${labels[field]}　${display(before)} → ${display(after)}`));
      }
      if(comparison.steps_diff)diff.append(node("pre",comparison.steps_diff));
      if(!comparison.fields.length && !comparison.steps_diff)diff.append(node("p","技能内容无变化。","hint"));
      card.append(diff);
    }
    const steps=node("details");
    steps.append(node("summary","查看此版本步骤"),node("pre",version.steps));
    card.append(steps);
    if(version.version!==row.version){
      card.append(action(`恢复 v${version.version} 为新候选`,()=>changeRow("restore",{target:version.version})));
    }
    history.append(card);
  }
  return history;
}
async function skillScreen(rows){
  const source=Number(params.get("source"));
  const run=Number(params.get("run"));
  if(run && !rows.some(row=>row.uses.some(hit=>hit.id===run))){
    panel("这次读取的技能已不可用","仍可返回对话查看当时的回答。");
  }
  if(source && !rows.some(r=>r.source===source)){
    const p=panel("从这次回答提取方法","系统可从已验证的工具轨迹提取步骤。其他成功回合请写下你亲自确认有效的方法。仅保存适合跨会话复用的内容。");
    p.append(link("核对本次原话",url("/memory",{source})),action("从工具轨迹提取",()=>change("/api/skill",{action:"extract",source})));
    form(p,"记录我验证过的方法",[["方法名称"],["匹配词（空格分隔）"],["执行步骤","","area"]],(name,terms,steps)=>change("/api/skill",{action:"extract",source,name,terms,steps}));
  }
  skillImportPanel();
  if(!rows.length){panel("还没有技能","完成一轮对话后，在回答下方选择「提取方法」。你可以先审核，再决定是否用于其他会话。");return;}
  const filter=panel("查找技能"), search=input(filter,"名称、描述或关键词","","search",false);
  const state=node("select"), label=node("label","技能状态");label.append(state);filter.append(label);
  for(const [value,text] of [["all","全部技能"],["candidate","待审核候选"],["enabled","已启用"],["disabled","已停用"],["rejected","已拒绝"]]){
    state.append(new Option(text,value));
  }
  const cards=[];
  const applyFilter=()=>{
    const query=search.value.trim().toLowerCase();
    for(const [card,row,haystack] of cards)card.hidden=(state.value!=="all" && state.value!==row.state && !(state.value==="enabled" && row.active_version)) || !haystack.includes(query);
  };
  search.oninput=state.onchange=applyFilter;
  for(const row of rows){
    const p=panel(row.name);
    const meta=row.metadata || {};
    const imported=row.origin==="imported" || row.origin==="builtin";
    const status={candidate:"待确认",enabled:"已启用",disabled:"已停用",rejected:"已拒绝"}[row.state];
    p.append(node("small",status+" · v"+row.version+" · "+(meta.validation || "待独立验证"),"skill-status"));
    if(row.active_version && row.active_version!==row.version)p.append(node("p","日常任务仍使用 v"+row.active_version+"。"));
    if(row.active_version){
      const current=row.versions.find(v=>v.version===row.active_version);
      p.append(node("small",current?.metadata.verification?"在用版本 · "+current.metadata.validation:"人工批准试用 · 尚未通过独立验证"));
    }
    if(row.checks?.length){
      const tests=node("details");tests.append(node("summary","独立验证记录 · "+row.checks.length));
      for(const check of row.checks){
        const r=check.result;
        if(check.status==="incomplete"){
          tests.append(node("p","v"+check.version+" · 验证未完成，未取得完整回执"));
          continue;
        }
        const outcome={passed:"通过",routing_failed:"技能匹配未通过",baseline_failed:"旧版未通过保持题",
          cost_failed:"开销增加",quality_failed:"答题未通过",no_gain:"未观察到收益",
          unsafe_or_incomplete:"不安全或未完成"}[check.status.replace(/^replay_/,"")] || check.status;
        tests.append(node("p","v"+check.version+" · "+(r.model==="offline"?"离线回放":"模型实测")+
          " · 对照 "+r.passed.base+"/"+r.tasks+" · 候选 "+r.passed.candidate+"/"+r.tasks+" · "+outcome));
        const tokens=r.tokens_measured || r.tokens.base || r.tokens.candidate
          ? (r.tokens_measured?"Token ":"模拟 Token ")+r.tokens.base+" / "+r.tokens.candidate : "Token 未计量";
        tests.append(node("small","请求 "+r.calls.base+" / "+r.calls.candidate+
          " · 工具 "+r.tools.base+" / "+r.tools.candidate+" · "+tokens));
        if(r.paired)tests.append(node("p","新增成功 "+r.paired.benefit+" · 退化 "+r.paired.regression+
          (r.paired.regression?"（"+r.paired.regression_ids.join("、")+"）":"")+" · 开销上升 "+(r.resource_increases?.length||0)));
        if(r.routing){
          for(const [key,label] of Object.entries({misses:"漏推荐",false_triggers:"误推荐",not_delivered:"未送达",displaced:"挤出其他技能"})){
            if(r.routing[key]?.length)tests.append(node("p",label+"题号　"+r.routing[key].join("、")));
          }
          tests.append(node("small",(r.split==="test"?"最终测试":"分组验证")+" · 排名第一时提供正文，主动读取见实际任务记录"));
          for(const [key,label] of Object.entries({retain:"保持",repair:"修复",transfer:"迁移",near_miss:"相似负例"})){
            const g=r.routing.candidate.groups[key];
            tests.append(node("p",label+"（"+g.total+" 题） · 推荐 "+g.offered+" · 送达 "+g.delivered+" · 答对 "+g.correct));
          }
        }else tests.append(node("small","仅验证技能正文，未评估推荐与读取。"));
      }
      p.append(tests);
    }
    if(!row.available)p.append(node("small","来源不可用，已暂停在任务中使用。"));
    const [description,...more]=row.steps.trim().split("\n");
    p.append(node("p",meta.description || description));
    if(row.terms)p.append(node("p","适用关键词　"+row.terms,"hint"));
    if(meta.conditions)p.append(node("p","适用条件　"+meta.conditions,"hint"));
    if(meta.operation)p.append(node("p","自主复盘 · "+meta.operation+" · "+meta.reason,"hint"));
    if(meta.notes)p.append(node("p","注意事项　"+meta.notes,"hint"));
    if(more.length || meta.description){
      const details=node("details");
      details.append(node("summary","查看完整步骤"),node("pre",row.steps));p.append(details);
    }
    if(imported){
      const origin=node("details");
      origin.append(node("summary",row.origin==="builtin"?"来源 · 内置技能":"来源 · 上传的 SKILL.md"));
      showSkillMetadata(origin,meta.frontmatter || {});
      origin.append(node("p","SHA-256　"+meta.sha256,"hint"));p.append(origin);
      for(const r of meta.resources || []){
        const d=node("details");d.append(node("summary",r.path+" · "+r.size+" 字节"));
        d.ontoggle=async()=>{
          if(!d.open || d.childElementCount>1)return;
          try{
            const result=await api("/api/skill",{session,id:row.id,version:row.version,action:"resource",path:r.path});
            d.append(node("pre",result.text));
          }catch(e){el("notice").textContent=e.message;}
        };p.append(d);
      }
    }else{
      p.append(link("查看来源回合 #"+row.source,"/memory?"+new URLSearchParams({session:row.session,source:row.source})));
    }
    const controls=node("div",null,"buttons");p.append(controls);
    const changeRow=(act,extra={})=>change("/api/skill",{id:row.id,version:row.version,action:act,...extra});
    if(row.active_version)controls.append(action("停用",()=>changeRow("disable")));
    if(!imported && row.available && !["enabled","rejected"].includes(row.state))controls.append(action("确认并跨会话启用",()=>changeRow("enable")));
    if(imported && row.available && !["enabled","rejected"].includes(row.state))
      controls.append(action("已审核，启用试用",()=>changeRow("enable",{reviewed:true,sha256:meta.sha256})));
    controls.append(action(row.locked?"允许自主修订":"锁定自主修订",()=>changeRow(row.locked?"unlock":"lock")));
    controls.append(action("导出 SKILL.md",()=>downloadSkill(row)),
      action("删除",async()=>{if(confirm("从技能库移除此技能并停止今后调用？保留既有回合和审计记录。"))await changeRow("delete");}));
    if(row.state==="candidate")controls.append(action("拒绝候选",()=>changeRow("reject")));
    if(meta.updated)p.append(node("small","最近修订 "+new Date(meta.updated).toLocaleString()));
    cards.push([p,row,[row.name,row.terms,meta.description,meta.conditions].join(" ").toLowerCase()]);
    if(row.id===Number(params.get("skill")))p.scrollIntoView({block:"start"});
    if(imported){
      form(p,"编辑 SKILL.md",[["完整技能文档",meta.skill_md,"area"]],skill_md=>changeRow("edit",{skill_md}));
    }
    let revisionBasis={};
    const editor=imported?null:form(p,"编辑方法",[["名称",row.name],["匹配词",row.terms],["步骤",row.steps,"area"],
      ["描述",meta.description || "","text",false],["适用条件",meta.conditions || "","text",false],["注意事项",meta.notes || "","area",false]],
      (name,terms,steps,description,conditions,notes)=>changeRow("edit",{name,terms,steps,description,conditions,notes,...revisionBasis}));
    const basis=node("p",null,"hint");basis.hidden=true;editor?.querySelector("form").prepend(basis);
    p.append(skillVersionHistory(row,changeRow));
    const u=node("details");u.append(node("summary","使用记录与反馈 · "+row.uses.length));p.append(u);
    for(const hit of row.uses){
      const use=node("article");u.append(use);
      use.append(link("回合 #"+hit.id+" · v"+hit.version+" · "+hit.outcome,"/memory?"+new URLSearchParams({session:hit.session,source:hit.id})));
      if(hit.feedback){
        use.append(link("在来源会话复盘反馈",url("/",{session:hit.session,reflect:hit.id})));
        use.append(node("p",hit.feedback),action("根据这条反馈修订",()=>{
          if(!editor){el("notice").textContent="请在编辑 SKILL.md 中依据反馈修订。";return;}
          revisionBasis={feedback_run:hit.id,feedback_note:hit.feedback};basis.hidden=false;
          basis.textContent="根据回合 #"+hit.id+"（读取 v"+hit.version+"）的反馈修改当前步骤："+hit.feedback;
          editor.open=true;editor.querySelector("textarea").focus();
        }));
      }
      const feedback=form(use,"保存使用反馈",[["反馈或修改建议",hit.feedback || "","area"]],note=>changeRow("feedback",{run:hit.id,note}));
      if(hit.id===run){u.open=true;feedback.open=!hit.feedback;use.scrollIntoView({block:"nearest"});}
    }
  }
}
function taskPanel(s){
  const box=panel("任务检查点","在上方授权来源会话的已有回合。仅同项目的会话可以接续，恢复前请核对实际进度。");
  if(s.projection.status==="available"){
    const summary=node("details");summary.append(node("summary","授权历史摘要 · 版本 "+s.projection.epoch));
    for(const r of s.projection.summary.items){
      summary.append(node("p",r.text),link("核对原话 #"+r.source,url("/memory",{source:r.source})));
    }
    box.append(summary);
  }
  for(const call of s.unresolved){
    box.append(node("p","待核对 · "+call.tool+" · "+call.turn_id+"。没有确定回执，请先核对结果。"));
  }
  for(const t of s.tasks){
    const a=node("article");box.append(a);
    a.append(node("strong","#"+t.id+" · "+t.goal),node("p",(t.progress?t.progress+" · ":"")+"下一步 · "+t.next_step));
    if(t.blockers)a.append(node("p","阻塞 · "+t.blockers));
    a.append(link("核对原话",url("/memory",{session:t.session,source:t.source})),document.createTextNode(" · "),
             link("在本会话继续",url("/",{resume:t.id})));
  }
  const old=s.checkpoint, source=params.get("checkpoint") || old.source || "";
  const d=form(box,"保存任务检查点",[
    ["来源回合号",source,"number"],["任务目标",old.goal || ""],
    ["约束原话，每行一条",old.constraints?.join("\n") || "","area"],
    ["已完成",old.progress || "","area",false],["阻塞事项",old.blockers || "","area",false],
    ["下一步",old.next_step || ""]
  ],(source,goal,quotes,progress,blockers,next_step)=>change("/api/checkpoint",{
      source,goal,constraints:quotes.split("\n").map(x=>x.trim()).filter(Boolean),
      progress,blockers,next_step,base_version:old.version || 0,state:blockers?"blocked":"active"
  },"任务检查点已保存。"));
  if(old.status==="available" && old.state!=="done"){
    box.append(action("标记任务完成",()=>change("/api/checkpoint",{...old,base_version:old.version,state:"done"})));
  }
  if(params.has("checkpoint") && String(old.source)!==source){
    d.open=true;d.scrollIntoView({block:"center"});
  }
}
function settingsScreen(s){
  const m=panel("模型连接",s.mode+" · "+(s.model || "本地服务")+" · API 密钥"+(s.key_present?"已配置":"未配置"));
  m.append(node("p","DeepSeek 密钥由本机服务读取。启动环境可通过 DEEPSEEK_API_KEY 配置。","hint"));
  if(s.model)m.append(action(s.model_enabled?"暂停模型连接":"恢复模型连接",()=>change("/api/model",{action:s.model_enabled?"pause":"resume"})));
  const tools=panel("任务工具");
  tools.append(node("p",s.learn_skills?"已开启工具轨迹复盘，常规单次读取可跳过，每轮最多追加一次候选判断。":"技能自主复盘已关闭，启动时可通过 --learn-skills 开启。"));
  const scopes=s.tool_scopes || [];
  if(scopes.includes("work"))tools.append(node("p","专用任务目录已授权创建和精确编辑。"+
    (s.sandbox_enabled?"可在 WASI 只读快照运行 Python 和 unittest。":"Python 执行未开启。")));
  tools.append(node("p",scopes.includes("local")?"授权目录只读已启用。":"使用 --read-root 启用指定目录的只读权限。"),
    node("p",scopes.includes("web")?"公开研究工具已启用。":"使用 --public-web 启用公开资料检索和网页读取。"),
    node("p","在聊天的「本轮选项」中选择工具。公开查询只使用当前输入，文件阅读只访问启动时授权的目录。","hint"));
  const pref=panel("记忆与隐私","历史授权限于所选会话已有的回合。");
  const inspector=node("a","查看长期记忆");
  inspector.href="/memory?"+new URLSearchParams({session});
  pref.append(inspector);
  const snapshot=node("ul");
  pref.append(snapshot);
  api(url("/api/memory")).then(data=>{
    const current=data.memories.filter(row=>row.scope===data.scope && row.status==="active");
    snapshot.replaceChildren(...current.slice(0,3).map(row=>node("li",row.topic+" · "+row.value)));
    if(!current.length)snapshot.append(node("li","当前作用域暂无有效记忆。"));
  }).catch(e=>{el("notice").textContent=e.message;});
  pref.append(node("p","长期记忆已内置。回答时按需检索，答复后核对本轮原话，存疑内容留待确认。"),
    node("p","可在记忆页逐条管理。用「仅用当前对话发送」可让这一轮跳过长期记忆和技能学习。","hint"));
  for(const row of s.grants){
    const a=node("article");pref.append(a);a.append(node("strong",row.title),node("p",(row.project || "未分组")+" · "+(row.through_id?"已授权至 #"+row.through_id:"未授权")));
    if(row.through_id!==row.latest)a.append(action("授权已有回合",()=>change("/api/history/access",{session:row.session,action:"grant"})));
    if(row.through_id)a.append(action("撤销授权",()=>change("/api/history/access",{session:row.session,action:"revoke"})));
  }
  taskPanel(s);
  const devPanel=panel("开发者"),d=node("details");devPanel.append(d);d.append(node("summary","模型用量与调试"));
  const b=s.budget;
  if(b.configured){
    m.append(node("p","共享预算 · 剩余 "+b.remaining_requests+" / "+b.max_requests+
      " 次 · 已结算或预留约 $"+b.accounted_usd+" / $"+b.cap_usd));
    if(b.requests?.some(r=>r.status!=="settled" && !r.phase.startsWith("web_")))
      m.append(node("p","有请求尚未结清，请核对回执。后续请求将在发送前停止。","hint"));
  }
  if(s.asr.requests)d.append(node("p","语音转录 · "+s.asr.requests+" 次 · 计费时长 "+s.asr.billed_seconds+" 秒 · "+s.asr.unresolved+" 次待核对"));
  const dev=node("label"),check=node("input");check.type="checkbox";check.checked=localStorage.getItem("evomind-dev")==="on";check.onchange=()=>localStorage.setItem("evomind-dev",check.checked?"on":"off");dev.append(check," 在聊天中显示开发者轨迹");d.append(dev);
  if(b.requests?.length){for(const r of b.requests.slice(-60).reverse())d.append(node("p","#"+r.id+" · "+r.phase+" · "+r.status+" · 输入 "+(r.prompt_tokens??"待结算")+" / 输出 "+(r.completion_tokens??"待结算")+" Token"));}
  const gone=panel("已移出的会话",s.removed.length?"":"列表为空。");for(const r of s.removed)gone.append(action("恢复 "+r.title,()=>change("/api/session",{session:r.session,action:"restore"})));
}
async function refresh(){
  const data=await api(url("/api/"+endpoint,page==="skills"?{summary:"1"}:{}));pane.replaceChildren();
  if(page==="skills")await skillScreen(data);else settingsScreen(data);
}
workspaceSidebar.load().then(state=>{session=state.session;return refresh();}).catch(e=>el("notice").textContent=e.message);
