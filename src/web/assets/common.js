"use strict";
const el = id => document.getElementById(id);
const iconPaths = {
  sidebar:"M4 5h16v14H4zM9 5v14",
  compose:"M13 5H5v14h14v-8M12 12l7-7m-2-1 3 3",
  search:"M16 10a6 6 0 1 1-12 0 6 6 0 0 1 12 0zm-1.75 4.25L20 20",
  chat:"M5 5h14v11H9l-4 3z",
  memory:"M5 7c0-3 14-3 14 0s-14 3-14 0zm0 0v10c0 3 14 3 14 0V7M5 12c0 3 14 3 14 0",
  layers:"m12 4 8 4-8 4-8-4zm-8 8 8 4 8-4m-16 4 8 4 8-4",
  settings:"M5 7h14M5 12h14M5 17h14M9 5v4m6 1v4m-5 1v4",
  folder:"M3.5 7a2 2 0 0 1 2-2h4l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z",
  chevron:"m10 6 6 6-6 6",
  more:"M5 12h.1m6.9 0h.1m6.9 0h.1",
  plus:"M12 5v14M5 12h14",
  attach:"m8 12 6-6a3 3 0 0 1 4 4l-8 8a4 4 0 0 1-6-6l8-8m-4 8a1.5 1.5 0 0 0 2 2l6-6",
  send:"M12 18V6m-5 5 5-5 5 5",
  stop:"M7 7h10v10H7z"
};
function icon(name) {
  const ns="http://www.w3.org/2000/svg";
  const picture=document.createElementNS(ns,"svg"), path=document.createElementNS(ns,"path");
  picture.setAttribute("viewBox","0 0 24 24");picture.setAttribute("class","icon");picture.setAttribute("aria-hidden","true");
  path.setAttribute("d",iconPaths[name]);picture.append(path);return picture;
}
for(const item of document.querySelectorAll("[data-icon]"))item.prepend(icon(item.dataset.icon));
function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text != null) item.textContent = text;
  if (className) item.className = className;
  return item;
}
function activityTitle(name){
  return {
    search_history:"检索对话历史",read_context:"读取历史上下文",read_session:"读取来源会话",
    search_media:"查找历史附件",read_media:"读取附件资料",read_skill:"读取技能",
    search_web:"检索公开资料",read_web:"读取网页",read_artifact:"回读工具输出",
    search_content:"搜索内容",create_file:"创建文本文件",edit_file:"精确编辑文件",
    run_shell:"只读命令",run_python:"隔离运行 Python",run_tests:"运行隔离测试",
    read_skill_resource:"读取技能资料",
    list_files:"列出授权目录",search_files:"查找文件",read_file:"读取本机文本",get_project:"查询项目",get_paper:"查询论文"
  }[name] || (name.startsWith("memory_")?"读取确认记忆":"工具调用");
}
function executionRecord(calls,matches=[]){
  const record=node("details",null,"execution-record");
  record.append(node("summary","执行记录 · "+calls.length+" 项"));
  if(matches.length)record.append(node("small","候选技能 · "+matches.map(skill=>skill.name+" v"+skill.version).join("、")));
  for(const call of calls){
    const row=node("details",null,"execution-step");
    const status=call.error?"请求失败":call.result?.exit_code!=null?"退出码 "+call.result.exit_code:"已返回";
    row.append(node("summary",activityTitle(call.tool)+" · "+status+(call.elapsed_ms==null?"":" · "+call.elapsed_ms+" ms")));
    row.append(node("small",call.tool),node("pre",JSON.stringify({arguments:call.arguments,result:call.result},null,2)));
    record.append(row);
  }
  return record;
}
function mediaTile(item, url){
  const card=node("div",null,"media-tile");
  const type=item.mime.split("/")[0];
  const asset=node({image:"img",audio:"audio",video:"video"}[type]);
  asset.src=url || "/media/file/"+encodeURIComponent(item.id);
  if(type==="image"){asset.alt=item.name;asset.loading="lazy";}
  else {asset.controls=true;asset.preload="metadata";}
  card.append(asset,node("small",item.name));
  return card;
}
async function api(path, data) {
  const response = await fetch(path, data ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  } : {});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "本地服务未能完成操作。");
  return result;
}
