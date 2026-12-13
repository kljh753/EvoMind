"use strict";

const workspaceSidebar = (() => {
  const narrow = matchMedia("(max-width: 720px)");
  const scroller = el("sidebar-scroll"), fold = el("fold-sidebar");
  let session = "", project = "", home = false, directory = [], projects = [];
  let refreshPage, searchSequence = 0, menu, menuAnchor;
  let projectEdit, chatEdit, bringProject;

  const chatURL = id => "/?" + new URLSearchParams({session:id});
  function projectURL(id, focus=false) {
    const params = new URLSearchParams({project:id});
    if(session)params.set("session",session);
    if(focus)params.set("focus","1");
    return "/projects?"+params;
  }
  function report(error) {
    el("notice").textContent = error instanceof TypeError ? "无法连接本地服务，请刷新后重试。" : error.message;
  }
  function setCollapsed(collapsed) {
    document.body.classList.toggle("sidebar-collapsed",collapsed);
    fold.setAttribute("aria-expanded",String(!collapsed));
    const label=collapsed?"展开侧栏":"折叠侧栏";
    fold.setAttribute("aria-label",label); fold.title=label;
    el("sidebar-content").inert=collapsed;
    closeMenu();
  }
  function collapsedByDefault() {
    return narrow.matches || localStorage.getItem("evomind-sidebar-collapsed")==="true";
  }
  fold.onclick=()=>{
    const collapsed=!document.body.classList.contains("sidebar-collapsed");
    if(!narrow.matches)localStorage.setItem("evomind-sidebar-collapsed",String(collapsed));
    setCollapsed(collapsed);
  };
  narrow.addEventListener("change",()=>setCollapsed(collapsedByDefault()));
  const scrim=node("button",null,"sidebar-scrim");
  scrim.type="button";scrim.tabIndex=-1;scrim.setAttribute("aria-label","关闭侧栏");
  scrim.onclick=()=>{setCollapsed(true);fold.focus();};
  document.body.append(scrim);
  setCollapsed(collapsedByDefault());

  function closeMenu(restoreFocus=false) {
    if(!menu)return;
    const anchor=menuAnchor;
    menu.remove();menu=null;menuAnchor=null;
    anchor?.setAttribute("aria-expanded","false");
    if(restoreFocus)anchor?.focus();
  }
  document.addEventListener("click",event=>{
    if(menu && !menu.contains(event.target) && !menuAnchor.contains(event.target))closeMenu();
  });
  window.addEventListener("resize",()=>closeMenu());
  document.addEventListener("scroll",event=>{if(menu && !menu.contains(event.target))closeMenu();},true);
  document.addEventListener("keydown",event=>{
    if(event.key==="Escape" && menu){event.preventDefault();closeMenu(true);}
    else if(event.key==="Escape" && narrow.matches && !document.querySelector("dialog[open]") && !document.body.classList.contains("sidebar-collapsed")){
      setCollapsed(true);fold.focus();
    }
  });
  function showMenu(anchor, build, replace=false) {
    const same=anchor===menuAnchor;
    closeMenu();
    if(same && !replace)return;
    menu=node("div",null,"row-menu");menu.setAttribute("role","menu");
    menuAnchor=anchor;anchor.setAttribute("aria-expanded","true");
    build(menu);document.body.append(menu);
    const box=anchor.getBoundingClientRect(), margin=8;
    const below=innerHeight-box.bottom-margin, above=box.top-margin;
    const placeBelow=menu.offsetHeight<=below || below>=above;
    menu.style.maxHeight=Math.max(40,(placeBelow?below:above)-4)+"px";
    menu.style.top=Math.max(margin,placeBelow?box.bottom+4:box.top-menu.offsetHeight-4)+"px";
    menu.style.left=Math.max(margin,Math.min(box.left,innerWidth-menu.offsetWidth-margin))+"px";
    const buttons=[...menu.querySelectorAll("button:not(:disabled)")];
    menu.tabIndex=-1;
    (buttons[0] || menu).focus({preventScroll:true});
    menu.onkeydown=event=>{
      if(event.key==="Tab"){closeMenu();return;}
      if(!buttons.length || !["ArrowDown","ArrowUp","Home","End"].includes(event.key))return;
      event.preventDefault();
      const index=buttons.indexOf(document.activeElement);
      const target=event.key==="Home"?0:event.key==="End"?buttons.length-1:
        (index+(event.key==="ArrowDown"?1:-1)+buttons.length)%buttons.length;
      buttons[target].focus({preventScroll:true});
    };
  }
  function menuItem(label, run, {danger=false, disabled=false}={}) {
    const button=node("button",label,"row-menu-item"+(danger?" danger":""));
    button.type="button";button.disabled=disabled;button.setAttribute("role","menuitem");
    button.onclick=async event=>{
      event.stopPropagation();
      closeMenu(true);
      try{await run();}catch(error){report(error);}
    };
    return button;
  }
  function trigger(label, open) {
    const button=node("button",null,"nav-more");
    button.type="button";button.append(icon("more"));button.title=label;
    button.setAttribute("aria-label",label);button.setAttribute("aria-haspopup","menu");button.setAttribute("aria-expanded","false");
    button.onclick=()=>open(button);
    return button;
  }
  const chatTitle=item=>item.title==="default"?"我的对话":item.title;
  function inlineRename(row,value,max,save) {
    const input=node("input",null,"nav-rename");input.value=value;input.maxLength=max;input.setAttribute("aria-label","新名称");
    const children=[...row.querySelectorAll("a,.nav-more")];
    children.forEach(child=>child.hidden=true);row.append(input);input.focus();input.select();
    let done=false;
    async function finish(keep){
      if(done)return;done=true;
      const title=input.value.trim();
      input.remove();children.forEach(child=>child.hidden=false);
      if(keep && title && title!==value){try{await save(title);}catch(error){report(error);}}
    }
    input.onblur=()=>finish(false);
    input.onkeydown=event=>{
      if(event.isComposing || event.keyCode===229)return;
      if(event.key==="Enter" || event.key==="Escape"){event.preventDefault();event.stopPropagation();finish(event.key==="Enter");}
    };
  }
  async function saveChat(item,title){
    await api("/api/session",{session:item.id,action:"rename",title});await reload();
  }
  async function moveChat(item,id){
    await api("/api/project",{session:item.id,action:"move",id});
    if(item.id===session && id!==null){
      const map=projectMap();delete map[id];localStorage.setItem("evomind-project-open",JSON.stringify(map));
    }
    await reload();
  }
  async function removeChat(item){
    if(!confirm("删除对话「"+chatTitle(item)+"」？对话会从列表移除，历史和附件保留，可在设置恢复。"))return;
    await api("/api/session",{session:item.id,action:"remove"});
    if(item.id===session && !home){
      const next=directory.find(entry=>entry.id!==session && entry.project===item.project);
      location.href=next?chatURL(next.id):item.project?projectURL(item.project):"/?new=1";
    }else await reload();
  }
  function chatMenu(anchor,item,row){
    showMenu(anchor,box=>{
      box.append(node("p",chatTitle(item),"row-menu-title"),
        menuItem("重命名",()=>{
          if(row)inlineRename(row,chatTitle(item),150,title=>saveChat(item,title));
          else {chatEdit=item;showDialog("rename-dialog","rename-value",chatTitle(item),"rename-error");}
        }),
        menuItem("移至项目",()=>showMenu(anchor,choices=>{
          choices.append(node("p","移至项目","row-menu-title"));
          for(const candidate of projects.filter(p=>p.id!==item.project)){
            choices.append(menuItem(candidate.name,()=>moveChat(item,candidate.id)));
          }
        },true),{disabled:!projects.some(p=>p.id!==item.project)}));
      if(item.project!=null)box.append(menuItem("从项目中移除",()=>moveChat(item,null)));
      box.append(menuItem("删除对话",()=>removeChat(item),{danger:true}));
    });
  }
  function projectMenu(anchor,item,row){
    const available=directory.filter(chat=>chat.project!==item.id);
    showMenu(anchor,box=>{
      box.append(node("p",item.name,"row-menu-title"),menuItem("新建项目对话",()=>{
        if(location.pathname==="/projects" && project===String(item.id)){
          if(narrow.matches)setCollapsed(true);
          el("message").focus();
        }else location.href=projectURL(item.id,true);
      }),
      menuItem("重命名项目",()=>{
        if(row)inlineRename(row,item.name,100,async name=>{
          await api("/api/project",{session:session || "default",action:"rename",id:item.id,name});await reload();
        });
        else projectDialog(item);
      }),
      menuItem("移入已有对话",()=>{
        bringProject=item.id;
        el("bring-select").replaceChildren(...available.map(chat=>Object.assign(node("option",chatTitle(chat)),{value:chat.id})));
        el("bring-error").textContent="";el("bring-dialog").showModal();
      },{disabled:!available.length}),
      menuItem("解散项目",async()=>{
        if(!confirm("解散「"+item.name+"」？其中的对话会变为未分组，历史消息、附件和确认记忆保留，原有历史授权会撤销。"))return;
        await api("/api/project",{session:session || "default",action:"dissolve",id:item.id});
        if(home && project===String(item.id))location.href=session?chatURL(session):"/?new=1";
        else await reload();
      },{danger:true}));
    });
  }
  function chatRow(item){
    const row=node("div",null,"nav-chat"), link=node("a",chatTitle(item),"nav-chat-link");
    link.href=chatURL(item.id);link.title=chatTitle(item);
    if(!home && item.id===session)link.setAttribute("aria-current","page");
    row.append(link,trigger("对话操作",anchor=>chatMenu(anchor,item,row)));
    return row;
  }
  function projectMap(){
    try{return JSON.parse(localStorage.getItem("evomind-project-open")) || {};}catch{return {};}
  }
  function renderProjects(){
    const map=projectMap(),rows=[];
    for(const item of projects){
      const open=map[item.id] ?? project===String(item.id);
      const row=node("div",null,"nav-project"),toggle=node("button",null,"nav-toggle");
      toggle.type="button";toggle.append(icon("chevron"));
      toggle.setAttribute("aria-expanded",String(open));toggle.setAttribute("aria-label",(open?"折叠":"展开")+"「"+item.name+"」");
      toggle.onclick=()=>{
        const offset=scroller.scrollTop;
        localStorage.setItem("evomind-project-open",JSON.stringify({...map,[item.id]:!open}));
        renderProjects();scroller.scrollTop=offset;
        el("project-folders").querySelector('[data-project="'+item.id+'"] button').focus({preventScroll:true});
      };
      row.dataset.project=item.id;
      const link=node("a",null,"nav-project-link");link.href=projectURL(item.id);link.title=item.name;
      link.append(icon("folder"),node("span",item.name,"nav-project-name"));
      if(project===String(item.id)){
        if(home)link.setAttribute("aria-current","page");
        else link.classList.add("in-project");
      }
      row.append(toggle,link,trigger("项目操作",anchor=>projectMenu(anchor,item,row)));rows.push(row);
      if(open){
        const group=node("div",null,"nav-children");
        const members=directory.filter(chat=>chat.project===item.id);
        group.append(...(members.length?members.map(chatRow):[node("p","暂无对话","nav-empty")]));
        rows.push(group);
      }
    }
    el("project-folders").replaceChildren(...(rows.length?rows:[node("p","暂无项目","nav-empty")]));
  }
  function renderSessions(list){
    el("sessions").replaceChildren(...(list.length?list.map(chatRow):[node("p","暂无对话","nav-empty")]));
  }
  async function search(){
    const serial=++searchSequence,q=el("session-search").value.trim();
    el("session-label").textContent=q?"搜索结果":"最近对话";
    const matches=q?await api("/api/sessions?"+new URLSearchParams({q})):directory.filter(item=>item.project==null);
    if(serial===searchSequence)renderSessions(matches);
  }
  el("session-search").oninput=()=>search().catch(report);
  scroller.addEventListener("scroll",()=>sessionStorage.setItem("evomind-sidebar-scroll",String(scroller.scrollTop)));
  function update(state,{active, projectHome=false, projectId=""}={}){
    if(menuAnchor && !menuAnchor.isConnected)closeMenu();
    directory=state.directory;projects=state.projects;
    session=active ?? state.session;
    home=projectHome;
    project=String(projectId || directory.find(item=>item.id===session)?.project || "");
    const next=new URLSearchParams();
    if(session)next.set("session",session);
    if(project)next.set("project",project);
    if(home)next.set("view","project");
    const chatHome=home && project?projectURL(project):session?chatURL(session):"/";
    for(const link of document.querySelectorAll("[data-destination]")){
      const target=link.dataset.destination;
      link.href=target==="/"?chatHome:target+(next.size?"?"+next:"");
      if(target===(location.pathname==="/projects"?"/":location.pathname))link.setAttribute("aria-current","page");
    }
    for(const back of document.querySelectorAll("#back"))back.href=chatHome;
    const privacy=el("privacy");if(privacy)privacy.href="/settings?"+next;
    const offset=Math.max(scroller.scrollTop,Number(sessionStorage.getItem("evomind-sidebar-scroll")) || 0);
    renderProjects();search().then(()=>{scroller.scrollTop=offset;}).catch(report);
  }
  async function load(){
    const params=new URLSearchParams(location.search);
    const state=await api("/api/navigation?"+params);
    const projectHome=params.get("view")==="project";
    update(state,{projectHome,projectId:projectHome?params.get("project"):""});
    return state;
  }
  async function reload(){
    closeMenu();
    if(refreshPage)await refreshPage();
    else await load();
  }
  function showDialog(id,input,value,error){
    el(input).value=value;el(error).textContent="";el(id).showModal();el(input).focus();
  }
  function projectDialog(item=null){
    projectEdit=item;
    el("project-form-title").textContent=item?"重命名项目":"新建项目";
    el("project-submit").textContent=item?"保存名称":"创建项目";
    showDialog("projects-dialog","project-name",item?.name || "","project-error");
  }
  function form(id,error,submit){
    el(id).onsubmit=async event=>{
      event.preventDefault();
      const button=event.currentTarget.querySelector("[type=submit]");button.disabled=true;
      try{await submit();}catch(err){el(error).textContent=err.message;}finally{button.disabled=false;}
    };
  }
  for(const button of document.querySelectorAll("[data-close-dialog]"))button.onclick=()=>button.closest("dialog").close();
  form("project-create","project-error",async()=>{
    const saved=await api("/api/project",{session:session || "default",action:projectEdit?"rename":"create",
      id:projectEdit?.id,name:el("project-name").value});
    if(projectEdit){el("projects-dialog").close();await reload();}
    else location.href=projectURL(saved.id,true);
  });
  form("rename-form","rename-error",async()=>{await saveChat(chatEdit,el("rename-value").value.trim());el("rename-dialog").close();});
  form("bring-form","bring-error",async()=>{await moveChat({id:el("bring-select").value},bringProject);el("bring-dialog").close();});
  el("manage-project").onclick=()=>projectDialog();
  el("new").onclick=()=>{location.href="/?new=1";};
  return {load,update,chatRow,projectMenu,chatMenu,onChange:callback=>{refreshPage=callback;}};
})();
