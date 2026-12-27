// Browser acceptance against an isolated SQLite workspace and synthetic model replies.
// Set NODE_PATH to an installation of playwright, and run with the project Python available.
const os = require("node:os");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {spawn,execFileSync} = require("node:child_process");
const {once} = require("node:events");
const {chromium} = require("playwright");

const folder = fs.mkdtempSync(path.join(os.tmpdir(),"product-check-"));
const py = process.env.EVOMIND_PYTHON || (process.platform==="win32"?".venv/Scripts/python.exe":".venv/bin/python");
const question = "我们选 SQLite，因为只有一人维护。请展示技术笔记示例。";
const note = "请记住，我的长期目标是研究索引。";
const rich = "## SQLite 技术笔记\n一个文件就能保存项目数据。\n\n| 决定 | 理由 |\n|---|---|\n| 使用 SQLite | 一人维护 |\n\n1. 保存决定\n2. 核对来源\n\n```python\nprint('SQLite')\n```\n\n样本均值为 $\\bar{x}$。\n\n"+
  "补充维护步骤。".repeat(35);
const final = content=>({choices:[{finish_reason:"stop",message:{role:"assistant",content}}]});
const call = (name,args)=>({choices:[{finish_reason:"tool_calls",message:{role:"assistant",tool_calls:[{
  type:"function",id:crypto.randomUUID(),function:{name,arguments:JSON.stringify(args)}
}]}}]});
const recover = ()=>[call("search_history",{query:"SQLite"}),call("read_context",{source:"1"}),final("当时只有一人维护，选择了 SQLite。下一步先做历史搜索。")];
const fixture=[final(rich),final("下一步先做历史搜索。"),final("可以在记忆中心审核。\n@wm:M"),
  final(JSON.stringify({candidates:[{type:"plan",topic:"长期目标",value:"研究索引",quote:note}]})),
  final("目前确认的目标是研究历史搜索。\n[[memory:6,9999]]\n@wm:N"),...recover(),call("read_skill",{skill:"1"}),...recover(),
  call("read_skill",{skill:"1"}),...recover()];
const replay=path.join(folder,"replay.json");
fs.writeFileSync(replay,JSON.stringify(fixture));
const db=path.join(folder,"workspace.db");

// A synthetic provider exercises the same stream parser and browser polling as DeepSeek.
const streamProvider=`
import json
import time
from evomind.__main__ import main
from evomind.llm import deepseek_client
from evomind.llm.deepseek_transport import collect_stream

def post(key, body, *, on_token):
    assert key == "synthetic-browser-key" and json.loads(body)["stream"]
    def events():
        first = {"choices":[{"delta":{"content":"第一段流式文本"}}]}
        yield ("data: "+json.dumps(first)+"\\n").encode()
        time.sleep(1.5)
        tagged = "@wm:" in json.loads(body)["messages"][0]["content"]
        for chunk in (["，模型回执已完成。\\n@","w","m:"] if tagged else ["，仅本轮"]):
            yield ("data: "+json.dumps({"choices":[{"delta":{"content":chunk}}]})+"\\n").encode()
        last = {"choices":[{"delta":{"content":"N" if tagged else "。"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":20,"completion_tokens":8}}
        yield ("data: "+json.dumps(last)+"\\n").encode()
        yield b"data: [DONE]"
    return collect_stream(events(), on_token)

deepseek_client.post_chat = post
raise SystemExit(main())
`;

async function main(){
  let child,browser;
  const start=async(withReplay=true)=>{
    child=spawn(py,["-X","utf8","-m","evomind","--db",db,"--session","项目笔记","web","--port","0",...(withReplay?["--replay",replay]:[])],{windowsHide:true,stdio:["ignore","pipe","inherit"]});
    return (await once(child.stdout,"data"))[0].toString().match(/http:\/\/\S+/)[0].replace(/\/$/,"");
  };
  try{
    const base=await start();browser=await chromium.launch({channel:process.env.EVOMIND_BROWSER || "chrome",headless:true});
    const page=await browser.newPage({viewport:{width:1440,height:900},locale:"zh-CN"});
    page.setDefaultTimeout(6000);
    const errors=[];page.on("pageerror",e=>errors.push(e.message));
    const btn=(name)=>page.getByRole("button",{name,exact:true});
    const shot=(name)=>page.screenshot({path:path.join(folder,name+".png")});
    const send=async(text)=>{
      await page.locator("#message").fill(text);
      const [res]=await Promise.all([page.waitForResponse(r=>new URL(r.url()).pathname==="/api/turn"),btn("发送 ↑").click()]);
      assert.equal(res.status(),200);await page.locator("#send:enabled").waitFor();
      assert.equal(await page.locator("#notice").innerText(),"");
    };
    const newChat=async()=>{await page.locator("#new").click();await page.locator("#title").filter({hasText:"新对话"}).waitFor();};
    const nav=name=>page.locator("aside").getByRole("link",{name,exact:true}).click();
    const menu=name=>page.getByRole("menuitem",{name,exact:true});
    const privacySource=page.locator("#content article").filter({has:page.getByText("项目笔记",{exact:true})});
    const expectPost=async(path,action,click)=>{
      const [response]=await Promise.all([page.waitForResponse(r=>new URL(r.url()).pathname===path &&
        r.request().method()==="POST" && r.request().postDataJSON()?.action===action),click()]);
      assert.equal(response.status(),200);
    };
    const inspector=page.locator("#inspection");
    const inspectSection=title=>inspector.locator("section").filter({has:page.getByRole("heading",{name:title,exact:true})});
    await page.goto(base);await page.locator("#mode").filter({hasText:"离线回放"}).waitFor();
    await btn("折叠侧栏").click();await page.reload();await btn("展开侧栏").click();
    assert.equal(await btn("折叠侧栏").getAttribute("aria-expanded"),"true");
    await send(question);await page.locator(".markdown table").waitFor();await page.locator(".markdown math").waitFor();await page.locator("pre code .hljs-built_in").waitFor();await shot("chat");
    await send("下周先做历史搜索。");await nav("设置");await page.getByText(/长期记忆已内置/).waitFor();
    assert.equal(await page.locator("#setting").count(),0);
    await page.locator("#back").click();await send(note);await nav("记忆中心");await page.locator("#reviews").getByRole("button",{name:"确认",exact:true}).click();await page.locator("#memories article").first().waitFor();
    page.once("dialog",d=>d.accept("研究历史搜索"));await page.locator("#memories").getByRole("button",{name:"纠正"}).click();await page.locator("#memories").getByText("研究历史搜索",{exact:true}).waitFor();
    assert.deepEqual(await page.locator("aside [data-destination]").allTextContents(),["对话","记忆中心","技能库","设置"]);
    assert.equal(await page.locator("#memory-tabs button").count(),3);
    assert.equal(await page.locator("#short").count(),0);
    await shot("memory");
    const graph = page.getByRole("dialog",{name:/记忆演化关系图/});
    const timelineReads = [];
    page.on("request",request=>{
      const url=new URL(request.url());
      if(url.pathname==="/api/memory" && url.searchParams.has("timeline"))timelineReads.push(url);
    });
    await page.getByText("演化时间线",{exact:true}).click();
    await page.locator("#memories ol").getByText("纠正旧值").waitFor();
    await btn("演化关系图").click();
    await graph.locator(".evo-detail").getByText(/研究历史搜索/).waitFor();
    assert.equal(await graph.locator(".evo-version").count(),2);
    assert.equal(await graph.locator(".evo-edge").innerText(),"纠正");
    await graph.getByRole("button",{name:"上一个事件"}).click();
    await graph.locator("blockquote").filter({hasText:note}).waitFor();
    await page.keyboard.press("Escape");
    await graph.waitFor({state:"hidden"});
    assert.equal(timelineReads.length,1);
    await Promise.all([page.waitForURL(u=>u.pathname==="/settings"),page.locator("#privacy").click()]);
    await expectPost("/api/history/access","grant",()=>privacySource.getByRole("button",{name:"授权已有回合",exact:true}).click());
    await privacySource.getByRole("button",{name:"撤销授权",exact:true}).waitFor();
    await page.locator("#back").click();
    await btn("记忆观察").click();
    const saved=inspectSection("当前会话的短期上下文");
    await saved.getByText(/展开问答/).first().click();await saved.getByText(question,{exact:true}).waitFor();
    await page.locator("#close-inspect").click();
    await newChat();await send("我的长期目标是什么？");await send("恢复项目，说明决定与下一步");
    assert.equal(await page.getByText(/本轮记忆提取失败/).count(),0);
    const citation=page.locator("article.reply").first().locator(".answer-memories");
    await citation.locator("summary").filter({hasText:"引用了 1 条记忆"}).click();
    assert.equal(await citation.locator("a").count(),1);
    await citation.getByText("研究历史搜索",{exact:true}).waitFor();
    await citation.getByRole("button",{name:"有帮助"}).click();
    await citation.getByText("已记录反馈",{exact:true}).waitFor();
    assert.doesNotMatch(await page.locator("#items").innerText(),/\[\[memory:|#9999/);
    await shot("answer-citations");
    await citation.getByRole("link",{name:"长期目标 #6"}).click();
    await page.locator("article.linked-version details[open]").getByText(/用户在记忆中心纠正/).waitFor();
    await page.locator("article.linked-version").getByText(/声明引用 1 次 · 有帮助 1 次/).waitFor();
    await page.goBack();await page.reload();
    await citation.locator("summary").filter({hasText:"引用了 1 条记忆"}).waitFor();
    await page.locator("article.reply").last().locator(".answer-memories summary").filter({hasText:"已提供 1 条记忆"}).waitFor();
    await btn("记忆观察").click();
    const sent=inspectSection("本轮实际入模的近期问答");
    await saved.getByText("我的长期目标是什么？",{exact:true}).waitFor();
    await sent.getByText("我的长期目标是什么？",{exact:true}).waitFor();
    assert.equal(await saved.getByText(question,{exact:true}).count(),0);
    await shot("memory-inspector");
    await btn("检索过程").click();
    await inspector.getByText("检索命中",{exact:true}).waitFor();
    assert.match(await inspector.innerText(),/检索对话历史/);
    const record=page.locator("article.reply").last().getByText("执行记录 · 2 项",{exact:true});
    await record.click();await page.locator("article.reply").last().getByText(/检索对话历史 · 已返回/).waitFor();
    await shot("memory-retrieval");
    await btn("来源依据").click();await inspector.getByRole("link",{name:/查看原始回合 #1/}).waitFor();
    await btn("记忆概览").click();
    assert.match(await inspectSection("本轮发送的历史证据").innerText(),/只有一人维护/);
    await page.locator("article.reply").first().getByRole("button",{name:"查看记忆使用"}).click();
    await sent.getByText("本轮未发送近期问答。",{exact:true}).waitFor();
    await page.locator("#inspect-turn").selectOption("");
    await sent.getByText("我的长期目标是什么？",{exact:true}).waitFor();
    await page.locator("#sessions").getByRole("link",{name:"项目笔记",exact:true}).click();
    await saved.getByText(/展开问答/).first().waitFor();
    assert.equal(await inspector.getByText("我的长期目标是什么？",{exact:true}).count(),0);
    await page.goBack();await sent.getByText("我的长期目标是什么？",{exact:true}).waitFor();
    await page.locator("#close-inspect").click();
    const reply=page.locator("article.reply").last();await reply.getByRole("link",{name:"原话 #1",exact:true}).click();await page.locator("#original-rows").getByText("用户原话 · "+question,{exact:true}).waitFor();await page.goBack();
    await page.locator("article.reply").last().getByText("提取方法").click();await btn("从工具轨迹提取").click();await btn("确认并跨会话启用").click();await btn("停用").waitFor();
    await page.locator("#back").click();await newChat();await send("恢复项目，沿用已确认的方法");
    await page.getByRole("link",{name:"已读取技能 · v1"}).click();
    await page.getByLabel("反馈或修改建议").fill("保留逐项来源。");await btn("保存使用反馈").click();
    await btn("根据这条反馈修订").click();
    const steps=page.getByLabel("步骤",{exact:true});await steps.fill(await steps.inputValue()+"\n给每项决定附上来源。");
    await btn("编辑方法").click();
    await page.getByText("日常任务仍使用 v1。").waitFor();
    await btn("确认并跨会话启用").click();
    await page.locator(".skill-status").filter({hasText:"已启用 · v2"}).waitFor();
    await page.getByText("版本历史 · 2").click();await page.getByText(/修订依据 · 回合 #.*保留逐项来源/).waitFor();await shot("skills");
    await page.locator("#back").click();await newChat();await send("恢复项目，逐项列出来源");await page.getByRole("link",{name:"已读取技能 · v2"}).waitFor();
    const retired=await page.request.get(base+"/tasks?session=demo");
    assert.equal(retired.status(),404);
    assert.equal(new URL(retired.url()).pathname,"/tasks");
    assert.equal((await retired.json()).error,"找不到此页面。");
    assert.equal(new URL(retired.url()).searchParams.get("session"),"demo");
    await nav("设置");await page.getByText(/长期记忆已内置/).waitFor();
    await page.getByText(/已授权至 #/).first().waitFor();
    await shot("settings");await page.locator("#back").click();await btn("当前对话操作").click();await menu("重命名").click();await page.getByLabel("对话名称").fill("我的项目");await btn("保存名称").click();await page.locator("#title").filter({hasText:"我的项目"}).waitFor();
    await page.locator("#session-search").fill("SQLite");await page.locator("#sessions").getByText("项目笔记").click();await page.locator(".markdown table").waitFor();
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await page.reload();await page.locator(".markdown table").waitFor();
    await nav("设置");await expectPost("/api/history/access","revoke",()=>privacySource.getByRole("button",{name:"撤销授权",exact:true}).click());
    await privacySource.getByRole("button",{name:"授权已有回合",exact:true}).waitFor();
    fs.writeFileSync(replay,JSON.stringify([final("项目对话已启动。")]));
    const closed=once(child,"exit");child.kill();await closed;const restart=await start();await page.goto(restart);await page.locator(".markdown table").waitFor();
    await btn("新建项目").click();await page.locator("#project-name").fill("SQLite 学习计划");await btn("创建项目").click();
    await page.locator("#start-title").filter({hasText:"SQLite 学习计划"}).waitFor();
    await page.locator("#start-composer #message").waitFor();
    for(const dimensions of [{width:1280,height:800},{width:1440,height:900},{width:1920,height:1080}]){
      await page.setViewportSize(dimensions);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
      await page.locator("#start-composer #message").waitFor();
      await shot("project-"+dimensions.width);
    }
    await page.setViewportSize({width:1440,height:900});
    await btn("当前项目操作").click();
    assert.deepEqual(await page.getByRole("menuitem").allTextContents(),["新建项目对话","重命名项目","移入已有对话","解散项目"]);
    await shot("project-menu");await page.keyboard.press("Escape");
    assert.equal(await page.getByRole("menu").count(),0);
    const projectId=new URL(page.url()).searchParams.get("project");
    await nav("记忆中心");await page.locator("#memory-tabs button").last().waitFor();
    await page.locator("#back").click();await page.locator("#start-composer #message").waitFor();
    assert.equal(new URL(page.url()).searchParams.get("project"),projectId);
    await send("在项目中直接整理 SQLite 记录");
    const createdId=new URL(page.url()).searchParams.get("session");
    const state=await (await page.request.get(restart+"/api/navigation")).json();
    assert.equal(String(state.directory.find(row=>row.id===createdId).project),projectId);
    await page.locator("#breadcrumb").getByRole("link",{name:"SQLite 学习计划"}).click();
    await btn("当前项目操作").click();await menu("移入已有对话").click();
    await page.locator("#bring-select").selectOption({label:"项目笔记"});await btn("移入此项目").click();
    await page.locator("#project-chats").getByRole("link",{name:"项目笔记",exact:true}).waitFor();
    await shot("project");await page.locator("#project-chats").getByRole("link",{name:"项目笔记",exact:true}).click();
    await page.locator(".markdown table").waitFor();
    await nav("记忆中心");
    await page.getByRole("button",{name:/历史记录/}).click();
    await page.getByText("用户原话 · "+question,{exact:true}).waitFor();
    await page.locator("#back").click();
    assert.equal(new URL(page.url()).searchParams.get("session"),"项目笔记");
    const firstProject=page.locator(".nav-project").filter({has:page.getByRole("link",{name:"SQLite 学习计划",exact:true})});
    await firstProject.getByRole("button",{name:"项目操作"}).click();await menu("重命名项目").click();
    await page.getByLabel("新名称").fill("SQLite 工作区");await page.getByLabel("新名称").press("Enter");
    await page.locator("#breadcrumb").getByRole("link",{name:"SQLite 工作区"}).waitFor();
    await btn("当前对话操作").click();await shot("chat-menu");
    await page.locator("#title").click();assert.equal(await page.getByRole("menu").count(),0);
    await btn("新建项目").click();await page.locator("#project-name").fill("归档区");await btn("创建项目").click();
    await page.locator("#start-title").filter({hasText:"归档区"}).waitFor();
    const archived=new URL(page.url()).searchParams.get("project");
    await page.goto(restart+"/?"+new URLSearchParams({session:"项目笔记"}));await page.locator(".markdown table").waitFor();
    await btn("当前对话操作").click();await menu("移至项目").click();await menu("归档区").click();
    await page.locator("#breadcrumb").getByRole("link",{name:"归档区"}).waitFor();
    const moved=await (await page.request.get(restart+"/api/navigation")).json();
    assert.equal(String(moved.directory.find(row=>row.id==="项目笔记").project),archived);
    await btn("当前对话操作").click();await menu("从项目中移除").click();
    await page.locator("#breadcrumb").waitFor({state:"hidden"});
    await btn("当前对话操作").click();page.once("dialog",d=>d.accept());
    await expectPost("/api/session","remove",()=>menu("删除对话").click());
    await page.waitForURL(u=>u.searchParams.get("session")!=="项目笔记" && u.pathname==="/");
    await nav("设置");await btn("恢复 项目笔记").click();await btn("恢复 项目笔记").waitFor({state:"detached"});
    await page.goto(restart+"/projects?"+new URLSearchParams({project:archived}));
    await btn("当前项目操作").click();page.once("dialog",d=>d.accept());await menu("解散项目").click();
    await page.waitForURL(u=>u.pathname==="/");
    const phone=await browser.newPage({viewport:{width:390,height:780},isMobile:true,hasTouch:true,locale:"zh-CN"});
    phone.on("pageerror",e=>errors.push(e.message));await phone.goto(restart);
    await phone.getByRole("button",{name:"展开侧栏",exact:true}).tap();
    const mobileProject=phone.locator(".nav-project").filter({has:phone.getByRole("link",{name:"SQLite 工作区",exact:true})});
    await mobileProject.getByRole("link",{name:"SQLite 工作区",exact:true}).tap();
    await phone.locator("#start-title").filter({hasText:"SQLite 工作区"}).waitFor();
    assert.equal(await phone.locator("#scroll").evaluate(e=>e.scrollTop),0);
    assert.equal(await phone.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await phone.screenshot({path:path.join(folder,"narrow-project.png")});
    await phone.getByRole("button",{name:"展开侧栏",exact:true}).tap();
    await phone.getByRole("navigation",{name:"工作区"}).getByRole("link",{name:"记忆中心"}).tap();
    await phone.locator("#memory-tabs button").last().waitFor();
    assert.equal(await phone.locator("#memory-tabs button").count(),3);
    assert.equal(await phone.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),true);
    await phone.screenshot({path:path.join(folder,"narrow-memory.png")});
    if(process.env.EVOMIND_CHECK_MEDIA==="1"){
      execFileSync(py,["-X","utf8","tests/test_media.py",folder],{windowsHide:true});
      const localClosed=once(child,"exit");child.kill();await localClosed;
      const mediaBase=await start(false);await page.goto(mediaBase);
      const chosen=["橙色方块.png","本机录音.wav","方块短片.mp4"].map(name=>path.join(folder,name));
      await page.locator("#attach").setInputFiles(chosen);
      await page.locator("#draft-media video").waitFor();await page.locator("#draft-media audio").waitFor();
      await page.locator("#draft-media .media-tile").first().getByRole("button",{name:"移除"}).click();
      await page.locator("#attach").setInputFiles(chosen[0]);await page.locator("#draft-media img").waitFor();
      await shot("media-compose");await send("本机合成媒体");
      await page.locator("#items video").waitFor();
      await page.waitForFunction(()=>document.querySelector("#items video").readyState>=1 && document.querySelector("#items audio").readyState>=1);
      await page.waitForFunction(()=>document.querySelector("#items img").naturalWidth>0);
      await nav("记忆中心");await page.getByRole("button",{name:/会话附件.*3/}).click();
      await page.getByLabel("搜索文件名、描述或转录").fill("橙色");
      await page.getByRole("button",{name:"编辑描述"}).waitFor();
      page.once("dialog",d=>d.accept("橙色矩形与绿色背景"));
      await btn("编辑描述").click();await page.getByText("橙色矩形与绿色背景",{exact:true}).waitFor();
      await page.getByLabel("搜索文件名、描述或转录").fill("橙色 绿色");
      await page.getByLabel("媒体类型").selectOption("video");
      await page.getByText("没有匹配的资料。").waitFor();
      await page.getByLabel("媒体类型").selectOption("image");
      await page.getByLabel("所属项目").selectOption({label:"SQLite 工作区"});
      await page.getByText("没有匹配的资料。").waitFor();
      await page.getByLabel("所属项目").selectOption({label:"未分组"});
      await page.getByText("橙色矩形与绿色背景",{exact:true}).waitFor();await shot("media-library");
      await page.locator("#back").click();
      const mediaClosed=once(child,"exit");child.kill();await mediaClosed;
      const verifyBase=await start(false);await page.goto(verifyBase);
      await page.locator("#items video").waitFor();await page.waitForFunction(()=>document.querySelector("#items video").readyState>=1);
      const assets=(await (await page.request.get(verifyBase+"/api/media")).json()).items;
      const image=assets.find(row=>row.name==="橙色方块.png"), video=assets.find(row=>row.name==="方块短片.mp4");
      await nav("设置");
      const sourceGrant=page.locator("#content article").filter({has:page.getByText("项目笔记",{exact:true})});
      await sourceGrant.getByRole("button",{name:"授权已有回合",exact:true}).click();
      await sourceGrant.getByRole("button",{name:"撤销授权",exact:true}).waitFor();
      const priorSkills=await (await page.request.get(verifyBase+"/api/skills")).json();
      const nextSkill=String(Math.max(...priorSkills.map(row=>row.id))+1);
      fs.writeFileSync(replay,JSON.stringify([
        call("search_media",{query:"橙色 绿色",kind:"image"}),call("read_media",{attachment:image.id,query:"绿色"}),
        final("图片描述记录了绿色背景，来源 #"+image.source+"。"),
        call("read_skill",{skill:nextSkill}),call("search_media",{query:"方块 短片",kind:"video"}),call("read_media",{attachment:video.id}),
        final("已定位方块短片，来源 #"+video.source+"。"),
      ]));
      const identityClosed=once(child,"exit");child.kill();await identityClosed;
      const recallBase=await start();await page.goto(recallBase);
      await newChat();await send("找截图，之前那张绿色背景和橙色图形的");
      await page.locator("article.reply").last().getByRole("link",{name:"提取方法"}).click();
      await btn("从工具轨迹提取").click();
      const mediaSkill=page.locator(".panel").filter({has:page.getByRole("heading",{name:"查找并核对历史附件",exact:true})});
      await mediaSkill.getByRole("button",{name:"确认并跨会话启用"}).click();
      await mediaSkill.getByRole("button",{name:"停用"}).waitFor();
      await page.locator("#back").click();await newChat();await send("帮我找视频，方块那段短片");
      await page.getByRole("link",{name:"已读取技能 · v1"}).waitFor();
      await btn("记忆观察").click();
      await btn("检索过程").click();
      await page.locator("#inspection").getByRole("link",{name:/命中附件 方块短片/}).waitFor();
      await shot("media-skill-reuse");
      await nav("记忆中心");await page.getByRole("button",{name:/会话附件.*3/}).click();
      await page.getByLabel("搜索文件名、描述或转录").fill("橙色");
      page.once("dialog",d=>d.accept());await btn("删除附件").click();await page.getByText("已删除附件。").waitFor();
      await page.getByRole("button",{name:/会话附件.*2/}).waitFor();
    }
    const finished=once(child,"exit");child.kill();await finished;
    child=spawn(py,["-X","utf8","-c",streamProvider,"--db",path.join(folder,"stream.db"),
      "web","--deepseek","--budget-usd","1","--max-requests","50","--port","0"],{windowsHide:true,stdio:["ignore","pipe","inherit"],
      env:{...process.env,DEEPSEEK_API_KEY:"synthetic-browser-key"}});
    const streamBase=(await once(child.stdout,"data"))[0].toString().match(/http:\/\/\S+/)[0];
    await page.goto(streamBase);await page.locator("#mode").getByText("deepseek-flash",{exact:true}).waitFor();
    const streamPrompt="请检查流式输出";
    await page.locator("#message").fill(streamPrompt);await btn("发送 ↑").click();
    await page.locator("#outgoing .stream").getByText("第一段流式文本",{exact:true}).waitFor();
    await btn("停止生成").click();
    await page.locator("article.reply").last().getByText("已停止生成",{exact:true}).waitFor();
    await btn("重新编辑问题").click();assert.equal(await page.locator("#message").inputValue(),streamPrompt);
    await send("请确认下一次请求能够结束");
    await page.getByText("第一段流式文本，模型回执已完成。",{exact:true}).waitFor();
    assert.doesNotMatch(await page.locator("#items").innerText(),/@wm:/);
    await page.locator("#message").fill("仅这次不用长期记忆");
    await page.locator("#composer-options summary").click();
    await btn("仅用当前对话发送").waitFor();
    await shot("private-turn");
    const [privateTurn]=await Promise.all([page.waitForResponse(r=>new URL(r.url()).pathname==="/api/turn"),
      btn("仅用当前对话发送").click()]);
    assert.equal(privateTurn.request().postDataJSON().session_only,true);
    await page.getByText("第一段流式文本，仅本轮。",{exact:true}).waitFor();
    const streamClosed=once(child,"exit");child.kill();await streamClosed;
    const sourceRoot=path.resolve(folder,"public-source");
    fs.mkdirSync(sourceRoot);
    fs.writeFileSync(path.join(sourceRoot,"README.md"),"Adds two to a supplied value.");
    fs.writeFileSync(path.join(sourceRoot,"main.py"),"def add(value):\n    return value + 2\n");
    fs.writeFileSync(replay,JSON.stringify([
      call("list_files",{path:"."}),call("read_file",{path:"README.md"}),call("read_file",{path:"main.py"}),
      final("main.py 的 add 会加 2。"),call("read_skill",{skill:"1"}),call("read_file",{path:"main.py"}),
      final("按已确认方法核对，main.py:2 把输入加 2。"),
    ]));
    child=spawn(py,["-X","utf8","-m","evomind","--db",path.join(folder,"tools.db"),"web","--port","0",
      "--replay",replay,"--read-root",sourceRoot,"--public-web"],{windowsHide:true,stdio:["ignore","pipe","inherit"]});
    const toolBase=(await once(child.stdout,"data"))[0].toString().match(/http:\/\/\S+/)[0];
    await page.goto(toolBase);await page.locator("#mode").filter({hasText:"离线回放"}).waitFor();
    const localScope=async()=>{
      await page.locator("#composer-options summary").click();
      const scope=page.getByLabel("本轮工具");
      await scope.getByRole("option",{name:"公开网页与技术检索"}).waitFor({state:"attached"});
      await scope.selectOption("local");
    };
    await localScope();await send("请分析这个项目源码");
    await page.locator("article.reply").last().getByText("执行记录 · 3 项",{exact:true}).click();
    await page.locator("article.reply").last().getByText(/读取本机文本 · 已返回/).first().waitFor();
    await shot("source-tools");
    await page.evaluate(()=>localStorage.setItem("evomind-dev","on"));
    await send("把刚才的方法保存为技能");
    await page.getByRole("link",{name:"审核或查看技能"}).click();
    const sourceSkill=page.locator(".panel").filter({has:page.getByRole("heading",{name:"分析授权目录中的项目源码",exact:true})});
    await page.getByLabel("技能状态").selectOption("candidate");
    await page.getByLabel("名称、描述或关键词").fill("项目源码");
    await sourceSkill.getByText("查看完整步骤",{exact:true}).click();
    await sourceSkill.getByRole("button",{name:"确认并跨会话启用"}).click();
    await sourceSkill.getByRole("button",{name:"停用"}).waitFor();
    const downloadReady=page.waitForEvent("download");
    await sourceSkill.getByRole("button",{name:"导出 SKILL.md"}).click();
    const download=await downloadReady;
    assert.equal(download.suggestedFilename(),"SKILL.md");
    assert.match(fs.readFileSync(await download.path(),"utf8"),/## 执行步骤/);
    await shot("source-skill");
    await page.locator("#back").click();await newChat();await localScope();await send("用另一个任务检查项目源码");
    await page.getByRole("link",{name:"已读取技能 · v1"}).waitFor();
    await shot("source-skill-reuse");
    assert.deepEqual(errors,[]);console.log("Verified chat, projects, memory, memory inspector, skill reuse, restart and narrow viewport"+
      (process.env.EVOMIND_CHECK_MEDIA==="1"?", plus media filters, playback, restart, media skill reuse and deletion":"")+
      ", plus offline streaming and cancellation, local source tools, natural skill creation and export; screenshots:",folder);
  }finally{if(browser)await browser.close();if(child)child.kill();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
