// All model messages are local fixtures. Browser, HTTP requests, database and file edits are real.
const assert=require("node:assert/strict");
const crypto=require("node:crypto");
const fs=require("node:fs");
const os=require("node:os");
const path=require("node:path");
const {spawn,execFileSync}=require("node:child_process");
const {once}=require("node:events");
const {chromium}=require("playwright");

const py=process.env.EVOMIND_PYTHON || (process.platform==="win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python");
const dir=fs.mkdtempSync(path.join(os.tmpdir(),"evomind-v1-"));
const sqlite=path.join(dir,"demo.db"), work=path.join(dir,"work"), skill=path.join(dir,"color-check");
const replay=path.join(dir,"replay.json"), args=["-B","-X","utf8","-m","evomind","--db",sqlite,"--session","demo"];
fs.mkdirSync(work);fs.mkdirSync(path.join(skill,"references"),{recursive:true});
fs.writeFileSync(path.join(skill,"SKILL.md"),"---\nname: color-check\ndescription: 继续任务时核对配色与清单\n---\n按清单检查文件和颜色。\n");
fs.writeFileSync(path.join(skill,"references","list.md"),"先看当前值，再做精确替换。");
const original="tone = old\n", file=path.join(work,"draft.txt");
fs.writeFileSync(file,original);
const digest=crypto.createHash("sha256").update(original).digest("hex");
const cli=(...tail)=>execFileSync(py,[...args,...tail],{encoding:"utf8",windowsHide:true});
cli("remember","配色","天青","--type","preference");
const answer=content=>({choices:[{finish_reason:"stop",message:{role:"assistant",content}}]});
const call=(name,params)=>({choices:[{finish_reason:"tool_calls",message:{role:"assistant",tool_calls:[
  {type:"function",id:name,function:{name,arguments:JSON.stringify(params)}}]}}]});
fs.writeFileSync(replay,JSON.stringify([
  answer("使用天青。\n[[memory:1,99999]]\n@wm:N"),
  call("read_context",{source:"2"}),call("read_skill",{skill:"1"}),
  call("read_skill_resource",{skill:"1",path:"references/list.md"}),
  call("read_file",{path:"draft.txt"}),
  call("edit_file",{path:"draft.txt",old:"old",new:"sky",sha256:digest}),
  // Task resume has citations but does not request an extraction signal.
  answer("已按天青方案调整 draft.txt，文件内容已核对。\n[[memory:1]]")
]));

async function main(){
  const child=spawn(py,[...args,"web","--port","0","--replay",replay,"--work-root",work],
    {windowsHide:true,stdio:["ignore","pipe","inherit"]});
  let browser;
  try{
    const base=(await once(child.stdout,"data"))[0].toString().match(/http:\/\/\S+/)[0].replace(/\/$/,"");
    browser=await chromium.launch({channel:process.env.EVOMIND_BROWSER || "chrome",headless:true});
    const page=await browser.newPage({viewport:{width:1400,height:900},locale:"zh-CN"});
    page.setDefaultTimeout(8000);
    const errors=[];page.on("pageerror",err=>errors.push(err.message));
    const button=name=>page.getByRole("button",{name,exact:true});
    const shot=name=>page.screenshot({path:path.join(dir,name+".png")});
    const send=async text=>{
      await page.locator("#message").fill(text);
      const [res]=await Promise.all([page.waitForResponse(r=>r.url()===base+"/api/turn"),
        page.locator("#send").click()]);
      assert.equal(res.status(),200);
      await page.locator("#send:enabled").waitFor();
    };
    await page.goto(base+"/?session=demo");
    await page.locator("#mode").filter({hasText:"离线回放"}).waitFor();
    await send("配色方案只能调整 draft.txt");
    const citation=page.locator(".answer-memories").first();
    await citation.locator("summary").click();
    await citation.getByRole("button",{name:"需复核"}).click();
    await citation.getByText("已记录反馈").waitFor();
    await page.getByRole("link",{name:"保存检查点"}).click();
    await button("授权已有回合").click();
    await button("撤销授权").waitFor();
    const form=page.locator("#content form").filter({hasText:"来源回合号"});
    await form.getByLabel("任务目标").fill("统一文档配色");
    await form.getByLabel("约束原话",{exact:false}).fill("只能调整 draft.txt");
    await form.getByLabel("已完成").fill("确认配色");
    await form.getByLabel("下一步").fill("按照清单核对文件并精确编辑");
    await form.getByRole("button",{name:"保存任务检查点"}).click();
    await page.getByRole("link",{name:"在本会话继续"}).waitFor();
    await shot("checkpoint");
    await page.goto(base+"/skills?session=demo");
    await page.getByLabel("选择技能目录").setInputFiles(skill);
    await button("校验并预览").click();
    await button("保存待审核候选").click();
    await button("已审核，启用试用").click();
    await button("停用").waitFor();
    await page.locator("summary").filter({hasText:"references/list.md"}).click();
    await page.getByText("先看当前值，再做精确替换。",{exact:true}).waitFor();
    await shot("skill-package");
    await page.goto(base+"/settings?session=demo");
    await page.getByRole("link",{name:"在本会话继续"}).click();
    await page.locator("#mode").filter({hasText:"离线回放"}).waitFor();
    assert.equal(await page.locator("#message").inputValue(),"继续任务 #2");
    await page.locator("#composer-options summary").click();
    await page.getByLabel("本轮工具").selectOption("work");
    await send("继续任务 #2");
    assert.equal(await page.getByLabel("本轮工具").inputValue(),"");
    const last=page.locator("article.reply").last();
    await last.getByText("写入 1 次 · 隔离单测 未验证").waitFor();
    assert.equal(fs.readFileSync(file,"utf8"),"tone = sky\n");
    await last.getByText(/执行记录 · 5 项/).click();
    await last.locator(".answer-memories summary").click();
    await last.getByRole("link",{name:"配色 #1"}).waitFor();
    await page.waitForFunction(()=>document.querySelector("article.reply:last-child .memory-votes")
      .getBoundingClientRect().bottom<=document.querySelector("#scroll").getBoundingClientRect().bottom);
    await shot("integrated");
    await page.reload();
    await last.getByText("已读取技能 · v1").waitFor();
    assert.equal(await page.locator("#message").inputValue(),"");
    await page.setViewportSize({width:390,height:844});
    await last.locator(".answer-memories summary").click();
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    await shot("integrated-narrow");
    const data=await (await page.request.get(base+"/api/chat?session=demo")).json();
    assert.equal(data.items.at(-1).context.task_checkpoint.status,"used");
    assert.equal(data.items.at(-1).memories[0].cited,true);
    assert.equal(data.items.at(-1).extraction,null);
    assert.equal(data.items.at(-1).context.used_skills[0].version,1);
    assert.equal(data.items.at(-1).calls.some(x=>x.error),false);
    // Pull the cited answers into a cached older page, then invalidate them externally.
    const pages=path.join(dir,"pages.json");
    fs.writeFileSync(pages,JSON.stringify(Array.from({length:40},()=>answer("page"))));
    execFileSync(py,[...args,"chat","--replay",pages],{input:"page\n".repeat(40)+"/exit\n",
      stdio:["pipe","pipe","pipe"],windowsHide:true});
    await page.reload();
    await page.locator("#older").click();
    await page.locator(".answer-memories").first().getByText(/引用了 1 条记忆/).waitFor();
    const disabled=await page.request.post(base+"/api/memory/change",{
      headers:{Origin:base},data:{session:"demo",action:"disable",topic:"配色",version:1}});
    assert.equal(disabled.status(),200);
    await page.evaluate(()=>window.dispatchEvent(new Event("focus")));
    await page.locator(".answer-memories").first().waitFor({state:"detached"});
    assert.equal(await page.locator(".memory-votes").count(),0);
    assert.deepEqual(errors,[]);
    console.log("Verified checkpoint, directory preview, feedback, skill resources, scoped edit, citations and reload. Screenshots:",dir);
  }finally{
    if(browser)await browser.close();
    child.kill();
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
