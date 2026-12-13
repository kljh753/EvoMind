// Browser acceptance with real local HTTP/SSE and a synthetic DeepSeek stream.
const os = require("node:os");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const {spawn}=require("node:child_process");
const {once}=require("node:events");
const {chromium}=require("playwright");

const folder=fs.mkdtempSync(path.join(os.tmpdir(),"stream-check-"));
const sourceRoot=path.resolve(folder,"demo");
fs.mkdirSync(sourceRoot);
fs.writeFileSync(path.join(sourceRoot,"README.md"),"Synthetic source for stream checks.");
const py=process.env.EVOMIND_PYTHON || (process.platform==="win32" ? ".venv/Scripts/python.exe" : ".venv/bin/python");
const code=Array.from({length:160},(_,i)=>`print(${i})`).join("\n");
const rich=["##"," Streaming\n\n**加", "粗**、*italic* 和 `pri", "nt`。\n\n- ",
  "第一步\n1. next\n\n> 引用\n\n|名称|值|\n|", "---|---|\n|SQLite|1|\n\n$", "x^2$ 和 [来源](",
  "https://example.org/)\n\n```python\n",code+"\n`", "``\n\n<img src=x onerror=alert(1)> [危险](javascript:alert(1))\n\n结束🚀"];
const prose=Array.from({length:34},(_,i)=>`${i}. 并发读写与事务隔离。SQLite readers and writers should use short transactions. 👩‍💻 e\u0301`).join("\n\n");
const fixture={
  short:["简短 ","Hello🚀"],
  rich,
  long:[prose, "\n\n后续段落\n\n"+prose, "\n\n总结"],
  cancel:["**停止前保留** partial 🚀", "停止后不可保存"],
  failure:["断流前正文 🚀"],
  tools:["两次工具调用已完成。"],
  lost:["本地 POST 回执断开后仍可查到保存结果。"],
};
const provider=`
import json
import os
import sys
import time
from evomind.__main__ import main
from evomind.llm import deepseek_client
from evomind.llm.deepseek_transport import collect_stream

samples = json.loads(os.environ['EVOMIND_STREAM_FIXTURE'])

def event(delta, reason=None, *, usage=None):
    return ('data: ' + json.dumps({'choices':[{'delta': delta, 'finish_reason': reason}], 'usage':usage}) + '\\n\\n').encode()

def post(key, body, *, on_token):
    payload = json.loads(body)
    assert key == 'synthetic-browser-key' and payload['stream']
    messages = payload['messages']
    question = [m['content'] for m in messages if m['role'] == 'user'][-1]
    count = sum(m['role'] == 'tool' for m in messages)
    def events():
        if question == 'tools' and count < 2:
            yield event({'content':'临时工具前言'})
            time.sleep(.18)
            name, args = ('list_files', {'path':'.'}) if count == 0 else ('read_file', {'path':'README.md'})
            yield event({'tool_calls':[{'index':0,'id':'stream-tool-'+str(count),
                   'function':{'name':name,'arguments':json.dumps(args)}}]}, 'tool_calls',
                   usage={'prompt_tokens':40,'completion_tokens':15})
        else:
            for part in samples[question]:
                yield event({'content':part})
                time.sleep({'cancel':.95,'long':.82,'rich':.30}.get(question,.17))
            if question == 'failure':
                raise ConnectionResetError('synthetic connection loss')
            yield event({}, 'stop', usage={'prompt_tokens':40,'completion_tokens':15})
        yield b'data: [DONE]'
    return collect_stream(events(), on_token)

deepseek_client.post_chat=post
raise SystemExit(main())
`;

async function check(){
  const child=spawn(py,["-X","utf8","-c",provider,"--db",path.join(folder,"isolated.db"),"web","--deepseek",
    "--budget-usd","1","--max-requests","50","--port","0","--read-root",sourceRoot],{
    windowsHide:true,stdio:["ignore","pipe","inherit"],env:{...process.env,
      DEEPSEEK_API_KEY:"synthetic-browser-key",EVOMIND_STREAM_FIXTURE:JSON.stringify(fixture)}
  });
  let browser;
  try{
    const base=(await once(child.stdout,"data"))[0].toString().match(/http:\/\/\S+/)[0];
    browser=await chromium.launch({channel:process.env.EVOMIND_BROWSER || "chrome",headless:true});
    const page=await browser.newPage({viewport:{width:1280,height:760}});
    page.setDefaultTimeout(7000);
    const errors=[];page.on("pageerror",error=>{errors.push(error.message);console.error(error.stack);});
    const outgoing=page.locator("#outgoing .stream"), input=page.locator("#message"), send=page.locator("#send");
    const output=page.locator("#items article.reply").last();
    const capture=async name=>page.screenshot({path:path.join(folder,name+".png")});
    async function submit(text){await input.fill(text);await send.click();}
    async function finished(){await page.locator("#outgoing").waitFor({state:"hidden"});await send.waitFor();}
    async function lastSaved(){
      const response=await page.request.get(new URL("/api/chat",base).href);
      return (await response.json()).items.filter(item=>item.kind==="reply").at(-1);
    }

    await page.goto(base);await page.locator("#mode").filter({hasText:"deepseek-flash"}).waitFor();
    assert.equal(await page.evaluate(()=>previewMarkdown("## Streaming\n\n**加",new Map()).innerHTML),
      "<h2>Streaming</h2>\n<p><strong>加</strong></p>\n");
    assert.equal(await page.evaluate(()=>previewMarkdown("上一段\n\n|名称|值|\n",new Map()).textContent.trim()),"上一段");
    await submit("short");await outgoing.getByText("简短",{exact:true}).waitFor();await finished();
    assert.equal((await lastSaved()).text,fixture.short.join(""));
    await page.evaluate(()=>{
      window.firstReply=document.querySelector("#items article.reply");
      const outgoing=document.querySelector("#outgoing");
      window.markdownFrames=[];
      const observer=new MutationObserver(()=>{
        const draft=outgoing.querySelector(".stream");
        if(draft)window.markdownFrames.push({
          strong:draft.querySelector("strong")?.textContent,
          code:draft.querySelector("p code")?.textContent,
          heading:draft.querySelector("h2")?.textContent,
        });
      });
      observer.observe(outgoing,{childList:true,subtree:true,characterData:true});
    });

    await submit("rich");
    await outgoing.locator("h2").filter({hasText:"Streaming"}).waitFor();
    await outgoing.locator("em").filter({hasText:"italic"}).waitFor();
    await outgoing.locator("ul li").filter({hasText:"第一步"}).waitFor();
    await outgoing.locator("blockquote").filter({hasText:"引用"}).waitFor();
    await outgoing.locator("table td").filter({hasText:"SQLite"}).waitFor();
    await outgoing.locator("math").waitFor();
    await outgoing.getByRole("link",{name:"来源"}).waitFor();
    await outgoing.locator("pre code").filter({hasText:"print(0)"}).waitFor();
    assert.equal(await outgoing.locator("pre .hljs-built_in").count(),0);
    assert.match(await outgoing.innerText(),/加粗/);
    assert.doesNotMatch(await outgoing.innerText(),/\*\*|^##|```|\$x\^2/m);
    await capture("live-markdown");
    await finished();
    const frames=await page.evaluate(()=>window.markdownFrames);
    assert.ok(frames.some(frame=>frame.strong==="加"),JSON.stringify(frames).slice(0,2500));
    assert.ok(frames.some(frame=>frame.code==="pri"),"unclosed inline code is rendered in the draft");
    assert.equal((await lastSaved()).text,rich.join(""));
    assert.equal(await output.locator(".hljs-built_in").count(),160);
    assert.equal(await output.locator("img, [onerror], a[href^='javascript:']").count(),0);
    assert.equal(await page.evaluate(()=>window.firstReply===document.querySelector("#items article.reply")),true);

    await submit("long");
    await outgoing.getByText(/并发读写与事务隔离/).first().waitFor();
    assert.ok((await outgoing.innerText()).length<prose.length,"large burst begins with a portion of the received text");
    await page.locator("#scroll").evaluate(element=>{element.scrollTop=0;});
    const jump=page.getByRole("button",{name:"返回底部 ↓"});await jump.waitFor();
    await page.waitForFunction(()=>document.querySelector("#outgoing .stream").textContent.includes("后续段落"));
    assert.equal(await page.locator("#scroll").evaluate(e=>e.scrollTop),0);
    await jump.click();
    await finished();
    assert.ok(await page.locator("#scroll").evaluate(e=>e.scrollHeight-e.clientHeight-e.scrollTop<5));
    assert.equal((await lastSaved()).text,fixture.long.join(""));

    await page.locator("#composer-options summary").click();
    await page.getByLabel("本轮工具").selectOption("local");
    await submit("tools");await finished();
    const used=await lastSaved();
    assert.equal(used.text,fixture.tools[0]);
    assert.deepEqual(used.calls.map(call=>call.tool),["list_files","read_file"]);
    await output.getByText("执行记录 · 2 项").click();
    await output.getByText(/读取本机文本 · 已返回/).waitFor();

    await submit("cancel");await outgoing.locator("strong").filter({hasText:"停止前保留"}).waitFor();
    await page.getByRole("button",{name:"停止生成"}).click();await finished();
    const stopped=await lastSaved();
    assert.equal(stopped.reason,"user_cancelled");assert.equal(stopped.text,fixture.cancel[0]);
    await output.getByRole("button",{name:"重新编辑问题"}).click();assert.equal(await input.inputValue(),"cancel");
    await page.route("**/api/turn",async route=>{await route.fetch();await route.abort();});
    await submit("lost");await finished();
    assert.equal((await lastSaved()).text,fixture.lost[0]);
    await page.unroute("**/api/turn");

    await page.reload();
    await output.getByText(fixture.lost[0]).waitFor();
    assert.equal(await page.getByText(fixture.lost[0],{exact:true}).count(),1);
    assert.equal(await page.locator("#items math").count(),1);
    await submit("failure");await outgoing.getByText(fixture.failure[0],{exact:true}).waitFor();await finished();
    const failed=await lastSaved();
    assert.equal(failed.reason,"model_transport_error");assert.equal(failed.text,fixture.failure[0]);
    await submit("short");await finished();
    assert.equal((await lastSaved()).reason,"model_budget_exhausted");
    const settings=await (await page.request.get(new URL("/api/settings",base).href)).json();
    assert.equal(settings.budget.requests.at(-1).status,"reserved");
    assert.equal(settings.budget.remaining_requests,50-settings.budget.requests.length);
    assert.deepEqual(errors,[]);
    console.log("Verified SSE deltas, Markdown, Unicode, code, tables, math, tools, scroll, stop, interrupted model and browser connections, and reload. Screenshots:",folder);
  }finally{if(browser)await browser.close();child.kill();}
}
check().catch(error=>{console.error(error);process.exitCode=1;});
