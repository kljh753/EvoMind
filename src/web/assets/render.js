"use strict";
const md = window.markdownit({html:false, breaks:true, linkify:false, highlight(code, lang) {
  if (lang && hljs.getLanguage(lang)) return hljs.highlight(code,{language:lang,ignoreIllegals:true}).value;
  return "";
}});
md.renderer.rules.image = (tokens, index) => md.utils.escapeHtml(tokens[index].content);
md.renderer.rules.link_open = (tokens,i,opts,env,self) => {
  tokens[i].attrSet("rel","noreferrer noopener"); tokens[i].attrSet("target","_blank");
  return self.renderToken(tokens,i,opts);
};
md.inline.ruler.before("escape","formula",(state,silent) => {
  const source = state.src, start = state.pos;
  const open = ["$$","\\[","\\(","$"].find(mark => source.startsWith(mark,start));
  if (!open || (open === "$" && /\s/.test(source[start+1] || " "))) return false;
  const close = ({"\\[":"\\]","\\(":"\\)"})[open] || open;
  const end = source.indexOf(close,start+open.length);
  if (end <= start+open.length) return false;
  if (!silent) {
    const token = state.push("formula","",0);
    token.content = source.slice(start+open.length,end);
    token.meta = {display:open==="$$" || open==="\\["};
  }
  state.pos = end+close.length;
  return true;
});
md.renderer.rules.formula = (tokens,i,opts,env) => {
  const {content,meta}=tokens[i], key=(meta.display?"block:":"inline:")+content;
  if(env.formulas?.has(key))return env.formulas.get(key);
  const markup=katex.renderToString(content,{
    output:"mathml", displayMode:meta.display, trust:false, throwOnError:false, maxExpand:300
  });
  env.formulas?.set(key,markup);
  return markup;
};
function copyButton(text,label) {
  const button = node("button",label,"text-action");
  button.type = "button";
  button.onclick = async () => {
    try { await navigator.clipboard.writeText(text); button.textContent = "已复制"; }
    catch { button.textContent = "复制失败，请选择文字复制"; }
    setTimeout(()=>{button.textContent=label;},1500);
  };
  return button;
}
function richText(text) {
  const section = node("div",null,"markdown");
  section.innerHTML = md.render(text || "");
  for (const code of section.querySelectorAll("pre > code")) {
    const head = node("div",null,"code-head");
    head.append(node("span",code.className.replace("language-","") || "代码"),copyButton(code.textContent,"复制代码"));
    code.parentElement.prepend(head);
  }
  wrapTables(section);
  return section;
}
function wrapTables(section){
  for (const table of section.querySelectorAll("table")) {
    const box=node("div",null,"table-scroll"); table.replaceWith(box); box.append(table);
  }
}
