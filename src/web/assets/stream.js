"use strict";

// Complete only the visible draft. Final references come from the checked SQLite record.
function previewInline(source){
  const markers=/\\(?:[\[\]()\]]|.)|`+|\$+|\*{1,3}|_{1,3}/g;
  const emphasis=[];
  for(let match; (match=markers.exec(source));){
    const mark=match[0], start=match.index, end=markers.lastIndex;
    const before=source[start-1] || " ", after=source[end] || " ";
    const math={"$":"$","$$":"$$","\\[":"\\]","\\(":"\\)"}[mark];
    if(math && (mark!=="$" || !/\s/.test(after) || end===source.length)){
      const close=source.indexOf(math,end);
      if(close<0){source=source.slice(0,start);break;}
      markers.lastIndex=close+math.length;
    }else if(mark.startsWith("`")){
      const runs=/`+/g;
      runs.lastIndex=end;
      let close;
      while((close=runs.exec(source)) && close[0]!==mark){}
      if(!close)return source.slice(0,start)+(source.slice(end).trim()?source.slice(start)+mark:"")+emphasis.reverse().join("");
      markers.lastIndex=runs.lastIndex;
    }else if(mark[0]==="*" || mark[0]==="_"){
      if(mark[0]==="_" && /[\p{L}\p{N}]/u.test(before) && /[\p{L}\p{N}]/u.test(after))continue;
      const open=emphasis.at(-1);
      if(open===mark && !/\s/.test(before))emphasis.pop();
      else if(end===source.length){source=source.slice(0,start);break;}
      else if(!/\s/.test(after))emphasis.push(mark);
    }
  }
  return (emphasis.length?source.trimEnd():source)+emphasis.reverse().join("");
}

function previewMarkdown(text, formulas){
  const last=text.trimEnd().split("\n").at(-1)?.trimStart();
  if(last && ("[[memory:".startsWith(last) || last.startsWith("[[memory:"))){
    text=text.slice(0,text.lastIndexOf(last));
  }
  const env={formulas};
  let tokens=md.parse(text,env);
  const lastBlock=tokens.findLast(token=>token.level===0 && token.map);
  const lastLine=text.slice(text.lastIndexOf("\n")+1);
  if(lastBlock?.type==="fence"){
    // A split closing fence may arrive as one or two literal backticks in the code token.
    const fenceChar=lastBlock.markup[0];
    if(lastLine.trim() && lastLine.trim().length<lastBlock.markup.length &&
       [...lastLine.trim()].every(char=>char===fenceChar) && lastBlock.content.endsWith(lastLine+"\n")){
      lastBlock.content=lastBlock.content.slice(0,-lastLine.length-1);
    }
  }else if(lastBlock?.type!=="code_block"){
    const bareMarker=/^ {0,3}(?:#{1,6}|[*+-]|\d{1,9}[.)]|`{1,2}|~{1,2}|>+)\s*$/.test(lastLine);
    // Hold leading-pipe table lines until markdown-it receives the header separator.
    const tableTail=text.endsWith("\n")?text.slice(0,-1):text;
    const pendingTable=lastBlock?.type!=="table_open" && /^\s*\|/.test(tableTail.slice(tableTail.lastIndexOf("\n")+1));
    if(bareMarker || pendingTable){
      const lines=(pendingTable?tableTail:text).split("\n");
      lines.pop();
      while(pendingTable && /^\s*\|/.test(lines.at(-1) || ""))lines.pop();
      tokens=md.parse(lines.join("\n"),env);
    }
    if(text.trimEnd() && !/\n[ \t]*\n\s*$/.test(text)){
      const tail=tokens.findLast(token=>token.type==="inline");
      if(tail){
        const content=tail.content.replace(/\[([^\]\n]+)\]\([^()\n]*$/, "$1")
          .replace(/(^|[^\\!])\[([^\]\n]+)\]$/, "$1$2")
          .replace(/(^|[^\\!])\[([^\]\[{\n]*)$/, "$1$2");
        const draft=previewInline(content);
        if(draft!==tail.content){
          tail.children=[];
          md.inline.parse(draft,md,env,tail.children);
        }
      }
    }
  }
  const tree=node("div");
  tree.innerHTML=md.renderer.render(tokens,{...md.options,highlight:null},env);
  wrapTables(tree);
  return tree;
}

function updatePreview(container, replacement){
  let shown=container.firstChild, incoming=replacement.firstChild;
  while(shown && incoming){
    const next=incoming.nextSibling;
    if(!shown.isEqualNode(incoming)){
      const code=shown.nodeName==="PRE" && shown.firstElementChild;
      const nextCode=incoming.nodeName==="PRE" && incoming.firstElementChild;
      if(code?.tagName==="CODE" && nextCode?.tagName==="CODE" && code.className===nextCode.className){
        code.textContent=nextCode.textContent;
      }else{
        container.replaceChild(incoming,shown);
        shown=incoming;
      }
    }
    incoming=next;
    shown=shown.nextSibling;
  }
  while(shown){const next=shown.nextSibling;shown.remove();shown=next;}
  while(incoming){const next=incoming.nextSibling;container.append(incoming);incoming=next;}
}

class StreamPreview {
  constructor(container,change){
    this.container=container;
    this.change=change;
    this.segmenter=new Intl.Segmenter();
    this.formulas=new Map();
    this.pending="";
    this.text="";
    this.frame=0;
    this.lastPaint=-Infinity;
    this.epoch=null;
  }
  push(epoch,delta){
    if(this.epoch!==epoch){
      this.epoch=epoch;
      this.text=this.pending="";
      this.change(()=>this.container.replaceChildren());
    }
    this.pending+=delta;
    this.schedule();
  }
  schedule(){
    if(!this.frame && this.pending)this.frame=requestAnimationFrame(now=>this.paint(now));
  }
  paint(now){
    this.frame=0;
    const interval=this.text.length<5000?32:this.text.length<20000?56:90;
    if(now-this.lastPaint>=interval){
      const quota=Math.max(8,Math.ceil(this.pending.length*interval/155));
      let end=0,count=0;
      for(const {index,segment} of this.segmenter.segment(this.pending)){
        if(/[\uD800-\uDBFF]$/.test(segment))break;
        end=index+segment.length;
        if(++count===quota)break;
      }
      if(!end)return;
      this.text+=this.pending.slice(0,end);
      this.pending=this.pending.slice(end);
      this.lastPaint=now;
      const tree=previewMarkdown(this.text,this.formulas);
      this.change(()=>updatePreview(this.container,tree));
    }
    this.schedule();
  }
  close(){ cancelAnimationFrame(this.frame);this.frame=0; }
}
