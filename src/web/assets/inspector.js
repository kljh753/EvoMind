"use strict";

const memoryInspector = (() => {
  const panel = el("inspector"), area = el("inspection"), picker = el("inspect-turn");
  let session = "", items = [], selection = "", view = "overview";
  let live = null, liveSnapshot = "";
  const historyTools = new Set(["search_history","read_context","read_session","search_media","read_media"]);

  function sourceLink(row, label) {
    const link = node("a", label+" #"+row.source+" · "+row.session);
    link.href = "/memory?" + new URLSearchParams({session:row.session, source:row.source});
    return link;
  }

  function section(title, cards, empty, note) {
    const group = node("section");
    group.append(node("h3", title));
    if (note) group.append(node("p", note, "hint"));
    group.append(...(cards.length ? cards : [node("p", empty, "hint")]));
    area.append(group);
  }

  function exchange(question, answer, label) {
    const card = node("div", null, "inspect-pair");
    if (question.length + answer.length > 260) {
      const details = node("details");
      const preview = question.replace(/\s+/g, " ").slice(0, 72);
      details.append(node("summary", (preview || "附件消息")+" · 展开问答"));
      card.append(details);
      appendDialogue(details, question, answer, label);
    } else {
      appendDialogue(card, question, answer, label);
    }
    return card;
  }

  function appendDialogue(target, question, answer, label) {
    if (label) target.append(node("small", label));
    target.append(node("small", "你"), node("p", question || "附件消息"),
      node("small", "EvoMind"), node("p", answer));
  }

  function updatePicker(replies) {
    const options = [Object.assign(node("option", live ? "最新回合 · 生成中" : "最新回合"), {value:""})];
    for (const row of [...replies].reverse()) {
      options.push(Object.assign(node("option", "#"+row.source+" · "+row.text.slice(0, 40)), {value:String(row.source)}));
    }
    picker.replaceChildren(...options);
    picker.value = selection;
    picker.disabled = !replies.length;
  }

  function evidenceCard(row) {
    const card = node("article");
    if (row.source && row.session) {
      card.append(sourceLink(row, {user:"原话", assistant:"当时的答复"}[row.role] || "来源"));
    }
    if (row.id && row.mime) {
      const file = node("a", "查看附件 "+row.name);
      file.href = "/media/file/"+encodeURIComponent(row.id);
      const line = node("p");line.append(file);card.append(line);
    }
    const text = row.text || [row.description,row.transcript].filter(Boolean).join("\n");
    if (text) card.append(node("p", text));
    return card;
  }

  function render() {
    if (panel.hidden) return;
    const replies = items.filter(row=>row.kind==="reply" && row.source).sort((a,b)=>a.cursor-b.cursor);
    const current = replies.find(row=>String(row.source)===selection) || replies.at(-1);
    const active = !selection && live;
    const info = active || current?.context?.inspector;
    const actions = active ? active.tools.map(message=>{
      const result = JSON.parse(message.content);
      return {tool:message.name, arguments:message.arguments, result, error:result.error, provider_id:message.tool_call_id};
    }) : current?.calls || [];
    const history = actions.filter(call=>historyTools.has(call.tool));
    const sent = new Set(info?.tool_ids || []);
    const provided = history.filter(call=>sent.has(call.provider_id)).flatMap(call=>call.result.items || []);
    const evidence = [...new Map(provided.map(row=>[row.id || row.source+":"+row.role,row])).values()];
    const sourceRows = [...new Map(evidence.filter(row=>row.source && row.session).map(row=>[row.source,row])).values()];

    updatePicker(replies);
    area.replaceChildren();
    if (view==="overview") {
      const questions = new Map(items.filter(row=>row.kind==="user").map(row=>[row.cursor,row.text]));
      const prior = replies.filter(row=>row.cursor < (active ? Infinity : current?.cursor ?? Infinity)
        && ["final_answer","partial_answer"].includes(row.reason) && questions.has(row.cursor));
      const saved = prior.slice(-8).map(row=>exchange(questions.get(row.cursor),row.text,"来源 #"+row.source));
      const dialogue = info?.dialogue || [];
      const sentPairs = [];
      for (let i = 0; i+1 < dialogue.length; i += 2) {
        sentPairs.push(exchange(dialogue[i].content,dialogue[i+1].content));
      }
      section("当前会话的短期上下文", saved, "暂无可显示的近期问答。",
        active ? "当前会话已保存的近期问答" : "观察回合之前已保存的近期问答");
      section("本轮实际入模的近期问答", sentPairs, info ? "本轮未发送近期问答。" : "此回合没有入模快照。");
      const confirmed = (info?.confirmed || []).map(row=>node("p",row.topic+" · "+row.value+" (#"+row.id+")"));
      for (const call of actions.filter(row=>row.tool?.startsWith("memory_") && sent.has(row.provider_id))) {
        const detail = node("details");
        detail.append(node("summary", "按需读取 · "+call.tool), node("p",JSON.stringify(call.result,null,2)));
        confirmed.push(detail);
      }
      section("本轮发送的确认记忆", confirmed, "暂无发送记录。");
      section("本轮发送的历史证据", evidence.map(evidenceCard), "暂无发送记录。");
      const media = info?.media || [];
      section("本轮发送的会话附件", media.map(row=>node("p",row.name+" · "+row.mode)), "暂无附件发送记录。");
    } else if (view==="retrieval") {
      const calls = history.map(call=>{
        const card = node("details",null,"inspect-step");
        const state = sent.has(call.provider_id) ? "回执已发送" : "无发送记录";
        card.append(node("summary",activityTitle(call.tool)+" · "+state),
          node("small",call.tool+(call.error ? " · "+call.error : "")),
          node("p",JSON.stringify(call.arguments || {},null,2)));
        return card;
      });
      const mediaHits = history.filter(call=>call.tool==="search_media").flatMap(call=>call.result.items || []);
      const hits = [...(info?.hits || []).map(row=>sourceLink(row,row.role==="user"?"命中原话":"命中答复")),
        ...mediaHits.map(row=>sourceLink(row,"命中附件 "+row.name))];
      section("实际历史工具调用", calls, "暂无历史调用记录。");
      section("检索命中", hits.map(link=>{const line=node("p");line.append(link);return line;}), "暂无命中记录。");
    } else {
      const citedMemories = (active ? [] : current?.memories || []).filter(row=>row.cited).map(row=>{
        const item=node("p"), link=node("a",row.topic+" #"+row.id);
        link.href="/memory?"+new URLSearchParams({session,version:row.id});
        item.append(link);return item;
      });
      section("回答引用的长期记忆",citedMemories,"没有可核对的明确引用。","仅列出回答标明且本轮确实提供给模型的有效版本。");
      const answer = active ? "" : current?.text.replaceAll("**","") || "";
      const cited = sourceRows.filter(row=>new RegExp("(?:#|来源(?:号)?[：:]?\\s*#?\\s*)"+row.source+"(?!\\d)").test(answer));
      section("回答中提到的来源编号", cited.map(row=>sourceLink(row,"来源")), "未识别到明确的历史来源编号。");
      section("本轮可核对的原始来源", sourceRows.map(row=>sourceLink(row,"查看原始回合")), "本轮暂无可核对的历史来源。");
    }
  }

  function toggle(open) {
    panel.hidden = !open;
    el("inspect").setAttribute("aria-expanded", String(open));
    document.body.classList.toggle("with-inspector", open);
    sessionStorage.setItem("evomind-inspector-open", String(open));
    render();
  }

  el("inspect").onclick = () => toggle(panel.hidden);
  el("close-inspect").onclick = () => { toggle(false);el("inspect").focus(); };
  picker.onchange = () => {selection=picker.value;render();};
  for (const button of el("inspect-tabs").querySelectorAll("button")) {
    button.onclick = () => {
      view = button.dataset.view;
      for (const entry of el("inspect-tabs").querySelectorAll("button")) {
        entry.setAttribute("aria-pressed", String(entry===button));
      }
      render();
    };
  }

  return {
    update(nextSession, timeline, {available=true}={}) {
      const changed = session !== nextSession;
      if (changed) {
        session = nextSession;
        selection = "";
        live = null;
        liveSnapshot = "";
      }
      items = timeline;
      if (!available) toggle(false);
      else if (changed && sessionStorage.getItem("evomind-inspector-open")==="true") toggle(true);
      else render();
    },
    prepend(currentSession, timeline) {
      if (currentSession===session) { items=[...timeline,...items];render(); }
    },
    observe(snapshot) {
      const signature = snapshot ? JSON.stringify(snapshot) : "";
      if (signature!==liveSnapshot) {
        liveSnapshot = signature;
        live = snapshot;
        render();
      }
    },
    open(source) {
      selection = String(source);
      toggle(true);
      picker.focus();
    }
  };
})();
