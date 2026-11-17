"use strict";
(() => {
const $ = (s) => document.querySelector(s);
const input = $('#message-input'), model = $('.sidebar-bottom small');
const privacy = document.createTextNode('');
$('.privacy').append(privacy);
const messages = $('#messages');
let view = conversationView(null), flight = null, navigate;
let remote = {running: false, conversation_ids: []}, monitoring = null, checking = false;
let cancelling = Promise.resolve(), activeVersion = 0;
const stoppedRuns = new Set();
const savedTurns = new WeakMap();
const STAGE_STATES = {
  thinking: 'thinking', web_search: 'searching', reading: 'reading',
  writing: 'writing', remembering: 'thinking'
};
// Re-asking an action can repeat it; unknown modes must fail closed.
const REGENERATE_MODES = new Set([
  'OFFLINE', 'REFLEX', 'ONLINE_RAG', 'AUTO_SEARCH', 'ONLINE_REQUEST', 'LOCAL_RAG'
]);
function changed() { document.dispatchEvent(new CustomEvent('cortex-conversation')); }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function sanitizeUrl(url) {
    var u = String(url).trim();
    if (/^(https?:|mailto:)/i.test(u)) return u;
    if (/^[/#]/.test(u)) return u;
    return null;
  }
  function inlineMd(s) {
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (m, txt, url) {
      var safe = sanitizeUrl(url);
      if (!safe) return txt;
      return '<a href="' + safe + '" target="_blank" rel="noopener noreferrer">' + txt + "</a>";
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    s = s.replace(/(^|[^_\w])_([^_\n]+)_/g, "$1<em>$2</em>");
    return s;
  }
  // Sentinel built at runtime so the source stays plain ASCII (a NUL never
  // appears in real model output, so it can't collide with prose).
  var NUL = String.fromCharCode(0);
  function renderMarkdown(src) {
    var text = String(src == null ? "" : src).replace(/\r\n?/g, "\n");
    var codeBlocks = [];
    text = text.replace(/```[^\n`]*\n([\s\S]*?)```/g, function (m, body) {
      codeBlocks.push(escapeHtml(body.replace(/\n$/, "")));
      return NUL + "B" + (codeBlocks.length - 1) + NUL;
    });
    text = escapeHtml(text);
    var inlineCodes = [];
    text = text.replace(/`([^`\n]+)`/g, function (m, c) {
      inlineCodes.push(c);
      return NUL + "I" + (inlineCodes.length - 1) + NUL;
    });
    var lines = text.split("\n");
    var out = [];
    var para = [], listType = null, listItems = [], quote = [];
    function flushPara() { if (para.length) { out.push("<p>" + inlineMd(para.join("<br>")) + "</p>"); para = []; } }
    function flushList() {
      if (listType) {
        out.push("<" + listType + ">" +
          listItems.map(function (li) { return "<li>" + inlineMd(li) + "</li>"; }).join("") +
          "</" + listType + ">");
        listType = null; listItems = [];
      }
    }
    function flushQuote() { if (quote.length) { out.push("<blockquote>" + inlineMd(quote.join("<br>")) + "</blockquote>"); quote = []; } }
    function flushAll() { flushPara(); flushList(); flushQuote(); }
    var cbRe = new RegExp("^" + NUL + "B(\\d+)" + NUL + "$");
    for (var k = 0; k < lines.length; k++) {
      var line = lines[k], m;
      if ((m = line.match(cbRe))) { flushAll(); out.push("<pre><code>" + codeBlocks[+m[1]] + "</code></pre>"); continue; }
      if (/^\s*$/.test(line)) { flushAll(); continue; }
      if ((m = line.match(/^(#{1,4})\s+(.*)$/))) { flushAll(); out.push("<h" + m[1].length + ">" + inlineMd(m[2]) + "</h" + m[1].length + ">"); continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flushAll(); out.push("<hr>"); continue; }
      if ((m = line.match(/^\s*&gt;\s?(.*)$/))) { flushPara(); flushList(); quote.push(m[1]); continue; }
      flushQuote();
      if ((m = line.match(/^\s*[-*+]\s+(.*)$/))) { flushPara(); if (listType !== "ul") { flushList(); listType = "ul"; } listItems.push(m[1]); continue; }
      if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) { flushPara(); if (listType !== "ol") { flushList(); listType = "ol"; } listItems.push(m[1]); continue; }
      flushList();
      para.push(line);
    }
    flushAll();
    var html = out.join("\n");
    var icRe = new RegExp(NUL + "I(\\d+)" + NUL, "g");
    html = html.replace(icRe, function (m, i) { return "<code>" + inlineCodes[+i] + "</code>"; });
    // Safety net: any code-block placeholder not consumed as its own line
    // (e.g. a fence that landed mid-line) still renders as a block instead of
    // leaking the bare "B0" marker.
    var cbLeft = new RegExp(NUL + "B(\\d+)" + NUL, "g");
    html = html.replace(cbLeft, function (m, i) { return "<pre><code>" + codeBlocks[+i] + "</code></pre>"; });
    return html;
  }

function badges(usage) {
  privacy.textContent = model.textContent = '';
  if (!Array.isArray(usage?.online) || !Array.isArray(usage?.models)) return;
  privacy.textContent = usage.online.length ? 'Online' : 'Local';
  model.textContent = usage.models.join(' · ');
}
function remember(id) {
  view.cid = id;
  try {
    if (id) localStorage.setItem('cortex-novo-conversation', id);
    else localStorage.removeItem('cortex-novo-conversation');
  } catch {}
  changed();
}
function busy() {
  const here = flight?.view === view;
  const showStop = here && !flight.stopped && !flight.finalized;
  $('#send').classList.toggle('is-stop', showStop);
  $('#send').setAttribute('aria-label', showStop ? 'Parar resposta' : 'Enviar mensagem');
  $('#send').disabled = here && flight.stopped;
}
function scroll() { $('#content-scroll').scrollTop = $('#content-scroll').scrollHeight; }
function refreshRegen() {
  $('#messages').querySelectorAll('.regen-button').forEach(button => button.remove());
  const live = [...$('#messages').querySelectorAll('.assistant .message-content')].at(-1);
  const turn = savedTurns.get(live);
  if (!turn?.id || !turn.user?.trim() || turn.user.includes("\n\n📎 ") ||
      !REGENERATE_MODES.has(turn.status_mode)) return;
  const button = document.createElement('button');
  button.className = 'regen-button'; button.textContent = 'regenerar';
  button.title = 'descarta esta resposta e pergunta de novo';
  button.addEventListener('click', () => regenerate(live, turn));
  live.append(button);
}
function addMessage(role, text, target = view) {
  const row = document.createElement('div'), content = document.createElement('div');
  row.className = 'message ' + role;
  if (role === 'assistant') {
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.append($('.breadcrumb svg').cloneNode(true));
    row.append(avatar);
  }
  content.className = 'message-content';
  const author = document.createElement('span'), paragraph = document.createElement('p');
  author.className = 'author';
  author.textContent = role === 'assistant' ? 'CORTEX' : 'VOCÊ';
  paragraph.textContent = text;
  content.append(author, paragraph); row.append(content); transcript(target).append(row);
  if (target === view) { refreshRegen(); scroll(); }
  return content;
}
function saved(live, turn, stopped = false) {
  const author = live.firstChild;
  live.innerHTML = renderMarkdown(turn.reply);
  live.prepend(author);
  if (typeof turn.id === 'string') live.closest('.message').dataset.turnId = turn.id;
  // Reconciliation may recover truth after Stop, but must not offer a retry.
  // Effect marks still need the saved signal for a stopped action's receipt.
  if (!stopped) savedTurns.set(live, turn);
  if (live.closest('.message').parentNode !== messages) return;
  refreshRegen();
  badges(turn.usage); scroll();
  document.dispatchEvent(new CustomEvent('cortex-turn-saved'));
}
function clearProgress(run) {
  window.cortexAvatar?.removeHead(run.head);
  run.head = null;
  run.indicator?.remove();
  run.indicator = null;
  run.live?.lastChild?.classList.toggle('avatar-progress', false);
}
function replyProgress(run, text, kind, state = 'thinking') {
  if (!run.replyText) {
    run.replyText = document.createTextNode('');
    run.live.lastChild.replaceChildren(run.replyText);
  }
  run.live.lastChild.classList.toggle('avatar-progress', true);
  if (kind === 'reply-dots') {
    text = text.replace(/^\s*(?:🧠|🔍|📖|✍)\uFE0F?\s*/u, '');
    if (!run.head && run.view === view && window.cortexAvatar) {
      run.head = window.cortexAvatar.createHead(state);
      run.live.lastChild.prepend(run.head);
    } else if (run.head) window.cortexAvatar.updateHead(run.head, state);
  } else if (run.head) {
    window.cortexAvatar.removeHead(run.head); run.head = null;
  }
  run.replyText.textContent = text;
  // Keep the node so status updates and tokens do not restart its animation.
  if (run.indicator?.className === kind) return;
  run.indicator?.remove();
  const indicator = document.createElement('span');
  indicator.className = kind;
  indicator.setAttribute('aria-hidden', 'true');
  if (kind === 'reply-dots') {
    for (let i = 0; i < 3; i++) indicator.append(document.createElement('i'));
  }
  run.live.lastChild.append(indicator);
  run.indicator = indicator;
}
async function history(cid, timeout = 10000) {
  const response = await fetch('/ui/conversations/' + encodeURIComponent(cid), {
    credentials: 'same-origin', signal: AbortSignal.timeout(timeout), cache: 'no-store'
  });
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return (await response.json()).turns || [];
}
function conversationView(cid) {
  return {cid, detached: document.createElement('div'), ready: Promise.resolve()};
}
function transcript(target) { return target === view ? messages : target.detached; }
function showActivity(run) {
  if (run.view !== view) return;
  if (run.stopped || run.finalized) window.cortexCore.setLive('idle');
  else if (run.streaming) window.cortexCore.setLive('speaking');
  else window.cortexCore.setLive(run.stage || 'thinking', run.avatarState || 'thinking');
}
function activate(target) {
  const run = flight;
  if (view !== target) {
    if (run?.view === view || [...stoppedRuns].some(stopped => stopped.view === view)) {
      if (run?.view === view) clearProgress(run);
      while (messages.firstChild) view.detached.append(messages.firstChild);
    } else messages.replaceChildren();
    view = target;
    while (view.detached.firstChild) messages.append(view.detached.firstChild);
  }
  for (const stopped of stoppedRuns) {
    if (stopped.view !== view || !stopped.turn) continue;
    if (messages.contains(stopped.live)) saved(stopped.live, stopped.turn, true);
    stoppedRuns.delete(stopped);
  }
  remember(view.cid); busy(); refreshRegen();
  badges(run?.view === view ? run.turn?.usage : null);
  if (run?.view === view) {
    if (run.progress && !run.stopped && !run.finalized) replyProgress(run, ...run.progress);
    showActivity(run);
  } else if (run) window.cortexCore.setLive('idle');
  scroll();
}
function showRemoteReply() {
  if (remote.conversation_ids.includes(view.cid) && flight?.view !== view) {
    view.remoteBubble ||= addMessage('assistant', 'O Cortex ainda está respondendo…');
  } else if (view.remoteBubble) {
    view.remoteBubble.closest('.assistant').remove(); view.remoteBubble = null;
    refreshRegen();
  }
}
async function load(target, enter = false) {
  const id = target.cid;
  try {
    const turns = await history(id);
    if (target !== view && target !== flight?.view) return;
    transcript(target).replaceChildren(); target.remoteBubble = null;
    for (const turn of turns) {
      addMessage('user', turn.user, target); saved(addMessage('assistant', '', target), turn);
    }
    if (target === view) {
      badges(turns.at(-1)?.usage);
      showRemoteReply();
      if (enter) { navigate('chat'); input.focus(); scroll(); }
    }
    return true;
  } catch (error) {
    if (target !== view) return;
    if (error.message === 'HTTP 404') {
      remember(null); window.cortexProjetos.toast('Essa conversa não existe mais.'); return false;
    }
    window.cortexProjetos.toast('Não consegui abrir a conversa.');
  }
}
async function probeActive() {
  try {
    const version = activeVersion;
    await cancelling;
    const response = await fetch('/ui/chat/active', {
      credentials: 'same-origin', cache: 'no-store', signal: AbortSignal.timeout(5000)
    });
    if (!response.ok) return;
    const state = await response.json();
    if (version !== activeVersion) return;
    const previous = remote;
    remote = state;
    if (previous.running !== remote.running ||
        previous.conversation_ids.join(',') !== remote.conversation_ids.join(',')) {
      const target = view;
      if (previous.conversation_ids.includes(target.cid) &&
          !remote.conversation_ids.includes(target.cid) && target !== flight?.view &&
          ![...stoppedRuns].some(run => run.view === target)) {
        target.ready = target.ready.then(() => target === view && load(target));
      }
      showRemoteReply(); changed();
    }
  } catch {} finally { checking = false; }
}
function monitorActive() {
  if (monitoring) return monitoring;
  const deadline = Date.now() + 120000;
  monitoring = probeActive();
  (async () => {
    await monitoring;
    while (remote.running && Date.now() + 3000 < deadline) {
      await new Promise(resolve => setTimeout(resolve, 3000));
      await probeActive();
    }
    monitoring = null;
  })();
  return monitoring;
}
function restore(firstProbe) {
  let id;
  try { id = localStorage.getItem('cortex-novo-conversation'); } catch {}
  if (!id) return;
  const target = conversationView(id);
  activate(target);
  target.ready = firstProbe.then(() => load(target));
}
function open(id) {
  window.cortexAvatar?.cancelGestures();
  if (flight?.view.cid === id) {
    activate(flight.view); navigate('chat'); input.focus();
    return flight.view.ready;
  }
  const stopped = [...stoppedRuns].find(run => run.cid === id);
  if (stopped) {
    activate(stopped.view); navigate('chat'); input.focus();
    return stopped.view.ready;
  }
  const target = conversationView(id);
  activate(target);
  target.ready = load(target, true);
  if (remote.running) monitorActive();
  return target.ready;
}
async function ensureConversation(run) {
  if (run.view.cid) return run.view.cid;
  const response = await fetch('/ui/conversations', {
    method: 'POST', credentials: 'same-origin', headers: {'Content-Type': 'application/json'},
    body: '{}', signal: run.controller.signal
  });
  if (!response.ok) throw new Error('HTTP ' + response.status);
  const conversation = await response.json();
  run.view.cid = conversation.id;
  if (run.view === view) remember(conversation.id);
  else changed();
  return conversation.id;
}
async function reconcile(run) {
  // Include a final read after the server's 60-second outcome wait.
  const deadline = Date.now() + 63000;
  try {
    for (let attempt = 0; attempt < 22 && Date.now() < deadline; attempt++) {
      try {
        const turns = await history(run.cid, Math.max(1, Math.min(3000, deadline - Date.now())));
        // Never substitute an older or voice reply.
        const matches = turns.filter(turn => run.id ? turn.id === run.id : !run.known.has(turn.id) &&
          turn.source === 'ui' && turn.user === run.question &&
          Date.parse(turn.asked_ts) >= run.started && Date.parse(turn.asked_ts) <= run.stoppedAt);
        if (matches.length === 1) {
          run.turn = matches[0];
          if (run.view === view && messages.contains(run.live)) {
            saved(run.live, matches[0], true);
            if (!flight && run.live.closest('.message') === messages.lastElementChild) changed();
          }
          return;
        }
      } catch {}
      const remaining = deadline - Date.now();
      if (remaining <= 1000) return;
      await new Promise(resolve => setTimeout(resolve, Math.min(3000, remaining - 1000)));
    }
  } finally {
    // If a newer turn is using the detached view, apply this receipt when
    // that view returns. Otherwise reopening reads the receipt from disk.
    if (!run.turn || run.view === view || run.view !== flight?.view) stoppedRuns.delete(run);
  }
}
async function streamTurn(text, run, addUser = true) {
  let interrupted = false;
  try {
    await run.view.ready;
    if (addUser) addMessage('user', run.question, run.view);
    run.live = addMessage('assistant', '', run.view);
    if (run.view === view) badges(null);
    if (run.stopped) { run.live.lastChild.textContent = '— parado —'; return; }
    run.cid = run.cid || await ensureConversation(run);
    run.known = new Set((await history(run.cid)).map(turn => turn.id));
    await cancelling;
    if (run.stopped) return;
    run.started = Date.now(); run.sent = true;
    const body = run.pendingId
      ? JSON.stringify({text, conversation_id: run.cid, pending_id: run.pendingId})
      : run.attachments?.length
        ? JSON.stringify({text, conversation_id: run.cid, attachments: run.attachments})
        : JSON.stringify({text, conversation_id: run.cid});
    const response = await fetch('/ui/chat/stream', {
      method: 'POST', credentials: 'same-origin', headers: {'Content-Type': 'application/json'},
      body, signal: run.controller.signal
    });
    if (!response.ok || !response.body) throw new Error('HTTP ' + response.status + ': ' + (await response.text()).slice(0, 160));
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buf = '';
    while (true) {
      const {done, value} = await reader.read();
      if (done) {
        if (!run.finalized && !run.stopped) throw new Error('conexão encerrada antes da resposta');
        break;
      }
      if (run.stopped && run.id) break;
      buf += decoder.decode(value, {stream: true});
      let sep;
      while ((sep = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, sep); buf = buf.slice(sep + 2);
        const dataLine = frame.split("\n").find(line => line.startsWith('data:'));
        if (!dataLine || run.finalized) continue;
        let evt;
        try { evt = JSON.parse(dataLine.slice(5).trim()); } catch { continue; }
        if (evt.type === 'turn') {
          run.id = evt.id;
          if (run.stopped) { cancel(run); break; }
        } else if (run.stopped) continue;
        else if (evt.type === 'status') {
          if (!run.streaming) {
            run.avatarState = window.cortexAvatar?.stateForStage(evt.stage) || 'thinking';
            run.stage = Object.hasOwn(STAGE_STATES, evt.stage) ? STAGE_STATES[evt.stage] : 'thinking';
            run.progress = [evt.label || '', 'reply-dots', run.avatarState];
            if (run.view === view) {
              replyProgress(run, ...run.progress); showActivity(run);
            }
          }
        } else if (evt.type === 'token') {
          run.streaming = true;
          run.tokens += evt.text || '';
          run.progress = [run.tokens, 'reply-cursor'];
          if (run.view === view) {
            replyProgress(run, ...run.progress); showActivity(run);
            if (evt.text) window.cortexCore.pulseToken?.();
            scroll();
          }
        } else if (evt.type === 'final' || evt.type === 'error') {
          clearProgress(run);
          run.finalized = true;
          if (evt.type === 'final') {
            run.turn = evt.turn;
            saved(run.live, evt.turn);
          }
          else run.live.lastChild.textContent = evt.detail || 'erro';
          showActivity(run); busy();
        }
      }
    }
  } catch (error) {
    if (!run.stopped && !run.finalized && run.live) {
      run.live.lastChild.textContent = error.message;
      interrupted = run.sent;
    }
  } finally {
    clearProgress(run);
    releaseRun(run);
    if (run.stopped && run.sent) {
      clearTimeout(run.stopTimer);
      await run.cancelRequest;
      run.resolveStop();
      void reconcile(run);
    }
    if (interrupted) monitorActive();
  }
}
function releaseRun(run) {
  if (flight !== run) return;
  flight = null; busy();
  for (const stopped of stoppedRuns) {
    if (stopped.turn && stopped.view !== view) stoppedRuns.delete(stopped);
  }
  if (run.view === view) { window.cortexCore.setLive('idle'); input.focus(); }
  changed();
}
async function regenerate(live, turn) {
  if (refuseIfBusy() || !view.cid) return;
  const cid = view.cid;
  const run = {view, cid, question: turn.user, tokens: '', controller: new AbortController()};
  flight = run;
  document.dispatchEvent(new CustomEvent('cortex-message-submitted'));
  busy(); window.cortexCore.setLive('thinking');
  try {
    // Stop cancels the retry, but we still need to learn whether the pop succeeded.
    run.popRequest = fetch('/ui/conversations/' + encodeURIComponent(cid) + '/pop_last', {
      method: 'POST', credentials: 'same-origin', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({turn_id: turn.id}), signal: AbortSignal.timeout(10000)
    });
    const response = await run.popRequest;
    if (response.status === 409) { if (!run.stopped) await load(run.view); return; }
    if (!response.ok) throw new Error('HTTP ' + response.status);
    if (run.stopped) {
      savedTurns.delete(live);
      delete live.closest('.assistant').dataset.turnId;
      saved(live, {reply: '— parado —'}, true);
      return;
    }
    live.closest('.assistant').remove();
    await streamTurn(turn.user, run, false);
  } catch {
    if (run.view === view) window.cortexProjetos.toast('Não consegui regenerar a resposta.');
  } finally { releaseRun(run); }
}
function refuseIfBusy(waitForStatus = false) {
  if (!flight && !remote.running && !waitForStatus) return false;
  const here = flight?.view === view || remote.conversation_ids.includes(view.cid);
  window.cortexProjetos.toast(here ? 'Espere a resposta terminar.' :
    (flight || remote.running) ? 'Espere a resposta na outra conversa terminar.' : 'Só um momento.');
  if (remote.running) monitorActive();
  return true;
}
function submit(text = input.value.trim(), pendingId) {
  if (refuseIfBusy()) return;
  if (window.cortexAnexos.uploading) {
    window.cortexProjetos.toast('Espere o anexo terminar de carregar.'); return;
  }
  let attachments = [];
  if (!pendingId) {
    attachments = window.cortexAnexos.take();
    if (!text && attachments.length) text = attachments.length === 1
      ? 'o que tem nesse arquivo?' : 'o que tem nesses arquivos?';
  }
  if (!text) return;
  // Match stored_user, including the server's empty-text and name normalization.
  const names = attachments.filter(item => item.text.trim()).map(item => item.name.trim() || 'arquivo');
  const question = text + (names.length ? "\n\n📎 " + names.join(', ') : '');
  const run = {view, question, attachments, pendingId, tokens: '', controller: new AbortController()};
  flight = run;
  document.dispatchEvent(new CustomEvent('cortex-message-submitted'));
  busy(); navigate('chat'); window.cortexCore.setLive('thinking');
  if (!pendingId) window.cortexAvatar?.onSent(text);
  // Card decisions carry their displayed id and preserve any composer draft.
  if (!pendingId) { input.value = ''; input.style.height = 'auto'; }
  streamTurn(text, run);
}
function cancel(run) {
  run.cancelRequest = fetch('/ui/chat/cancel', {
    method: 'POST', credentials: 'same-origin', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id: run.id}), signal: AbortSignal.timeout(5000)
  }).catch(() => {});
  run.controller.abort();
}
function stop() {
  const run = flight;
  if (run?.view !== view || run.stopped || run.finalized) return;
  run.stopped = true; run.stoppedAt = Date.now();
  if (run.sent) {
    stoppedRuns.add(run);
    // Register Stop before sending a successor, even if its stream id is
    // still on the wire. Local typing and the next thinking state are free.
    const requested = new Promise(resolve => { run.resolveStop = resolve; });
    cancelling = cancelling.then(() => requested);
    if (run.id) cancel(run);
    else run.stopTimer = setTimeout(() => run.controller.abort(), 5000);
  } else {
    if (run.popRequest) cancelling = cancelling.then(() => run.popRequest.catch(() => {}));
    run.controller.abort();
  }
  clearProgress(run);
  if (run.live) run.live.lastChild.textContent = '— parado —';
  activeVersion++;
  if (remote.conversation_ids.includes(run.cid)) {
    const ids = remote.conversation_ids.filter(id => id !== run.cid);
    remote = {running: ids.length > 0, conversation_ids: ids};
  }
  badges(null); releaseRun(run);
}
function newConversation() {
  window.cortexAvatar?.cancelGestures();
  activate(conversationView(null));
  window.cortexCore.setLive('idle');
}
window.cortexConversa = {
  init(go) {
    navigate = go; checking = true; restore(monitorActive());
    // Refuse before the shell's submit handler can rewrite a mode command.
    input.closest('form')?.addEventListener('submit', event => {
      if (refuseIfBusy(checking)) { event.preventDefault(); event.stopImmediatePropagation(); }
    }, true);
  },
  open, get activeId() { return view.cid; },
  get inFlight() { return Boolean(flight || remote.running || checking); },
  get replyHere() { return flight?.view === view || remote.conversation_ids.includes(view.cid); },
  isReplying(id) { return flight?.view.cid === id || remote.conversation_ids.includes(id); },
  refuseIfBusy,
  submit, stop, newConversation, enter() { navigate('chat'); input.focus(); }
};
})();
