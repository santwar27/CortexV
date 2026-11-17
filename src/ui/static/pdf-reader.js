"use strict";
(() => {
  const byId = id => document.getElementById(id);
  const fileInput = byId("pdf-file");
  const play = byId("play");
  const stop = byId("stop");
  const status = byId("status");
  const pageText = byId("page-text");
  const pageNumber = byId("page-number");
  const voiceSelect = byId("voice");
  const speedSelect = byId("speed");
  const audio = byId("reader-audio");
  const speech = window.speechSynthesis;
  const CORTEX = "cortex:piper";
  const VOICE_TIMEOUT_MS = 4000;
  const PREPARING = "Preparando a voz do Cortex…";
  const FALLBACK = "A voz do Cortex não respondeu; usando a voz do navegador.";
  // Ten milliseconds of PCM silence, played unmuted to unlock this element.
  const SILENCE = "data:audio/wav;base64,UklGRsQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YaAA"
    + "A".repeat(216);
  const MAX_BYTES = 16 * 1024 * 1024;
  const MAX_SAVED_FILES = 50;
  const STORAGE = {
    speed: "cortex.pdf-reader.speed",
    voices: "cortex.pdf-reader.voices",
    pages: "cortex.pdf-reader.pages",
  };
  const LANGUAGES = {
    pt: {locale: "pt-BR", voice: "luciana", words: new Set(
      "ao aos com da das de dos e ela ele em essa esse esta este eu foi isso mais na nas não nos o os ou para pela pelo por que se são ser também tem uma um você".split(" "))},
    en: {locale: "en-GB", voice: "daniel", words: new Set(
      "and are at be been but by for from had has have he her his in is it its of on or our she that the their them there these they this to was we were which who will with would you your".split(" "))},
  };
  const NOVELTY = new Set([
    "albert", "bad news", "bahh", "bells", "boing", "bubbles", "cellos", "deranged", "eddy",
    "flo", "fred", "good news", "grandma", "grandpa", "hysterical", "jester", "junior", "kathy", "laughing",
    "organ", "pipe organ", "princess", "ralph", "reed", "rocko", "sandy", "shelley",
    "superstar", "trinoids", "whisper", "wobble", "zarvox",
  ]);
  const segmenters = typeof Intl.Segmenter === "function" ? {
    pt: new Intl.Segmenter(LANGUAGES.pt.locale, {granularity: "sentence"}),
    en: new Intl.Segmenter(LANGUAGES.en.locale, {granularity: "sentence"}),
  } : {};
  let voices = [];
  let pages = [];
  let pageLanguages = [];
  let fileKey = "";
  let page = 0;
  let passages = [];
  let passage = 0;
  let current = null;
  let paused = false;
  let prefetched = null;
  let audioReady = null;
  let usingFallback = false;
  let upload = null;
  let activeMark = null;

  function readStorage(key) {
    try {
      return JSON.parse(window.localStorage.getItem(key));
    } catch {
      return null;
    }
  }

  function writeStorage(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Reading still works when browser storage is blocked or full.
    }
  }

  const savedVoices = readStorage(STORAGE.voices);
  const preferredVoices = {pt: savedVoices?.pt, en: savedVoices?.en};
  const savedSpeed = readStorage(STORAGE.speed);
  if (Array.from(speedSelect.options).some(option => option.value === savedSpeed)) {
    speedSelect.value = savedSpeed;
  }

  function documentKey(file, pageCount) {
    // FNV-1a over UTF-8 also works on HTTP origins without Web Crypto.
    const bytes = new TextEncoder().encode(JSON.stringify([file.name, file.size, pageCount]));
    let hash = 0xcbf29ce484222325n;
    for (const byte of bytes) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n);
    return hash.toString(16).padStart(16, "0");
  }

  function savedPages() {
    const entries = readStorage(STORAGE.pages);
    if (!Array.isArray(entries)) return [];
    return entries.filter(entry => Array.isArray(entry) && typeof entry[0] === "string"
      && /^[a-f0-9]{16}$/.test(entry[0]) && Number.isInteger(entry[1]))
      .map(([key, number, index]) => [key, number, Number.isInteger(index) && index >= 0 ? index : 0]);
  }

  function rememberPosition() {
    const entries = savedPages().filter(([key]) => key !== fileKey);
    entries.push([fileKey, page + 1, passage]);
    writeStorage(STORAGE.pages, entries.slice(-MAX_SAVED_FILES));
  }

  function detectLanguage(text, previous) {
    const tokens = text.toLowerCase().normalize("NFC").match(/\p{L}+/gu) ?? [];
    if (tokens.length < 4) return previous;
    let pt = 0;
    let en = 0;
    for (const token of tokens) {
      if (LANGUAGES.pt.words.has(token)) pt++;
      if (LANGUAGES.en.words.has(token)) en++;
    }
    if (pt === en || Math.max(pt, en) < 2) return previous;
    return pt > en ? "pt" : "en";
  }

  function updateControls() {
    play.disabled = Boolean(upload) || !passages.length || (!current && !voiceSelect.value);
    play.textContent = paused ? "Continuar" : current ? "Pausar" : "Ouvir";
    stop.disabled = !current;
  }

  function preferredBrowserVoice(language) {
    return voices.find(voice => voice.voiceURI === preferredVoices[language]);
  }

  function browserVoice(language) {
    const {locale, voice: name} = LANGUAGES[language];
    const matching = voices.filter(voice =>
      voice.lang.toLowerCase().split("-")[0] === language && !NOVELTY.has(
        voice.name.split(/\s*[(–—-]/, 1)[0].trim().toLowerCase()));
    const regional = matching.filter(voice => voice.lang.toLowerCase() === locale.toLowerCase());
    const namedVoices = language === "pt" ? matching : regional;
    return preferredBrowserVoice(language)
      ?? namedVoices.find(voice => voice.name.trim().toLowerCase() === name)
      ?? regional[0]
      ?? matching[0];
  }

  function voiceForPage(index) {
    return preferredBrowserVoice(pageLanguages[index] ?? "pt")?.voiceURI ?? CORTEX;
  }

  function selectPageVoice() {
    voiceSelect.value = voiceForPage(page);
  }

  function refreshVoices() {
    voices = typeof window.SpeechSynthesisUtterance === "function"
      ? speech?.getVoices().filter(voice => voice.localService) ?? [] : [];
    voiceSelect.replaceChildren();
    voiceSelect.add(new Option("Voz do Cortex", CORTEX));
    for (const voice of voices) {
      voiceSelect.add(new Option(`${voice.name} · ${voice.lang}`, voice.voiceURI));
    }
    selectPageVoice();
    updateControls();
  }

  function clearMark() {
    activeMark?.removeAttribute("aria-current");
    activeMark = null;
  }

  function highlightPassage(mark) {
    clearMark();
    activeMark = mark;
    activeMark.setAttribute("aria-current", "true");
    activeMark.scrollIntoView({block: "nearest"});
  }

  function resetAudio(run) {
    audio.onplaying = audio.onended = audio.onerror = null;
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    if (run?.url) {
      URL.revokeObjectURL(run.url);
      run.url = null;
    }
  }

  function cancelPrefetch() {
    prefetched?.controller.abort();
    prefetched = null;
  }

  function halt() {
    const run = current;
    current = null;
    paused = false;
    usingFallback = false;
    cancelPrefetch();
    run?.clip?.controller.abort();
    if (audioReady) {
      resetAudio(run);
      audioReady = null;
    }
    if (run?.utterance) {
      speech.cancel();
      if (speech.paused) speech.resume();
    }
    clearMark();
    updateControls();
  }

  function splitPassages(text, language) {
    if (!text) return [];
    const segmenter = segmenters[language];
    const segments = segmenter
      ? Array.from(segmenter.segment(text), item => item.segment)
      : text.match(/[^.!?\n]+[.!?]*|[.!?]+|\n+/gu);
    // A list number ("1.", "2)") is not a sentence: read it with what follows.
    const merged = [];
    for (const segment of segments) {
      const last = merged.length - 1;
      if (last >= 0 && /^\s*\d{1,3}[.)]\s*$/u.test(merged[last])) merged[last] += segment;
      else merged.push(segment);
    }
    // Prefer word boundaries when a sentence exceeds 220 characters.
    return merged.flatMap(segment => segment.match(/.{1,220}(?=\s|$)|.{1,220}/gsu));
  }

  function showPage(index, resumePassage = null) {
    if (index < 0 || index >= pages.length) return;
    clearMark();
    page = index;
    pageNumber.value = page + 1;
    byId("first").disabled = page === 0;
    byId("previous").disabled = page === 0;
    byId("next").disabled = page === pages.length - 1;
    passages = [];
    const fragment = document.createDocumentFragment();
    const language = pageLanguages[page];
    pageText.lang = language;
    for (const text of splitPassages(pages[page], language)) {
      const phrase = text.trim();
      if (!phrase) {
        fragment.append(text);
        continue;
      }
      const mark = document.createElement("span");
      mark.className = "passage";
      mark.textContent = phrase;
      mark.tabIndex = 0;
      mark.setAttribute("role", "button");
      mark.dataset.passage = passages.length;
      const start = text.length - text.trimStart().length;
      fragment.append(text.slice(0, start), mark, text.slice(start + phrase.length));
      passages.push(mark);
    }
    pageText.replaceChildren(fragment);
    pageText.hidden = !passages.length;
    passage = passages[resumePassage] ? resumePassage : 0;
    const sentence = passage > 0 ? `, frase ${passage + 1}` : "";
    const note = resumePassage === null ? "" : `Continuando da página ${page + 1}${sentence}.`;
    if (!usingFallback) {
      status.textContent = passages.length ? note : `${note} Esta página não tem texto legível.`.trim();
    }
    selectPageVoice();
    rememberPosition();
    updateControls();
  }

  function nextPassage() {
    if (passage + 1 < passages.length) return {page, passage: passage + 1};
    const following = pages.findIndex((text, index) => index > page && text);
    return following === -1 ? null : {page: following, passage: 0};
  }

  function requestClip(position, text) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), VOICE_TIMEOUT_MS);
    const result = fetch("/ui/leitor/voz", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text, lang: pageLanguages[position.page]}),
      signal: controller.signal,
      cache: "no-store",
      mode: "same-origin",
    }).then(response => response.ok ? response.blob() : null)
      .catch(() => null)
      .finally(() => clearTimeout(timeout));
    return {...position, controller, result};
  }

  function prefetchNext() {
    if (prefetched) return;
    const next = nextPassage();
    if (!next) return;
    const samePage = next.page === page;
    if ((samePage ? voiceSelect.value : voiceForPage(next.page)) !== CORTEX) return;
    const text = samePage ? passages[next.passage].textContent
      : splitPassages(pages[next.page], pageLanguages[next.page]).find(part => part.trim())?.trim();
    if (text) prefetched = requestClip(next, text);
  }

  function markPlaying(run) {
    if (current !== run || paused) return;
    if (!run.positionRemembered) {
      run.positionRemembered = true;
      rememberPosition();
    }
    if (status.textContent === PREPARING) status.textContent = "";
    highlightPassage(run.mark);
  }

  function finishPassage(run) {
    if (current !== run) return;
    run.utterance = null;
    const next = nextPassage();
    if (next) {
      if (run.url) resetAudio(run);
      const changedPage = next.page !== page;
      if (changedPage) showPage(next.page);
      passage = next.passage;
      paused = false;
      speak(changedPage);
    } else {
      halt();
      passage = 0;
      status.textContent = "Leitura concluída.";
    }
  }

  function speakBrowser(run) {
    const language = pageLanguages[page];
    const voice = voiceSelect.value === CORTEX ? browserVoice(language)
      : voices.find(item => item.voiceURI === voiceSelect.value);
    if (!voice) {
      const note = usingFallback ? "A voz do Cortex não respondeu e não há uma voz local do navegador para esta página."
        : "Não há uma voz local do navegador para esta página.";
      halt();
      status.textContent = note;
      return;
    }
    const utterance = new window.SpeechSynthesisUtterance(run.mark.textContent);
    utterance.voice = voice;
    utterance.lang = voice.lang;
    utterance.rate = Number(speedSelect.value);
    run.utterance = utterance;
    utterance.onstart = () => markPlaying(run);
    utterance.onend = () => finishPassage(run);
    utterance.onerror = () => {
      if (current !== run) return;
      halt();
      status.textContent = "A voz parou. Tente ouvir de novo ou selecione outra voz local.";
    };
    speech.speak(utterance);
  }

  function fallBack(run) {
    if (current !== run || usingFallback) return;
    resetAudio(run);
    cancelPrefetch();
    usingFallback = true;
    status.textContent = FALLBACK;
    if (!paused) speakBrowser(run);
  }

  function playAudio(run) {
    audio.playbackRate = Number(speedSelect.value);
    audio.preservesPitch = true;
    const attempt = audio.play();
    run.playAttempt = attempt;
    attempt.catch(() => {
      if (!paused && run.playAttempt === attempt) fallBack(run);
    });
  }

  async function speakCortex(run) {
    const blob = await run.clip.result;
    if (current !== run) return;
    const ready = blob && await audioReady;
    if (current !== run) return;
    if (!ready) {
      fallBack(run);
      return;
    }
    run.url = URL.createObjectURL(blob);
    audio.onplaying = () => {
      if (current !== run || paused) return;
      markPlaying(run);
      prefetchNext();
    };
    audio.onended = () => finishPassage(run);
    audio.onerror = () => fallBack(run);
    audio.src = run.url;
    if (!paused) playAudio(run);
  }

  function speak(positionRemembered) {
    const run = {mark: passages[passage], positionRemembered};
    current = run;
    updateControls();
    if (voiceSelect.value === CORTEX && !usingFallback) {
      if (prefetched?.page === page && prefetched.passage === passage) {
        run.clip = prefetched;
        prefetched = null;
      } else {
        cancelPrefetch();
        run.clip = requestClip({page, passage}, run.mark.textContent);
      }
      speakCortex(run);
    } else {
      cancelPrefetch();
      speakBrowser(run);
    }
  }

  function startReading() {
    rememberPosition();
    // Call play synchronously in the gesture and reuse this same element
    // for every WAV, including when a later page switches from browser speech.
    audio.src = SILENCE;
    audioReady = audio.play().then(() => true, () => false);
    status.textContent = voiceSelect.value === CORTEX ? PREPARING : "";
    speak(true);
  }

  function goTo(index, resumePassage = null) {
    halt();
    showPage(index, resumePassage);
    window.scrollTo(0, 0);
    if (resumePassage !== null && passages[passage]) highlightPassage(passages[passage]);
  }

  byId("open-pdf").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files[0];
    fileInput.value = "";
    if (!file) return;
    upload?.abort();
    halt();
    if (file.size > MAX_BYTES) {
      upload = null;
      status.textContent = "O PDF excede o limite de 16 MB.";
      updateControls();
      return;
    }
    const request = new AbortController();
    upload = request;
    updateControls();
    status.textContent = "Preparando o texto do PDF…";
    try {
      const response = await fetch("/ui/leitor/pdf", {
        method: "POST",
        headers: {"Content-Type": "application/pdf"},
        body: file,
        signal: request.signal,
      });
      if (response.status === 401) throw new Error("Entre no CORTEX novamente para abrir o PDF.");
      const data = await response.json();
      if (upload !== request) return;
      if (!response.ok) throw new Error(data.detail || "Não consegui abrir o PDF.");
      pages = data.pages;
      let language = "pt";
      pageLanguages = pages.map(text => (language = detectLanguage(text, language)));
      fileKey = documentKey(file, pages.length);
      const [, savedPage, savedPassage] = savedPages().find(([key]) => key === fileKey) ?? [];
      const resumed = savedPage >= 1 && savedPage <= pages.length;
      byId("document-name").textContent = file.name;
      const skipped = new Set(data.ocr_skipped_pages);
      const missing = pages.flatMap((text, index) => !text && !skipped.has(index + 1) ? [index + 1] : []);
      const notices = [];
      if (data.ocr_notice) {
        notices.push(data.ocr_notice, `Páginas com texto reconhecido: ${data.ocr_pages.join(", ")}.`);
      }
      if (skipped.size) notices.push(`Páginas não lidas pelo OCR: ${[...skipped].join(", ")}.`);
      if (missing.length) notices.push(`Páginas sem texto legível: ${missing.join(", ")}.`);
      byId("document-details").textContent = notices.filter(Boolean).join(" ");
      byId("document-controls").hidden = false;
      byId("page-total").textContent = `de ${pages.length}`;
      pageNumber.max = pages.length;
      goTo(resumed ? savedPage - 1 : Math.max(0, pages.findIndex(Boolean)), resumed ? savedPassage : null);
    } catch (error) {
      if (upload === request) {
        status.textContent = error instanceof SyntaxError || error instanceof TypeError
          ? "Não consegui abrir o PDF. Tente novamente." : error.message;
      }
    } finally {
      if (upload === request) {
        upload = null;
        updateControls();
      }
    }
  });

  play.addEventListener("click", () => {
    if (paused) {
      paused = false;
      if (current.utterance) speech.resume();
      else if (current.url) playAudio(current);
      else if (usingFallback) speakBrowser(current);
    } else if (current) {
      paused = true;
      if (current.utterance) speech.pause();
      else if (current.url) {
        current.playAttempt = null;
        audio.pause();
      }
    } else {
      startReading();
    }
    updateControls();
  });
  stop.addEventListener("click", () => {
    halt();
    passage = 0;
    status.textContent = "Leitura parada.";
  });
  function readFromMark(event) {
    const index = Number(event.target.dataset?.passage);
    if (upload || passages[index] !== event.target || !voiceSelect.value) return;
    halt();
    passage = index;
    startReading();
  }
  pageText.addEventListener("click", event => {
    if (window.getSelection()?.isCollapsed !== false) readFromMark(event);
  });
  pageText.addEventListener("keydown", event => {
    if ((event.key === "Enter" || event.key === " ") && !event.repeat) {
      event.preventDefault();
      readFromMark(event);
    }
  });
  voiceSelect.addEventListener("change", () => {
    preferredVoices[pageLanguages[page] ?? "pt"] = voiceSelect.value;
    writeStorage(STORAGE.voices, preferredVoices);
    if (prefetched?.page === page && voiceSelect.value !== CORTEX) cancelPrefetch();
    if (current?.url && activeMark === current.mark) prefetchNext();
    updateControls();
  });
  speedSelect.addEventListener("change", () => writeStorage(STORAGE.speed, speedSelect.value));
  byId("first").addEventListener("click", () => goTo(0));
  byId("previous").addEventListener("click", () => goTo(page - 1));
  byId("next").addEventListener("click", () => goTo(page + 1));
  pageNumber.addEventListener("change", () => {
    if (pageNumber.value && pageNumber.validity.valid) goTo(Number(pageNumber.value) - 1);
    else pageNumber.value = page + 1;
  });
  window.addEventListener("pagehide", halt);
  speech?.addEventListener("voiceschanged", refreshVoices);
  refreshVoices();
})();
