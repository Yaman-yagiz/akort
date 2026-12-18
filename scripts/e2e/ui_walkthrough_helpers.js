// Akort UI walkthrough: helpers injected into the page (scripts/e2e/ui_walkthrough.py).
// Placeholders such as __KEYS__ are filled in on the Python side from the i18n dictionary.
(() => {
  if (window.__qa) return;
  const perf = (window.__qaPerf = { lcp: null, cls: 0, longTasks: 0, longTaskMs: 0 });
  const observe = (type, fn) => {
    try { new PerformanceObserver((l) => l.getEntries().forEach(fn)).observe({ type, buffered: true }); }
    catch (e) {}
  };
  observe('largest-contentful-paint', (e) => { perf.lcp = e.startTime; });
  observe('layout-shift', (e) => { if (!e.hadRecentInput) perf.cls += e.value; });
  observe('longtask', (e) => { perf.longTasks += 1; perf.longTaskMs += e.duration; });

  const KEYS = new Set(__KEYS__);
  const NS = new Set(__NS__);
  const OTHER = { tr: new Set(__EN_ONLY__), en: new Set(__TR_ONLY__) };
  const RAW = new Set(__RAW__);
  const TR_HINT = /(^|\s)(icin|degil|bulunamadi|olustur|olusturun|Kapat|Vazgec|Menuyu|gecersiz|gerekli|yetkiniz|zaten|bekleniyor|Lutfen|hata)(\s|$|[.,:])/i;
  const EN_HINT = /(^|\s)(Filter options|Clear|Loading|Required|not found|Cancel|Close)(\s|$)/;
  const Q = (window.__qa = {});

  Q.norm = (s) => (s || '').replace(/\s+/g, ' ').trim();
  Q.visible = (el) => {
    if (!el || el.nodeType !== 1 || !el.getClientRects().length) return false;
    const s = getComputedStyle(el);
    if (s.visibility === 'hidden' || s.display === 'none') return false;
    // The content of a closed <details> is not painted (Chrome: content-visibility) but
    // it has a box; innerText returns empty. The buttons in the new training wizard's closed
    // "Calisma onizlemesi" panel used to count as "unnamed control".
    const closed = el.closest('details:not([open])');
    if (closed && !el.closest('summary')) return false;
    if (typeof el.checkVisibility === 'function' && !el.checkVisibility({ contentVisibilityAuto: true })) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  Q.desc = (el) => {
    if (!el || el.nodeType !== 1) return String(el);
    const cls = (typeof el.className === 'string' ? el.className : '').split(/\s+/).slice(0, 3).join('.');
    const role = el.getAttribute('role') ? `[role=${el.getAttribute('role')}]` : '';
    const label = el.getAttribute('aria-label') ? `[aria-label="${el.getAttribute('aria-label')}"]` : '';
    const txt = Q.norm(el.innerText || (el.type === 'password' ? '' : el.value) || '').slice(0, 40);
    return `${el.tagName.toLowerCase()}${role}${label}${cls ? '.' + cls : ''}${txt ? ' "' + txt + '"' : ''}`;
  };
  Q.dialogs = () => [...document.querySelectorAll('[role=dialog]')].filter(Q.visible);
  Q.dialogOpen = () => Q.dialogs().length > 0;
  Q.root = () => { const d = Q.dialogs(); return d.length ? d[d.length - 1] : document; };
  Q.scopeOf = (within) =>
    within === 'dialog' ? Q.root() : within ? document.querySelector(within) || document : document;

  Q.find = (text, opts = {}) => {
    const sel = opts.sel || 'button,a,[role=tab],[role=option],[role=switch],[role=radio],label,summary';
    const root = Q.scopeOf(opts.within);
    const t = Q.norm(text).toLowerCase();
    let best = null, bestScore = 0;
    for (const el of root.querySelectorAll(sel)) {
      if (!Q.visible(el)) continue;
      if (!opts.within && !opts.allowDialog && Q.dialogOpen() && !el.closest('[role=dialog]')) continue;
      const raw = opts.aria
        ? el.getAttribute('aria-label') || el.getAttribute('title') || ''
        : el.innerText || el.textContent || '';
      const txt = Q.norm(raw).toLowerCase();
      let score = 0;
      if (txt === t) score = 3;
      else if (!opts.exact && txt.startsWith(t)) score = 2;
      else if (!opts.exact && t.length > 3 && txt.includes(t)) score = 1;
      if (score > bestScore) { bestScore = score; best = el; }
    }
    return best;
  };
  Q.exists = (text, opts = {}) => !!Q.find(text, opts);
  Q.pick = (el) => {
    if (!el) return null;
    el.scrollIntoView({ block: 'center', inline: 'nearest' });
    const r = el.getBoundingClientRect();
    Q._picked = el;
    return {
      x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height,
      disabled: !!(el.disabled || el.getAttribute('aria-disabled') === 'true'),
      desc: Q.desc(el),
    };
  };
  Q.control = (labelText, within) => {
    const root = Q.scopeOf(within);
    const t = Q.norm(labelText).toLowerCase();
    const labels = [...root.querySelectorAll('label')].filter(Q.visible);
    const clean = (l) => Q.norm(l.textContent).replace(/\*$/, '').trim().toLowerCase();
    const lab = labels.find((l) => clean(l) === t) || labels.find((l) => clean(l).startsWith(t));
    if (!lab) return null;
    if (lab.htmlFor) return document.getElementById(lab.htmlFor);
    return lab.querySelector('input,textarea,button,[role=switch]');
  };
  Q.option = (text) => {
    const t = Q.norm(text).toLowerCase();
    const opts = [...document.querySelectorAll('[role=listbox] [role=option]')].filter(Q.visible)
      .filter((o) => o.getAttribute('aria-disabled') !== 'true');
    return opts.find((o) => Q.norm(o.innerText).toLowerCase() === t)
      || opts.find((o) => Q.norm(o.innerText).toLowerCase().includes(t)) || null;
  };
  Q.optionTexts = () => [...document.querySelectorAll('[role=listbox] [role=option]')]
    .filter(Q.visible).map((o) => Q.norm(o.innerText));
  Q.setValue = (el, value) => {
    if (!el) return false;
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
    return true;
  };
  Q.active = () => Q.desc(document.activeElement);
  Q.primaryButtons = (within) => [...Q.scopeOf(within).querySelectorAll('footer button, button')]
    .filter(Q.visible).map((b) => ({ text: Q.norm(b.innerText) || b.getAttribute('aria-label') || '', disabled: b.disabled }));
  Q.buttonState = (text, within) => {
    const b = Q.find(text, { within, sel: 'button', exact: true }) || Q.find(text, { within, sel: 'button' });
    return b ? { found: true, disabled: !!b.disabled } : { found: false };
  };
  Q.textPresent = (text) => Q.norm(document.body.innerText).toLowerCase().includes(Q.norm(text).toLowerCase());

  Q.tabsInfo = (inDialog) => {
    const root = inDialog ? Q.root() : document;
    const tl = [...root.querySelectorAll('[role=tablist]')]
      .filter((t) => Q.visible(t) && (inDialog || !t.closest('[role=dialog]')))[0];
    if (!tl) return null;
    const more = tl.querySelector('button[aria-expanded]');
    return {
      more: more ? { expanded: more.getAttribute('aria-expanded') === 'true', label: Q.norm(more.innerText) } : null,
      tabs: [...tl.querySelectorAll('[role=tab]')].map((t) => ({
        label: Q.norm(t.innerText), selected: t.getAttribute('aria-selected') === 'true',
      })),
    };
  };
  Q.tabEl = (label, inDialog) => {
    const root = inDialog ? Q.root() : document;
    return [...root.querySelectorAll('[role=tablist] [role=tab]')]
      .find((t) => Q.visible(t) && Q.norm(t.innerText) === label && (inDialog || !t.closest('[role=dialog]'))) || null;
  };
  Q.moreEl = (inDialog) => {
    const root = inDialog ? Q.root() : document;
    return [...root.querySelectorAll('[role=tablist] button[aria-expanded]')].find(Q.visible) || null;
  };
  Q.tabPanelText = () => {
    const tl = [...document.querySelectorAll('[role=tablist]')].find((t) => Q.visible(t) && !t.closest('[role=dialog]'));
    if (!tl) return null;
    let n = tl.nextElementSibling, text = '';
    while (n) { if (Q.visible(n)) text += ' ' + (n.innerText || ''); n = n.nextElementSibling; }
    return Q.norm(text).length;
  };

  Q.fullHeight = () => {
    let extra = 0;
    for (const el of document.querySelectorAll('main *, [role=dialog], [role=dialog] *, body > div > div')) {
      if (el.clientHeight < 120) continue;
      const s = getComputedStyle(el);
      if ((s.overflowY === 'auto' || s.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 2) {
        extra = Math.max(extra, el.scrollHeight - el.clientHeight);
      }
    }
    return Math.max(document.documentElement.scrollHeight, innerHeight + extra);
  };

  // ---- contrast ----
  const parse = (c) => {
    if (!c) return null;
    let m = c.match(/^rgba?\(([^)]+)\)$/);
    if (m) { const p = m[1].split(/[\s,\/]+/).filter(Boolean).map(parseFloat); return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1]; }
    m = c.match(/^color\(srgb ([^)]+)\)$/);
    if (m) { const p = m[1].split(/[\s\/]+/).filter(Boolean).map(parseFloat); return [p[0] * 255, p[1] * 255, p[2] * 255, p.length > 3 ? p[3] : 1]; }
    return null;
  };
  const blend = (top, bottom) => {
    const a = top[3] + bottom[3] * (1 - top[3]);
    if (a === 0) return [0, 0, 0, 0];
    return [0, 1, 2].map((i) => (top[i] * top[3] + bottom[i] * bottom[3] * (1 - top[3])) / a).concat([a]);
  };
  const lum = (c) => {
    const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]);
  };
  const hex = (c) => '#' + c.slice(0, 3).map((v) => Math.round(v).toString(16).padStart(2, '0')).join('');
  const background = (el) => {
    const layers = []; let node = el, opacity = 1;
    while (node && node.nodeType === 1) {
      const s = getComputedStyle(node);
      if (s.backgroundImage && s.backgroundImage !== 'none') return null;
      const c = parse(s.backgroundColor);
      if (c && c[3] > 0) { layers.push(c); if (c[3] >= 1) break; }
      opacity *= parseFloat(s.opacity || '1');
      node = node.parentElement;
    }
    let result = [255, 255, 255, 1];
    for (let i = layers.length - 1; i >= 0; i -= 1) result = blend(layers[i], result);
    return { color: result, opacity };
  };
  Q.contrast = (scope, limit = 900) => {
    const out = { checked: 0, failing: 0, failingNormal: 0, samples: [], tiny: 0, tinySamples: [] };
    const walker = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT);
    const seen = new Set();
    while (walker.nextNode() && out.checked < limit) {
      const el = walker.currentNode.parentElement;
      if (!el || seen.has(el) || !Q.norm(walker.currentNode.nodeValue)) continue;
      seen.add(el);
      if (!Q.visible(el) || el.closest('svg,script,style')) continue;
      // Decorative and invisible text is not measured: the "#" link in a guide heading
      // counted as 1:1 while aria-hidden and at opacity 0 (it only appears on hover).
      if (el.closest('[aria-hidden=true]')) continue;
      let faded = false;
      for (let node = el; node && node !== document.body; node = node.parentElement) {
        if (parseFloat(getComputedStyle(node).opacity) === 0) { faded = true; break; }
      }
      if (faded) continue;
      const s = getComputedStyle(el);
      const size = parseFloat(s.fontSize), weight = parseInt(s.fontWeight, 10) || 400;
      const bg = background(el);
      const fg = parse(s.color);
      if (!bg || !fg) continue;
      out.checked += 1;
      const disabled = !!el.closest('[disabled],[aria-disabled=true]');
      const text = Q.norm(el.innerText).slice(0, 50);
      if (size < 11 && out.tiny < 1e9) { out.tiny += 1; if (out.tinySamples.length < 5) out.tinySamples.push(`${size}px "${text}"`); }
      const fgc = blend([fg[0], fg[1], fg[2], fg[3] * bg.opacity], bg.color);
      const l1 = lum(fgc), l2 = lum(bg.color);
      const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
      const large = size >= 24 || (size >= 18.66 && weight >= 700);
      const need = large ? 3 : 4.5;
      if (ratio < need && !disabled) {
        out.failing += 1;
        if (!large) out.failingNormal += 1;
        out.samples.push({ ratio: Math.round(ratio * 100) / 100, need, size, fg: hex(fgc), bg: hex(bg.color), text, el: Q.desc(el).slice(0, 90) });
      }
    }
    out.samples.sort((a, b) => a.ratio - b.ratio);
    out.samples = out.samples.slice(0, 8);
    return out;
  };

  const accName = (el) => {
    const aria = el.getAttribute('aria-label');
    if (aria && aria.trim()) return aria;
    const by = el.getAttribute('aria-labelledby');
    if (by) { const t = by.split(/\s+/).map((id) => document.getElementById(id)?.innerText || '').join(' '); if (t.trim()) return t; }
    const txt = Q.norm(el.innerText || '');
    if (txt) return txt;
    if (el.title) return el.title;
    if (el.id) { const l = document.querySelector(`label[for="${CSS.escape(el.id)}"]`); if (l && Q.norm(l.innerText)) return l.innerText; }
    const wrap = el.closest('label'); if (wrap && Q.norm(wrap.innerText)) return wrap.innerText;
    if (el.placeholder) return el.placeholder;
    const img = el.querySelector('img[alt]'); if (img && img.alt) return img.alt;
    return '';
  };
  const keyLike = (s) => {
    const out = [];
    for (const m of s.matchAll(/\b([a-z][a-zA-Z0-9]*(?:\.[a-zA-Z0-9_-]+)+)\b/g)) {
      const k = m[1], first = k.split('.')[0];
      if (KEYS.has(k) || (NS.has(first) && (k.split('.').length >= 3 || s.trim() === k))) out.push(k);
    }
    return out;
  };

  Q.audit = (cfg) => {
    const scope = cfg.scope === 'dialog' ? Q.root() : document.body;
    const vw = innerWidth;
    const res = { title: document.title, path: location.pathname + location.search, lang: document.documentElement.lang };
    const leaves = [];
    const walker = document.createTreeWalker(scope, NodeFilter.SHOW_TEXT);
    const seen = new Set();
    while (walker.nextNode()) {
      const el = walker.currentNode.parentElement;
      if (!el || seen.has(el) || !Q.norm(walker.currentNode.nodeValue)) continue;
      seen.add(el);
      if (el.closest('script,style,noscript') || !Q.visible(el)) continue;
      const own = Q.norm([...el.childNodes].filter((c) => c.nodeType === 3).map((c) => c.nodeValue).join(' '));
      if (own) leaves.push([el, own]);
    }
    const isData = (el) => !!el.closest('pre,code,td,[data-qa-data],h1');
    const chrome = (el) => !!el.closest('button,label,th,[role=tab],[role=alert],nav,header,[role=dialog] h2,.label-caps,[role=option]');
    res.rawKeys = []; res.otherLang = []; res.rawStatus = []; res.suspicious = []; res.langHints = [];
    const other = OTHER[cfg.lang] || new Set();
    for (const [el, t] of leaves) {
      if (cfg.userName && t === cfg.userName) continue;
      if (!el.closest('code')) for (const k of keyLike(t)) res.rawKeys.push({ key: k, el: Q.desc(el).slice(0, 80) });
      // A value inside code (e.g. quantization `none`) is not UI text.
      if (t.length >= 4 && other.has(t) && !el.closest('code')) res.otherLang.push({ text: t.slice(0, 80), el: Q.desc(el).slice(0, 80) });
      if (RAW.has(t)) res.rawStatus.push({ text: t, el: Q.desc(el).slice(0, 80) });
      if (!isData(el) && /(\bundefined\b|\bNaN\b|\[object Object\]|Invalid Date|\{\{)/.test(t)) res.suspicious.push({ text: t.slice(0, 80), el: Q.desc(el).slice(0, 80) });
      if (chrome(el)) {
        if (cfg.lang === 'en' && TR_HINT.test(t)) res.langHints.push({ text: t.slice(0, 100), el: Q.desc(el).slice(0, 80) });
        if (cfg.lang === 'tr' && EN_HINT.test(t)) res.langHints.push({ text: t.slice(0, 100), el: Q.desc(el).slice(0, 80) });
      }
    }
    res.attrIssues = [];
    for (const el of scope.querySelectorAll('[aria-label],[title],[placeholder]')) {
      for (const attr of ['aria-label', 'title', 'placeholder']) {
        const v = Q.norm(el.getAttribute(attr) || '');
        if (!v) continue;
        const keys = keyLike(v);
        const leak = (v.length >= 4 && other.has(v)) || (cfg.lang === 'en' ? TR_HINT.test(v) : EN_HINT.test(v));
        if (keys.length || leak) res.attrIssues.push({ attr, value: v.slice(0, 80), kind: keys.length ? 'raw-key' : 'other-lang', el: Q.desc(el).slice(0, 70) });
      }
    }
    // Overflow: page-level horizontal scroll + elements that leave the viewport.
    res.docOverflowPx = Math.max(0, document.documentElement.scrollWidth - vw);
    const offenders = [];
    for (const el of scope.querySelectorAll('*')) {
      if (offenders.length >= 8) break;
      const r = el.getBoundingClientRect();
      if (r.right <= vw + 1 || r.width === 0 || r.left >= vw || !Q.visible(el)) continue;
      let clipped = false, a = el.parentElement;
      while (a && a !== document.body) {
        const s = getComputedStyle(a);
        if (['hidden', 'auto', 'scroll', 'clip'].includes(s.overflowX) && a.getBoundingClientRect().right <= vw + 1) { clipped = true; break; }
        a = a.parentElement;
      }
      if (clipped || (el.parentElement && offenders.some((o) => o.node.contains(el)))) continue;
      offenders.push({ node: el, px: Math.round(r.right - vw), el: Q.desc(el).slice(0, 90) });
    }
    res.overflow = offenders.map(({ px, el }) => ({ px, el }));
    const trunc = [...scope.querySelectorAll('.truncate,.line-clamp-1,.line-clamp-2,.line-clamp-3')]
      .filter((el) => Q.visible(el) && (el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 2));
    res.truncated = { count: trunc.length, withoutTitle: trunc.filter((el) => !el.title && !el.closest('[title]')).length,
      samples: trunc.slice(0, 6).map((el) => Q.norm(el.innerText).slice(0, 60)) };
    res.unnamed = [...scope.querySelectorAll('button,a[href],[role=button],input:not([type=hidden]),textarea,[role=tab],[role=switch],[role=combobox]')]
      .filter((el) => Q.visible(el) || (el.tagName === 'INPUT' && el.closest('label') && Q.visible(el.closest('label'))))
      // The selector alone could not identify the button: the start of the HTML is written too.
      .filter((el) => !Q.norm(accName(el))).slice(0, 12).map((el) => `${Q.desc(el).slice(0, 90)} ${el.outerHTML.slice(0, 200)}`);
    const writeLabels = (cfg.writeLabels || []).map((w) => w.toLowerCase());
    res.writeControls = [...scope.querySelectorAll('button,a')].filter(Q.visible)
      .filter((el) => !el.disabled)
      .map((el) => Q.norm(el.innerText || el.getAttribute('aria-label') || '').toLowerCase())
      // Word boundary: "promoted 0" (a counter) used to count as the "promote" write button.
      .filter((t) => t && writeLabels.some((w) => t === w || (t.startsWith(w) && !/[\p{L}\p{N}]/u.test(t.charAt(w.length)))));
    res.alerts = [...scope.querySelectorAll('[role=alert]')].filter(Q.visible).map((el) => ({
      tone: /danger/.test(el.className) ? 'danger' : /warn/.test(el.className) ? 'warn' : /ok/.test(el.className) ? 'ok' : 'info',
      text: Q.norm(el.innerText).slice(0, 220),
    }));
    res.busy = [...document.querySelectorAll('[aria-busy=true]')].filter(Q.visible).length;
    res.skeletons = [...document.querySelectorAll('.animate-pulse')].filter(Q.visible).length;
    res.h1 = [...document.querySelectorAll('h1')].filter(Q.visible).map((h) => Q.norm(h.innerText).slice(0, 80));
    res.dialogs = Q.dialogs().length;
    res.contrast = cfg.contrast ? Q.contrast(scope) : null;
    res.domNodes = document.getElementsByTagName('*').length;
    res.textLength = Q.norm(scope.innerText || '').length;
    res.text = Q.norm(scope.innerText || '').slice(0, cfg.textLimit || 1200);
    return res;
  };

  // Secrets (API token, HF token) must not get into screenshots: blur the visible elements.
  Q.maskSecrets = () => {
    const secret = /(dvt_|hf_)[A-Za-z0-9_-]{8,}/;
    let masked = 0;
    for (const el of document.querySelectorAll('input,textarea')) {
      if (secret.test(el.value || '')) { el.style.filter = 'blur(6px)'; masked += 1; }
    }
    for (const el of document.querySelectorAll('code,pre,span,p,td,div')) {
      if (!el.children.length && secret.test(el.textContent || '')) { el.style.filter = 'blur(6px)'; masked += 1; }
    }
    return masked;
  };

  Q.focusState = () => {
    const el = document.activeElement;
    if (!el || el === document.body) return { el: 'body', indicator: false, region: 'body' };
    const s = getComputedStyle(el);
    const outline = s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) > 0;
    const shadow = s.boxShadow && s.boxShadow !== 'none';
    const region = el.closest('[role=dialog]') ? 'dialog' : el.closest('aside') ? 'sidebar'
      : el.closest('main > header') ? 'topbar' : el.closest('main') ? 'main' : 'other';
    return { el: Q.desc(el).slice(0, 90), indicator: !!(outline || shadow), outline: s.outlineStyle, region,
      focusVisible: el.matches(':focus-visible') };
  };
})();

window.__qa_confirm_mismatch = () => {
  const d = __qa.root();
  const input = d.querySelector('input');
  if (!input) return { found: false };
  __qa.setValue(input, 'wrong-name-qa');
  return new Promise((resolve) => setTimeout(() => {
    const buttons = [...d.querySelectorAll('footer button')].filter(__qa.visible);
    const confirm = buttons[buttons.length - 1];
    const error = d.querySelector('p.text-danger');
    resolve({ found: true, confirmDisabled: !!(confirm && confirm.disabled),
      mismatchMessage: error ? __qa.norm(error.innerText) : null });
  }, 250));
};
