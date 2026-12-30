"use strict";

// These are full-vocabulary probabilities. Renormalizing the visible subset would
// change every derivative. Keep the pick first even when sampling chose a rare token.
function sensitivity(pick) {
  const identity = x => x.bytes?.join(",") ?? x.token;
  const rivals = (pick.top_logprobs || []).filter(x => identity(x) !== identity(pick));
  const items = [pick, ...rivals.slice(0, 2)];
  const p = items.map(x => Math.exp(x.logprob));
  const matrix = p.map((pi, i) => p.map((pj, j) => pi * (Number(i === j) - pj)));
  return { items, p, matrix, other: Math.max(0, 1 - p.reduce((sum, v) => sum + v, 0)) };
}

// Absolute positions keep the slider pinned as older entries leave the window.
function traceChannel(limit = 2048, offset = 0) {
  const rows = [];
  let last = offset;
  return {
    get first() { return Math.max(offset + 1, last - limit + 1); },
    get last() { return last; },
    at(i) { return i >= this.first && i <= last ? rows[(i - 1) % limit] : undefined; },
    append(entries) {
      for (const entry of entries) rows[last++ % limit] = entry;
    },
  };
}

if (typeof module !== "undefined") module.exports = { sensitivity, traceChannel };

function chatInspector(root, external = false) {
  const panel = root.querySelector(external ? "#request-inspect" : "#inspect");
  const toggle = root.querySelector("[data-inspect]");
  const find = sel => panel.querySelector(sel);
  find(".measure").innerHTML = `
    <div class="track">
      <button type="button" data-channel="reasoning_content" data-i18n="chat.thinking"></button>
      <button type="button" data-channel="content" data-i18n="monitor.answer"></button>
      <output dir="ltr"></output>
    </div>
    <input type="range" dir="ltr" data-i18n-aria-label="inspect.position">
    <div class="tokens" dir="ltr"></div>
    <h3 data-i18n="inspect.prob"></h3>
    <div class="distribution" dir="ltr"></div>
    <h3 data-i18n="inspect.jac"></h3>
    <p data-i18n="inspect.axes"></p>
    <div class="jacobian"></div>
    <p class="effect"></p>
    <details><summary dir="ltr">J = diag(p) − ppᵀ</summary><p data-i18n="inspect.method"></p></details>`;
  BTI18N.apply(panel);
  const slider = find("input"), context = find(".tokens"), result = find(".distribution");
  const t = (key, vars) => BTI18N.t("inspect." + key, vars);
  let channels, active, position, pending, frame, model, requestId;
  const name = i => "ABC"[i];
  const points = p => p > 0 && p < 1e-6 ? (p * 100).toExponential(2)
    : (100 * p).toLocaleString(BTI18N.tag, { maximumSignificantDigits: 4 });
  const pct = p => points(p) + "%";

  // A token can contain only part of a UTF-8 character.
  function label(x) {
    if (x.token.includes("�") && x.bytes) return x.bytes.map(b => b.toString(16).padStart(2, "0")).join(" ");
    return JSON.stringify(x.token).slice(1, -1).replaceAll(" ", "·");
  }

  function probabilities({ items, p, other }) {
    const rows = items.map((item, i) =>
      `<div><b>${name(i)}</b><code dir="auto">${chatEsc(label(item))}</code>`
      + `<span><i style="width:${100 * p[i]}%"></i></span><strong>${pct(p[i])}</strong></div>`);
    return rows.join("") + `<div><small>${t("rest")}</small><strong>${pct(other)}</strong></div>`;
  }

  function heatmap(matrix) {
    const cols = matrix.map((_, i) => `<th scope="col">${name(i)}</th>`).join("");
    const cell = v => {
      const color = v < 0 ? "var(--ember)" : "var(--olivine)";
      const value = Math.abs(v) < .0005 && v ? v.toExponential(1) : v.toFixed(3);
      return `<td style="background:color-mix(in srgb,${color} ${Math.abs(v) * 144}%,var(--surface))">${v > 0 ? "+" : ""}${value}</td>`;
    };
    const rows = matrix.map((row, i) => `<tr><th scope="row">${name(i)}</th>${row.map(cell).join("")}</tr>`);
    return `<table dir="ltr"><thead><tr><th>J</th>${cols}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
  }

  function draw() {
    updateControls();
    if (channels[active].last) drawToken();
  }

  function updateControls() {
    const channel = channels[active];
    find(".source").textContent = model;
    find(".empty").hidden = !!channel.last;
    find(".empty").textContent = t(model ? (pending ? "waiting" : "missing") : "start");
    find(".measure").hidden = !channel.last;
    if (!channel.last) return;
    for (const b of panel.querySelectorAll("[data-channel]")) {
      b.disabled = !channels[b.dataset.channel].last;
      b.setAttribute("aria-pressed", String(b.dataset.channel === active));
    }
  }

  function drawToken() {
    const channel = channels[active];
    const i = Math.min(channel.last, Math.max(channel.first, position ?? channel.last));
    slider.min = channel.first;
    slider.max = channel.last;
    slider.value = i;
    find("output").textContent = `${i} / ${channel.last}`;
    const buttons = [];
    for (let j = Math.max(channel.first, i - 5); j <= Math.min(channel.last, i + 5); ++j) {
      const x = channel.at(j);
      buttons.push(`<button type="button" data-at="${j}" aria-pressed="${i === j}">${chatEsc(label(x))}</button>`);
    }
    const focus = context.contains(document.activeElement) && document.activeElement.dataset.at;
    context.innerHTML = buttons.join("");
    if (focus) (find(`[data-at="${focus}"]`) || slider).focus({ preventScroll: true });
    const data = sensitivity(channel.at(i));
    result.innerHTML = probabilities(data);
    find(".jacobian").innerHTML = heatmap(data.matrix);
    const [p, q] = data.p;
    const increase = q * Math.expm1(.1);
    find(".effect").textContent = q == null ? "" : t("effect", { delta: points(p * increase / (1 + increase)) });
  }

  function reset() {
    channels = { reasoning_content: traceChannel(), content: traceChannel() };
    active = "reasoning_content";
    position = null;
    model = "";
    pending = false;
    context.textContent = result.textContent = find(".jacobian").textContent = find(".effect").textContent = "";
    draw();
  }

  function begin(body) {
    reset();
    if (panel.hidden) return;
    body.logprobs = true;
    body.top_logprobs = 3;
    model = body.model;
    pending = true;
    draw();
    const current = channels;
    return part => {
      if (current !== channels) return;
      pending = !!part;
      for (const key of Object.keys(current)) {
        if (!part?.[key]?.length) continue;
        current[key].append(part[key]);
        if (position == null) active = key;
      }
      if (!panel.hidden && !frame) frame = requestAnimationFrame(() => { frame = null; draw(); });
    };
  }

  // A poll replaces a bounded window. Keep absolute token positions and the
  // selected channel until the user chooses a different request.
  function snapshot(d) {
    if (requestId !== d.id) {
      requestId = d.id;
      reset();
    }
    model = d.model;
    for (const key of Object.keys(channels)) {
      const { total = 0, rows = [] } = d.inspection?.[key] || {};
      channels[key] = traceChannel(2048, total - rows.length);
      channels[key].append(rows);
    }
    if (!channels[active].last) active = channels.content.last ? "content" : "reasoning_content";
    draw();
  }

  slider.oninput = () => {
    position = +slider.value === channels[active].last ? null : +slider.value;
    draw();
  };
  panel.onclick = e => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.channel) {
      active = b.dataset.channel;
      position = channels[active].last;
    } else if (b.dataset.at) position = +b.dataset.at;
    draw();
  };
  reset();
  BTI18N.onChange(draw);
  return { begin, reset, snapshot, toggle() {
    panel.hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
    if (panel.hidden) toggle.focus();
    else draw();
  } };
}
