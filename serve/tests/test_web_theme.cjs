"use strict";
/* Theme toggle: default dark, stored preference restore, click toggle, persistence, listener notification, and zero-FOUC script. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");
const web = f => fs.readFileSync(path.join(webDir, f), "utf8");

// index.html restores the stored theme before app.css paints.
const html = web("index.html");
const initIdx = html.indexOf("basalt-theme");
const cssIdx = html.indexOf('href="web/app.css"');
assert.ok(initIdx > 0 && cssIdx > initIdx, "index.html must restore basalt-theme before loading app.css");

function boot(stored) {
  const store = stored ? { "basalt-theme": stored } : {};
  const attrs = {};
  const handlers = {};
  const bar = { innerHTML: "", addEventListener(k, fn) { handlers[k] = fn; }, contains: () => false, querySelector: () => null };
  const enCtx = { window: {} };
  vm.runInNewContext(web("i18n-en.js"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;
  const ctx = {
    console,
    CSS: { escape: x => x },
    localStorage: { getItem: k => store[k] ?? null, setItem(k, v) { store[k] = String(v); } },
    BTLock: { key: () => "" },
    BTI18N: { t: k => en.strings[k] || k, onChange() {} },
    document: {
      documentElement: {
        getAttribute: k => attrs[k] ?? null,
        setAttribute(k, v) { attrs[k] = String(v); },
      },
      activeElement: null,
      addEventListener() {},
    },
  };
  vm.runInNewContext(web("topbar.js") + "\nglobalThis.BTBar = BTBar;", ctx);
  ctx.BTBar.init(bar, "console");
  ctx.BTBar.update({ live: { state: "idle", slots: {} }, engine: {}, models: [] });
  return { ctx, bar, attrs, store, handlers };
}

// 1. Default theme is dark; button offers switching to Light.
{
  const { ctx, bar, attrs, store, handlers } = boot(null);
  assert.equal(ctx.BTBar.theme(), "dark");
  assert.ok(bar.innerHTML.includes('data-act="theme"'));
  assert.ok(bar.innerHTML.includes(">Light<"));
  assert.ok(bar.innerHTML.includes('src="web/mark.svg"'));

  const seen = [];
  ctx.BTBar.onThemeChange(t => seen.push(t));
  handlers.click({ target: { closest: () => ({ dataset: { act: "theme" }, getAttribute: () => null, disabled: false }) } });
  assert.equal(ctx.BTBar.theme(), "light");
  assert.equal(attrs["data-theme"], "light");
  assert.equal(store["basalt-theme"], "light");
  assert.deepEqual(seen, ["light"]);
  assert.ok(bar.innerHTML.includes(">Dark<"));

  // Invalid theme values are ignored.
  ctx.BTBar.setTheme("neon");
  assert.equal(ctx.BTBar.theme(), "light");
  assert.deepEqual(seen, ["light"]);
}

// 2. Stored light preference restores on boot.
{
  const { ctx, bar } = boot("light");
  assert.equal(ctx.BTBar.theme(), "light");
  assert.ok(bar.innerHTML.includes(">Dark<"));
}

console.log("Web theme toggle: passed");
