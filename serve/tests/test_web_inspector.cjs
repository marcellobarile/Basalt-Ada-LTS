"use strict";
const assert = require("node:assert/strict");
const { sensitivity, traceChannel } = require("../web/inspector.js");

const token = (token, p) => ({ token, bytes: [...Buffer.from(token)], logprob: Math.log(p) });
const a = token("a", .4), b = token(" b", .3), c = token("c", .2), d = token("d", .05);
const row = { ...a, top_logprobs: [a, b, c] };
const { items, matrix, other } = sensitivity(row);
assert.deepEqual(items.map(x => x.token), ["a", " b", "c"]);
assert.ok(Math.abs(other - .1) < 1e-12);
assert.deepEqual(sensitivity({ ...d, top_logprobs: [a, b, c] }).items.map(x => x.token), ["d", "a", " b"]);
assert.equal(sensitivity({ ...a, top_logprobs: [] }).matrix[0][0], .24);

// Perturb each logit with the omitted vocabulary still in the denominator.
const logits = [...items.map(x => x.logprob), Math.log(.1)];
function probability(i, j, step) {
  const weights = logits.map((z, k) => Math.exp(z + (j === k ? step : 0)));
  return weights[i] / weights.reduce((sum, w) => sum + w, 0);
}
matrix.forEach((values, i) => values.forEach((v, j) => {
  const h = 1e-5, derivative = (probability(i, j, h) - probability(i, j, -h)) / (2 * h);
  assert.ok(Math.abs(v - derivative) < 1e-9);
}));
const split = { ...b, token: "�", bytes: [128] };
assert.equal(sensitivity({ ...split, top_logprobs: [split, { ...split, bytes: [129] }] }).items.length, 2);
const channel = traceChannel(2);
channel.append([a, b]);
channel.append([c]);
assert.equal(channel.first, 2);
assert.equal(channel.last, 3);
assert.equal(channel.at(2), b);
assert.equal(channel.at(3), c);
assert.equal(channel.at(1), undefined);

// Drive the inspector with the same per-channel chunks as chat completions.
const vm = require("node:vm"), fs = require("node:fs");
const nodes = new Map(), frames = [];
function node(key) {
  if (!nodes.has(key)) nodes.set(key, {
    hidden: true, querySelector: node, querySelectorAll: () => [], contains: () => false,
    focus() {}, setAttribute() {},
  });
  return nodes.get(key);
}
const scope = {
  BTI18N: { tag: "en", onChange() {}, apply() {}, t: (key, vars) => vars?.delta || key },
  document: {}, chatEsc: s => s.replaceAll("<", "&lt;"),
  requestAnimationFrame: fn => frames.push(fn),
};
vm.runInNewContext(fs.readFileSync(require.resolve("../web/inspector.js"), "utf8"), scope);
const inspector = scope.chatInspector(node("root")), body = { model: "fixture" };
assert.equal(inspector.begin(body), undefined);
assert.deepEqual(body, { model: "fixture" });
inspector.toggle();
const capture = inspector.begin(body);
assert.deepEqual(body, { model: "fixture", logprobs: true, top_logprobs: 3 });
capture({ reasoning_content: [row, row], content: [] });
frames.shift()();
assert.equal(node("output").textContent, "2 / 2");
assert.equal(node(".effect").textContent, "1.223");
const choose = dataset => node("#inspect").onclick({ target: { closest: () => ({ dataset }) } });
choose({ at: "1" });
capture({ content: [{ ...row, token: "<tag>" }] });
capture(null);
frames.shift()();
assert.equal(node("output").textContent, "1 / 2");
choose({ channel: "content" });
assert.match(node(".tokens").innerHTML, /&lt;tag>/);
assert.equal(node("output").textContent, "1 / 1");
inspector.reset();
capture({ content: [row] });
assert.equal(frames.length, 0);
assert.equal(node(".measure").hidden, true);

const external = scope.chatInspector(node("root"), true);
external.toggle();
external.snapshot({ id: "one", model: "fixture", inspection: {
  reasoning_content: { total: 2050, rows: [row, row] }, content: { total: 1, rows: [row] },
} });
assert.equal(node("output").textContent, "2050 / 2050");
assert.equal(node("input").min, 2049);
external.snapshot({ id: "two", model: "fixture" });
assert.equal(node(".measure").hidden, true);
