import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import vm from "node:vm";

const sourceUrl = new URL("../../pkg/et_ws_zig_te_train1.js", import.meta.url);
const source = await readFile(sourceUrl, "utf8");

async function fixture(stored = null) {
  const timers = new Map();
  const sockets = [];
  const workers = [];
  const fetches = [];
  let nextTimer = 0;
  class Socket {
    readyState = 1;
    sent = [];
    constructor(url) {
      this.url = url;
      sockets.push(this);
    }
    send(value) {
      this.sent.push(JSON.parse(value));
    }
    close() {
      this.readyState = 3;
      this.onclose?.();
    }
  }
  class Worker {
    constructor(url) {
      this.url = url;
      workers.push(this);
    }
    postMessage(message) {
      this.message = message;
    }
    terminate() {
      this.terminated = true;
    }
  }
  const context = vm.createContext({
    URL, SharedArrayBuffer, Int32Array, Uint8Array, TextEncoder, TextDecoder, Atomics,
    Worker, WebSocket: Socket,
    console: { log() {}, error() {} },
    location: { protocol: "https:", host: "example.test" },
    localStorage: { getItem: () => stored, setItem: (_key, value) => { stored = value; } },
    document: { getElementById: () => null },
    fetch: async (url, options) => {
      fetches.push({ url, options });
      return { arrayBuffer: async () => Uint8Array.of(0, 128, 255).buffer };
    },
    setTimeout: (callback, delay) => {
      timers.set(++nextTimer, { callback, delay });
      return nextTimer;
    },
    clearTimeout: (id) => timers.delete(id),
    setInterval: () => ++nextTimer,
    clearInterval() {},
  });
  const module = new vm.SourceTextModule(source, {
    context, identifier: sourceUrl.href,
    initializeImportMeta: (meta) => { meta.url = sourceUrl.href; },
  });
  await module.link(() => { throw new Error("Unexpected import"); });
  await module.evaluate();

  async function request(type, payload = "", aux = "") {
    const { sab } = workers.at(-1).message;
    const ctrl = new Int32Array(sab, 0, 4);
    const data = new Uint8Array(sab, 16);
    const encoded = new TextEncoder().encode(payload);
    const extra = new TextEncoder().encode(aux);
    data.set(encoded);
    data.set(extra, encoded.length);
    ctrl.set([1, type, encoded.length, extra.length]);
    for (let attempts = 0; ctrl[0] !== 0 && attempts < 100; attempts++) {
      const item = [...timers].find(([, timer]) => timer.delay === 0);
      if (item) {
        timers.delete(item[0]);
        item[1].callback();
      }
      await Promise.resolve();
    }
    assert.equal(ctrl[0], 0, `Host did not answer request ${type}`);
    return Uint8Array.from(data.subarray(0, ctrl[2]));
  }
  const text = async (type, payload, aux) => new TextDecoder().decode(await request(type, payload, aux));
  return { api: module.namespace, workers, sockets, fetches, request, text };
}

test("model choice uses explicit, stored and default precedence", async () => {
  const { api } = await fixture("proxyless");
  assert.equal(api.activeModel("mbv2"), "mbv2");
  assert.equal(api.activeModel("invalid"), "proxyless");
  const fallback = await fixture("invalid");
  assert.equal(fallback.api.activeModel(), "mcunet");
  await api.default();
});

test("host handshake, protocol filtering, local work and shutdown", async () => {
  const f = await fixture();
  let controller;
  const replies = [];
  const started = f.api.run({ ui: false, onReady: (value) => { controller = value; },
    onReply: (_raw, value) => replies.push(value) });
  assert.equal(f.api.is_running(), true);
  const duplicate = f.api.run({ ui: false });
  assert.equal(f.workers.length, 1);
  assert.match(f.workers[0].message.wasmUrl, /mcunet\.wasm\?v=/);
  await f.text(1, "wss://example.test/ws");
  const socket = f.sockets[0];
  socket.onopen();
  assert.equal(socket.sent[0].type, "et-connect");
  socket.onmessage({ data: JSON.stringify({ type: "et-connect-ack", agent_id: "client-1" }) });
  assert.equal(await f.text(3), "connected");
  assert.equal(await f.text(4), "client-1");
  assert.equal(await f.text(11), "wss://example.test/ws");
  socket.onmessage({ data: '{"type":"et-response"}' });
  socket.onmessage({ data: '{"type":"train","label":1}' });
  assert.equal(await f.text(5), '{"type":"train","label":1}');
  assert.equal(await f.text(5), "");
  await f.text(2, '{"type":"ready"}');
  await Promise.all([started, duplicate]);
  assert.equal(replies[0].type, "ready");
  assert.equal(socket.sent.length, 1, "Local results must not be forwarded to the server");
  await f.text(2, '{"type":"et-list-agents"}');
  assert.equal(socket.sent.at(-1).type, "et-list-agents");
  controller.submit({ type: "infer", url: "blob:sample" });
  assert.deepEqual(JSON.parse(await f.text(5)), { type: "infer", url: "blob:sample" });
  assert.deepEqual(await f.request(13, "blob:sample"), Uint8Array.of(0, 128, 255));
  assert.equal(f.fetches.at(-1).url, "blob:sample");
  await f.text(6, "/storage/result", "contents");
  const upload = f.fetches.at(-1);
  assert.equal(upload.url, "/storage/result");
  assert.equal(upload.options.method, "PUT");
  assert.equal(upload.options.body, "contents");
  await f.text(9, "message");
  await f.text(10, "ready");
  f.api.stop();
  assert.equal(JSON.parse(await f.text(5)).type, "shutdown");
  await f.text(8);
  assert.equal(await f.text(3), "disconnected");
  f.workers[0].onmessage({ data: { done: true, ret: 0 } });
  assert.equal(f.api.is_running(), false);
  assert.equal(f.workers[0].terminated, true);
});

test("worker startup errors reject the run and clear session state", async () => {
  const f = await fixture();
  const result = f.api.run({ ui: false });
  const rejection = assert.rejects(result, /compile failed/);
  f.workers[0].onerror({ message: "compile failed", filename: "model.wasm", lineno: 2, colno: 3 });
  await rejection;
  assert.equal(f.api.is_running(), false);
});
