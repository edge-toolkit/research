import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import vm from "node:vm";

const sourceUrl = new URL("../../pkg/et_ws_zig_te_train1_worker.js", import.meta.url);
const source = await readFile(sourceUrl, "utf8");

async function worker(run, respond = () => "") {
  const sab = new SharedArrayBuffer(4096);
  const ctrl = new Int32Array(sab, 0, 4);
  const data = new Uint8Array(sab, 16);
  const messages = [];
  const memory = new WebAssembly.Memory({ initial: 1 });
  const self = { postMessage: (message) => messages.push(message) };
  const context = vm.createContext({
    self, TextEncoder, TextDecoder, Uint8Array, Int32Array, DataView,
    fetch: async (url) => ({ url }),
    WebAssembly: {
      instantiateStreaming: async (response, imports) => {
        assert.equal((await response).url, "model.wasm");
        return { instance: { exports: { memory, run: () => run(imports, memory) } } };
      },
    },
    Atomics: {
      store: Atomics.store, load: Atomics.load, notify: Atomics.notify,
      wait: () => {
        const payload = new TextDecoder().decode(data.subarray(0, ctrl[2]));
        const aux = new TextDecoder().decode(data.subarray(ctrl[2], ctrl[2] + ctrl[3]));
        const reply = respond(ctrl[1], payload, aux);
        const bytes = typeof reply === "string" ? new TextEncoder().encode(reply) : reply;
        data.set(bytes);
        ctrl[2] = bytes.length;
        ctrl[0] = 0;
      },
    },
  });
  vm.runInContext(source, context, { filename: fileURLToPath(sourceUrl) });
  const completion = self.onmessage({ data: { sab, wasmUrl: "model.wasm" } });
  return { completion, messages };
}

test("worker preserves binary downloads and bounds string and byte copies", async () => {
  const calls = [];
  const f = await worker(({ env }, memory) => {
    const bytes = new Uint8Array(memory.buffer);
    bytes.set(new TextEncoder().encode("blob:sample"));
    bytes.fill(99, 100, 110);
    assert.equal(env.js_get_file_bin(0, 11, 100, 2), 2);
    assert.deepEqual([...bytes.subarray(100, 103)], [0, 128, 99]);
    assert.equal(env.js_ws_get_agent_id(200, 3), 3);
    assert.equal(new TextDecoder().decode(bytes.subarray(200, 203)), "cli");
    assert.equal(env.js_ws_pop_response(200, 10), 0);
    env.js_put_file(0, 4, 5, 6);
    env.js_ws_connect(0, 11);
    env.js_ws_send(0, 11);
    env.js_log(0, 11);
    env.js_set_status(0, 11);
    env.js_ws_disconnect();
    env.js_sleep_ms(25);
    env.js_ws_get_state(200, 10);
    env.js_get_ws_url(200, 10);
    return 0;
  }, (type, payload, aux) => {
    calls.push({ type, payload, aux });
    if (type === 13) return Uint8Array.of(0, 128, 255);
    if (type === 4) return "client-1";
    return "";
  });
  await f.completion;
  assert.equal(f.messages[0].done, true);
  assert.equal(f.messages[0].ret, 0);
  assert.deepEqual(calls, [
    { type: 13, payload: "blob:sample", aux: "" },
    { type: 4, payload: "", aux: "" },
    { type: 5, payload: "", aux: "" },
    { type: 6, payload: "blob", aux: "sample" },
    { type: 1, payload: "blob:sample", aux: "" },
    { type: 2, payload: "blob:sample", aux: "" },
    { type: 9, payload: "blob:sample", aux: "" },
    { type: 10, payload: "blob:sample", aux: "" },
    { type: 8, payload: "", aux: "" },
    { type: 0, payload: "25", aux: "" },
    { type: 3, payload: "", aux: "" },
    { type: 11, payload: "", aux: "" },
  ]);
});

test("WASI stubs report unsupported file operations and initialize output fields", async () => {
  const f = await worker(({ wasi_snapshot_preview1: wasi }, memory) => {
    const view = new DataView(memory.buffer);
    view.setUint32(0, 99, true);
    view.setUint32(4, 99, true);
    assert.equal(wasi.args_sizes_get(0, 4), 0);
    assert.equal(view.getUint32(0, true), 0);
    assert.equal(view.getUint32(4, true), 0);
    assert.equal(wasi.fd_read(), 8);
    assert.equal(wasi.path_open(), 8);
    assert.equal(wasi.fd_close(), 0);
    assert.equal(wasi.fd_sync(), 0);
    assert.equal(wasi.clock_time_get(0, 0, 8), 0);
    assert.ok(view.getBigUint64(8, true) > 0n);
    assert.equal(wasi.random_get(32, 16), 0);
    return 0;
  });
  await f.completion;
});

test("worker reports a structured failure before propagating a WASI exit", async () => {
  const f = await worker(({ wasi_snapshot_preview1: wasi }) => wasi.proc_exit(7));
  await assert.rejects(f.completion, /wasm proc_exit\(7\)/);
  assert.equal(f.messages[0].ret, -1);
  assert.equal(f.messages[0].error.message, "wasm proc_exit(7)");
});
