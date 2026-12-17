import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import vm from "node:vm";

const project = new URL("../../", import.meta.url);
const enginePath = "modules/harbour-fl-engine/pkg/harbour_fl_ui.js";

async function fixture({ connected = true, identity = "browser-view", output = true, jobId, wsUrl } = {}) {
  const clients = [];
  const intervals = new Map();
  const opened = [];
  const logs = [];
  const element = { value: "Workflow module loading", scrollTop: 0, scrollHeight: 100 };
  let timer = 0;
  let sleeps = 0;
  class WsClientConfig {
    constructor(url) { this.url = url; }
  }
  class WsClient {
    messages = [];
    constructor(config) { this.config = config; clients.push(this); }
    set_on_message(callback) { this.onMessage = callback; }
    set_on_state_change(callback) { this.onState = callback; }
    connect() { this.state = connected ? "connected" : "connecting"; }
    get_state() { return this.state; }
    get_agent_id() { return identity; }
    send(value) { this.messages.push(JSON.parse(value)); }
    disconnect() { this.state = "disconnected"; }
  }
  const context = vm.createContext({
    console: { log: (value) => logs.push(value) },
    document: { getElementById: () => output ? element : null },
    window: { location: { protocol: "https:", host: "demo.test" }, open: (...args) => opened.push(args) },
    __HARBOUR_FL_JOB_ID: jobId, __ET_WS_URL: wsUrl,
    setTimeout: (callback) => { sleeps++; callback(); },
    setInterval: (callback) => { intervals.set(++timer, callback); return timer; },
    clearInterval: (id) => intervals.delete(id),
  });
  const wasm = new vm.SyntheticModule(["default", "WsClient", "WsClientConfig"], function () {
    this.setExport("default", async () => {});
    this.setExport("WsClient", WsClient);
    this.setExport("WsClientConfig", WsClientConfig);
  }, { context });
  await wasm.link(() => { throw new Error("Unexpected WASM dependency"); });
  await wasm.evaluate();
  const modules = new Map();
  async function load(path) {
    if (modules.has(path)) return modules.get(path);
    const url = new URL(path, project);
    const module = new vm.SourceTextModule(await readFile(url, "utf8"), {
      context, identifier: url.href,
      importModuleDynamically: (specifier) => {
        assert.equal(specifier, "/modules/et-ws-wasm-agent/et_ws_wasm_agent.js");
        return wasm;
      },
    });
    modules.set(path, module);
    await module.link(async (specifier) => {
      assert.equal(specifier, "/modules/@edge-toolkit/harbour-fl-engine/harbour_fl_ui.js");
      return load(enginePath);
    });
    return module;
  }
  async function api(path = enginePath) {
    const module = await load(path);
    if (module.status !== "evaluated") await module.evaluate();
    return module.namespace;
  }
  const deliver = (message) =>
    clients.at(-1).onMessage(JSON.stringify({ job_id: jobId || "harbour-fl-demo", ...message }));
  const tick = () => { for (const callback of [...intervals.values()]) callback(); };
  return { api, clients, intervals, opened, logs, element, deliver, tick, context, sleeps: () => sleeps };
}

test("client view uses its own identity, requests status and stops retries after a matching reply", async () => {
  const f = await fixture();
  const ui = (await f.api()).createHarbourFlUi({ role: "client", clientId: "vessel_2", label: "client 2" });
  await assert.rejects(ui.run(), /not initialized/);
  await ui.init();
  await ui.run();
  await ui.run();
  assert.equal(f.clients.length, 1);
  const client = f.clients[0];
  assert.equal(client.config.url, "wss://demo.test/ws");
  assert.equal(client.config.use_retained_agent_id, false);
  assert.deepEqual(client.messages, [{ type: "harbour-fl-command", schema_version: 1, action: "status",
    job_id: "harbour-fl-demo", role: "client", client_id: "vessel_2" }]);
  f.deliver({ type: "harbour-fl-client-status", client_id: "vessel_1", status: "training" });
  f.tick();
  assert.equal(client.messages.length, 2);
  f.deliver({ type: "harbour-fl-client-status", client_id: "vessel_2", status: "dataset-loaded",
    train_samples: 8, validation_samples: 2 });
  f.tick();
  assert.equal(f.intervals.size, 0);
  assert.match(f.element.value, /8 training and 2 validation/);
  for (const status of ["training", "uploading-update", "waiting", "failed"]) {
    f.deliver({ type: "harbour-fl-client-status", client_id: "vessel_2", round: 0, status,
      samples: 8, metrics: { train_accuracy: 0.75, validation_accuracy: 0.5 }, error: "device failed" });
  }
  f.deliver({ type: "harbour-fl-round", round: 1 });
  assert.match(f.element.value, /75.0%/);
  assert.match(f.element.value, /device failed/);
  assert.match(f.element.value, /announced round 2/);
  ui.stop();
  assert.equal(ui.isRunning(), false);
  assert.equal(client.state, "disconnected");
});

test("coordinator retries independently until both status and start acknowledgement arrive", async () => {
  const f = await fixture({ jobId: "run-1", wsUrl: "ws://custom.test/ws" });
  const ui = (await f.api()).createHarbourFlUi({ role: "coordinator", clientId: null, label: "coordinator" });
  await ui.init();
  await ui.run();
  const client = f.clients[0];
  assert.equal(client.config.url, "ws://custom.test/ws");
  assert.deepEqual(client.messages.map((value) => value.action), ["status", "start"]);
  f.deliver({ type: "harbour-fl-status", status: "accepted" });
  f.tick();
  assert.equal(client.messages.at(-1).action, "status");
  f.deliver({ type: "harbour-fl-coordinator-status", status: "waiting-for-start", expected_clients: 3 });
  f.tick();
  assert.equal(f.intervals.size, 0);
  f.deliver({ type: "harbour-fl-status", status: "already-started" });
  assert.match(f.element.value, /the configured run has already started/);
  for (const status of ["run-started", "round-started", "waiting-for-clients", "aggregating", "evaluating",
    "round-completed", "run-completed", "failed"]) {
    f.deliver({ type: "harbour-fl-coordinator-status", status, round: 0, received_clients: ["vessel_1"],
      expected_clients: 3, metrics: { global_test_accuracy: 0.8, global_test_loss: 0.25, accuracy: 0.8 } });
  }
  f.deliver({ type: "harbour-fl-update", client_id: "vessel_1", round: 0, samples: 12 });
  f.deliver({ type: "harbour-fl-complete", bucket: "coordinator", filename: "final.pt" });
  f.deliver({ type: "mlflow-ack", event_id: "event-1", status: "logged" });
  client.onState("connected");
  client.onState("reconnecting");
  assert.match(f.element.value, /80.0%, loss 0.2500/);
  assert.match(f.element.value, /received 1\/3 updates/);
  assert.match(f.element.value, /\/storage\/coordinator\/final.pt/);
  assert.match(f.element.value, /event-1: logged/);
  assert.match(f.element.value, /reconnecting/);
  ui.stop();
});

test("views ignore foreign and malformed traffic and deduplicate repeated events", async () => {
  const f = await fixture();
  const ui = (await f.api()).createHarbourFlUi({ role: "client", clientId: "vessel_1", label: "client" });
  await ui.init();
  await ui.run();
  const before = f.element.value;
  f.deliver({ type: "unrelated" });
  for (const value of [null, 42, "not JSON", "null", "[]"]) f.clients[0].onMessage(value);
  assert.equal(f.element.value, before);
  const message = { type: "harbour-fl-round", job_id: "harbour-fl-demo", round: 2 };
  f.deliver({ ...message, job_id: "other" });
  assert.equal(f.element.value, before);
  f.clients[0].onMessage(JSON.stringify({ type: "et-agent-message", message: JSON.stringify(message) }));
  f.deliver(message);
  assert.equal((f.element.value.match(/announced round 3/g) || []).length, 1);
  ui.stop();
});

test("connection timeout or missing identity cleans up instead of sending commands", async () => {
  for (const options of [{ connected: false }, { identity: "" }]) {
    const f = await fixture(options);
    const ui = (await f.api()).createHarbourFlUi({ role: "client", clientId: "vessel_1", label: "client" });
    await ui.init();
    await assert.rejects(ui.run(), /timeout waiting/);
    assert.equal(f.sleeps(), 100);
    assert.equal(ui.isRunning(), false);
    assert.equal(f.clients[0].state, "disconnected");
    assert.deepEqual(f.clients[0].messages, []);
    assert.equal(f.intervals.size, 0);
  }
});

test("client and coordinator entry points delegate the browser lifecycle", async () => {
  const f = await fixture();
  const client = await f.api("modules/harbour-fl-client/pkg/et_ws_harbour_fl_client.js");
  assert.equal(client.is_running(), false);
  client.stop();
  await assert.rejects(client.default(), /was not configured/);
  await assert.rejects(client.run(), /not initialized/);
  assert.throws(() => client.configure({}), /requires clientId/);
  client.configure({ clientId: "vessel_1", label: "one" });
  await client.default();
  assert.throws(() => client.configure({ clientId: "vessel_2", label: "two" }), /already initialized/);
  await client.run();
  assert.equal(client.is_running(), true);
  client.stop();
  const coordinator = await f.api("modules/harbour-fl-coordinator/pkg/et_ws_harbour_fl_coordinator.js");
  await coordinator.default();
  await coordinator.run();
  assert.equal(coordinator.is_running(), true);
  coordinator.stop();
  assert.equal(coordinator.is_running(), false);
});

test("MLflow launcher uses the configured URL and opens an isolated browser tab", async () => {
  const f = await fixture();
  const api = await f.api("modules/harbour-fl-mlflow/pkg/et_ws_harbour_fl_mlflow.js");
  await api.default();
  assert.match(f.element.value, /http:\/\/127.0.0.1:5000\//);
  f.context.__HARBOUR_FL_MLFLOW_URL = "https://tracking.test/";
  api.run();
  assert.deepEqual(f.opened, [["https://tracking.test/", "_blank", "noopener,noreferrer"]]);
  api.stop();
  assert.equal(api.is_running(), false);
});
