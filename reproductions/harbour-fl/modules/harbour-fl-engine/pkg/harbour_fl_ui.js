// Shared browser controller/view for the native harbour FL agents.

export function createHarbourFlUi(config) {
  let wasmAgent = null;
  let client = null;
  let running = false;
  let firstLine = true;
  let startAcknowledged = false;
  let startRequested = false;
  let statusReceived = false;
  let retryTimer = null;
  const seenEvents = new Set();
  let jobId = config.jobId || globalThis.__HARBOUR_FL_JOB_ID || "harbour-fl-demo";

  function appendOutput(message) {
    if (config.onLog) {
      config.onLog(message);
      return;
    }
    const output = document.getElementById("module-output");
    if (!output) return;
    const line = `[${config.label}] ${message}`;
    if (firstLine || !output.value || output.value.startsWith("Workflow module")) {
      output.value = line;
      firstLine = false;
    } else {
      output.value += `\n${line}`;
    }
    output.scrollTop = output.scrollHeight;
    console.log(line);
  }

  const percent = (value) => (Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "n/a");
  const decimal = (value) => (Number.isFinite(value) ? value.toFixed(4) : "n/a");
  const roundLabel = (value) => (Number.isInteger(value) ? value + 1 : "?");

  function parsePayload(frame) {
    if (typeof frame !== "string") return null;
    try {
      const message = JSON.parse(frame);
      if (message?.type === "et-agent-message" && typeof message.message === "string") {
        return JSON.parse(message.message);
      }
      return message;
    } catch {
      return null;
    }
  }

  function eventKey(message) {
    if (message.type === "harbour-fl-round") return `${message.type}:${message.job_id}:${message.round}`;
    if (message.type === "harbour-fl-update") {
      return `${message.type}:${message.job_id}:${message.round}:${message.client_id}:${message.status}`;
    }
    if (message.type === "harbour-fl-client-status") {
      return `${message.type}:${message.client_id}:${message.round}:${message.status}`;
    }
    if (message.type === "harbour-fl-coordinator-status") {
      const received = (message.received_clients ?? []).join(",");
      return `${message.type}:${message.round}:${message.status}:${received}`;
    }
    if (message.type === "harbour-fl-complete") return `${message.type}:${message.job_id}`;
    if (message.type === "harbour-fl-status") return `${message.type}:${message.job_id}:${message.status}`;
    if (message.type === "mlflow-ack") return `${message.type}:${message.event_id}:${message.status}`;
    return null;
  }

  function showClientStatus(message) {
    if (message.client_id !== config.clientId) return;
    statusReceived = true;
    config.onStatus?.(message);
    if (message.status === "dataset-loaded") {
      appendOutput(
        `native client ready: ${message.train_samples ?? "?"} training and ` +
          `${message.validation_samples ?? "?"} validation samples`,
      );
    } else if (message.status === "training") {
      appendOutput(`received global model; training round ${roundLabel(message.round)} locally`);
    } else if (message.status === "uploading-update") {
      appendOutput(`local training complete; uploading round ${roundLabel(message.round)} update`);
    } else if (message.status === "waiting") {
      const metrics = message.metrics ?? {};
      appendOutput(
        `update sent to coordinator: ${message.samples ?? "?"} samples, ` +
          `train accuracy ${percent(metrics.train_accuracy)}, ` +
          `validation accuracy ${percent(metrics.validation_accuracy)}`,
      );
    } else if (message.status === "failed") {
      appendOutput(`failed in round ${roundLabel(message.round)}: ${message.error ?? "unknown error"}`);
    }
  }

  function showCoordinatorStatus(message) {
    statusReceived = true;
    config.onStatus?.(message);
    const received = message.received_clients ?? [];
    if (message.status === "waiting-for-start") {
      appendOutput(`native coordinator ready; expecting ${message.expected_clients ?? 3} clients`);
    } else if (message.status === "run-started") {
      appendOutput("start command received; federated run started");
    } else if (message.status === "round-started") {
      appendOutput(`round ${roundLabel(message.round)}: global model published; waiting for three clients`);
    } else if (message.status === "waiting-for-clients") {
      appendOutput(
        `round ${roundLabel(message.round)}: received ${received.length}/${message.expected_clients} updates ` +
          `(${received.join(", ")})`,
      );
    } else if (message.status === "aggregating") {
      appendOutput(`round ${roundLabel(message.round)}: all updates received; running weighted FedAvg`);
    } else if (message.status === "evaluating") {
      appendOutput(`round ${roundLabel(message.round)}: evaluating the global model`);
    } else if (message.status === "round-completed") {
      const metrics = message.metrics ?? {};
      appendOutput(
        `round ${roundLabel(message.round)} complete: global accuracy ` +
          `${percent(metrics.global_test_accuracy)}, loss ${decimal(metrics.global_test_loss)}`,
      );
    } else if (message.status === "run-completed") {
      appendOutput(`run complete: accuracy ${percent(message.metrics?.accuracy)}`);
    } else if (message.status === "failed") {
      appendOutput("federated run failed; inspect native coordinator logs");
    }
  }

  function showMessage(message) {
    if (!message || typeof message !== "object") return;
    if (config.currentJob && jobId !== message.job_id) {
      const current = config.currentJob(message);
      if (current && current !== jobId) {
        jobId = current;
        seenEvents.clear();
        startRequested = false;
        startAcknowledged = false;
        statusReceived = false;
        retryTimer ??= setInterval(sendCommands, 2000);
      }
    }
    if (message.job_id !== jobId) return;
    const key = eventKey(message);
    if (key && seenEvents.has(key)) return;
    if (key) seenEvents.add(key);

    if (config.role === "client" && message.type === "harbour-fl-client-status") {
      showClientStatus(message);
      return;
    }
    if (config.role === "coordinator" && message.type === "harbour-fl-coordinator-status") {
      showCoordinatorStatus(message);
      return;
    }
    if (config.role === "client" && message.type === "harbour-fl-round") {
      appendOutput(`coordinator announced round ${roundLabel(message.round)}`);
      return;
    }
    if (config.role === "coordinator" && message.type === "harbour-fl-update") {
      appendOutput(
        `received round ${roundLabel(message.round)} update from ${message.client_id}: ` +
          `${message.samples ?? "?"} samples`,
      );
      return;
    }
    if (config.role === "coordinator" && message.type === "harbour-fl-status") {
      if (["accepted", "running", "completed", "already-started"].includes(message.status)) {
        startAcknowledged = true;
      }
      if (message.status === "accepted") appendOutput("browser start command accepted");
      else if (message.status === "already-started") appendOutput("the configured run has already started");
      return;
    }
    if (config.role === "coordinator" && message.type === "harbour-fl-complete") {
      appendOutput(`final model stored at /storage/${message.bucket}/${message.filename}`);
      return;
    }
    if (config.role === "coordinator" && message.type === "mlflow-ack") {
      appendOutput(`MLflow ${message.event_id ?? "event"}: ${message.status ?? "unknown"}`);
    }
  }

  function sleep(milliseconds) {
    return new Promise((resolve) => setTimeout(resolve, milliseconds));
  }

  async function waitForConnection() {
    for (let attempt = 0; attempt < 100; attempt++) {
      if (client?.get_state() === "connected" && client.get_agent_id()) return;
      await sleep(100);
    }
    throw new Error("timeout waiting for harbour FL WebSocket connection");
  }

  function sendCommands() {
    if (client?.get_state() !== "connected") return;
    if (!statusReceived) {
      client.send(
        JSON.stringify({
          type: "harbour-fl-command",
          schema_version: 1,
          action: "status",
          job_id: jobId,
          role: config.role,
          client_id: config.clientId,
        }),
      );
    }
    if (startRequested && !startAcknowledged) {
      client.send(
        JSON.stringify({
          type: "harbour-fl-command",
          schema_version: 1,
          action: "start",
          job_id: jobId,
        }),
      );
    }
    if (statusReceived && (!startRequested || startAcknowledged)) {
      clearInterval(retryTimer);
      retryTimer = null;
    }
  }

  async function init() {
    wasmAgent = await import("/modules/et-ws-wasm-agent/et_ws_wasm_agent.js");
    await wasmAgent.default();
  }

  async function run() {
    if (!wasmAgent) throw new Error(`${config.label} is not initialized`);
    if (running) return;
    firstLine = true;
    startAcknowledged = false;
    startRequested = config.role === "coordinator" && !config.manualStart;
    statusReceived = false;
    seenEvents.clear();
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = globalThis.__ET_WS_URL || `${protocol}//${window.location.host}/ws`;
    const wsConfig = new wasmAgent.WsClientConfig(wsUrl);
    // The page shell already owns the origin's retained identity. Every role
    // view needs a separate ephemeral identity so it cannot steal that session.
    wsConfig.use_retained_agent_id = false;
    client = new wasmAgent.WsClient(wsConfig);
    const connection = client;
    client.set_on_message((frame) => {
      if (connection !== client) return;
      const message = parsePayload(frame);
      if (message?.type === "et-connect-ack") config.onConnection?.("connected", message.agent_id);
      showMessage(message);
    });
    client.set_on_state_change((state) => {
      if (connection !== client) return;
      if (state !== "connected") config.onConnection?.(state);
      if (state === "connected") appendOutput("browser connected to the Edge Toolkit hub");
      if (state === "reconnecting") appendOutput("hub connection lost; reconnecting");
    });
    running = true;
    try {
      client.connect();
      await waitForConnection();
      config.onConnection?.("connected", client.get_agent_id());
      appendOutput(startRequested ? "requesting FL start" : "requesting native worker status");
      retryTimer = setInterval(sendCommands, 2000);
      sendCommands();
    } catch (error) {
      stop();
      throw error;
    }
  }

  function startTraining() {
    if (!running || config.role !== "coordinator" || startRequested) return;
    startRequested = true;
    retryTimer ??= setInterval(sendCommands, 2000);
    sendCommands();
  }

  function runAgain() {
    if (!config.currentJob || config.role !== "coordinator" || client?.get_state() !== "connected") return;
    client.send(JSON.stringify({
      type: "harbour-fl-command",
      schema_version: 1,
      action: "run-again",
      job_id: jobId,
    }));
  }

  function stop() {
    if (retryTimer !== null) clearInterval(retryTimer);
    retryTimer = null;
    if (client) client.disconnect();
    client = null;
    running = false;
    appendOutput("browser view stopped");
  }

  return { init, run, stop, startTraining, runAgain, isRunning: () => running };
}
