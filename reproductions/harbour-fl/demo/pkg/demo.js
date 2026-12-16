import { createHarbourFlUi } from "/modules/@edge-toolkit/harbour-fl-engine/harbour_fl_ui.js";

import { explorer, resultsView } from "./results.js";

const again = document.querySelector("#again");
let runNumber = 0;
let restartTimeout;
const save = document.querySelector("#export");
const results = new Map();
const panels = new Map();
const analysis = explorer(results, panels);
const connected = new Set();
const ready = new Set();
let started = false;
const start = document.querySelector("#start");
const summary = document.querySelector("#summary");
const clock = new Intl.DateTimeFormat("en-GB", { timeStyle: "medium" });
const phases = {
  "dataset-loaded": "Data ready",
  "waiting-for-start": "Ready",
  "run-started": "Starting",
  "round-started": "Model published",
  "waiting-for-clients": "Collecting updates",
  aggregating: "Averaging updates",
  evaluating: "Evaluating",
  "round-completed": "Round complete",
  "run-completed": "Training complete",
  training: "Training locally",
  "uploading-update": "Uploading",
  waiting: "Update sent",
  failed: "Failed",
};

function currentJob(message) {
  if (!["harbour-fl-coordinator-status", "harbour-fl-client-status"].includes(message.type)) return;
  const match = /^harbour-fl-grid-([1-9][0-9]*)$/.exec(message.job_id);
  if (!match) return;
  const number = Number(match[1]);
  if (!Number.isSafeInteger(number) || number < runNumber) return;
  if (number > runNumber) {
    runNumber = number;
    clearTimeout(restartTimeout);
    restartTimeout = null;
    document.querySelector("#runNumber").textContent = "Run " + number;
    if (number > 1) {
      started = true;
      summary.textContent = "Starting run " + number + "…";
      document.querySelector("dialog").close();
      again.hidden = save.hidden = true;
      results.clear();
      analysis.refresh();
      ready.clear();
      for (const panel of panels.values()) panel.reset();
    }
  }
  return message.job_id;
}

function updateReady() {
  again.disabled = connected.size !== 4 || Boolean(restartTimeout);
  start.hidden = started;
  if (started) return;
  start.disabled = ready.size !== 4 || connected.size !== 4;
  summary.textContent = start.disabled ? "Connecting agents…" : "3 / 3 clients ready";
}

function panel(label, clientId) {
  const card = document.querySelector("#panel").content.firstElementChild.cloneNode(true);
  const log = card.querySelector("ol");
  const state = card.querySelector(".state");
  const id = card.querySelector("code");
  const progress = card.querySelector("progress");
  card.querySelector("h2").textContent = label;
  log.setAttribute("aria-label", label + " activity");
  document.querySelector("main").append(card);

  const key = clientId || "coordinator";
  card.dataset.agent = key;
  const view = resultsView(card, Boolean(clientId), (round) => analysis.open(key, round));
  const toggle = card.querySelector(".toggle");
  const detail = card.querySelector(".results");
  const scores = card.querySelector(".scores");
  scores.textContent = clientId ? "Waiting for local validation" : "Waiting for global evaluation";
  toggle.onclick = () => {
    const follow = log.hidden && !log.dataset.opened;
    log.hidden = !log.hidden;
    detail.hidden = !log.hidden;
    toggle.setAttribute("aria-pressed", String(!log.hidden));
    toggle.textContent = log.hidden ? "Activity" : "Results";
    if (follow) {
      log.scrollTop = log.scrollHeight;
      log.dataset.opened = "yes";
    }
  };

  panels.set(key, {
    label,
    reset() {
      if (!log.hidden) toggle.click();
      delete log.dataset.opened;
      log.replaceChildren();
      view.reset();
      detail.scrollTop = 0;
      progress.value = 0;
      card.querySelector(".round").textContent = "0 / " + progress.max;
      card.querySelector(".phase").textContent = "Preparing worker";
    },
    showRound(round) {
      if (!log.hidden) toggle.click();
      view.select(round);
      detail.scrollTop = 0;
    },
  });

  function onLog(message) {
    const follow = !log.hidden && log.scrollHeight - log.scrollTop - log.clientHeight < 4;
    const row = document.createElement("li");
    const time = document.createElement("time");
    time.textContent = clock.format(new Date());
    row.append(time, message);
    log.append(row);
    if (follow) log.scrollTop = log.scrollHeight;
  }

  function onStatus(message) {
    const { status, round, train_samples, validation_samples } = message;
    if (status === "dataset-loaded" && !results.has(key)) {
      scores.textContent = train_samples + " training · " + validation_samples + " validation samples";
    }
    if (message.results?.length > (results.get(key)?.length ?? 0)) {
      results.set(key, message.results);
      view.update(message.results);
      analysis.refresh();
      save.hidden = false;
    }
    ready.add(label);
    if (status !== "dataset-loaded" && status !== "waiting-for-start") started = true;
    updateReady();
    card.querySelector(".phase").textContent = phases[status] ?? status;
    if (Number.isInteger(round)) progress.value = round + 1;
    if (status === "run-completed") {
      progress.value = progress.max;
      again.hidden = !runNumber;
    }
    card.querySelector(".round").textContent = progress.value + " / " + progress.max;
    if (!clientId && started) summary.textContent = card.querySelector(".phase").textContent;
    if (status === "failed") summary.textContent = label + " failed";
  }

  function onConnection(status, agentId) {
    if (agentId) connected.add(label);
    else connected.delete(label);
    updateReady();
    id.textContent = agentId || "—";
    state.textContent = agentId ? "Live" : status;
    state.classList.toggle("live", Boolean(agentId));
  }

  return createHarbourFlUi({
    manualStart: true,
    currentJob,
    jobId: "harbour-fl-grid",
    role: clientId ? "client" : "coordinator",
    clientId,
    label,
    onLog,
    onStatus,
    onConnection,
  });
}

const coordinator = panel("Coordinator", null);
const clients = [1, 2, 3].map((n) => panel("Client " + n, "vessel_" + n));
const views = [coordinator, ...clients];

start.onclick = () => {
  started = true;
  updateReady();
  summary.textContent = "Requesting training…";
  coordinator.startTraining();
};

again.onclick = () => {
  again.disabled = true;
  summary.textContent = "Preparing fresh workers…";
  restartTimeout = setTimeout(() => {
    restartTimeout = null;
    summary.textContent = "Restart pending. Check the launcher or retry.";
    updateReady();
  }, 30000);
  coordinator.runAgain();
};

save.onclick = () => {
  const payload = JSON.stringify(Object.fromEntries(results), null, 2);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([payload], { type: "application/json" }));
  link.download = "harbour-fl-run-" + runNumber + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

try {
  await Promise.all(views.map((view) => view.init()));
  for (const view of views) await view.run();
} catch (error) {
  for (const view of views) view.stop();
  summary.textContent = error.message + " · Reload to retry";
  start.disabled = true;
}
