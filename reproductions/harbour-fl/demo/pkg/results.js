const percent = (value) => Number.isFinite(value) ? (value * 100).toFixed(2) + "%" : "—";
const decimal = (value) => Number.isFinite(value) ? value.toFixed(4) : "—";
const sum = (values) => values.reduce((total, value) => total + value, 0);

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function matrixTable({ labels, matrix }, split, rates = false) {
  const table = document.createElement("table");
  const totals = matrix.map(sum);
  const counts = labels.map((_, i) => sum(matrix.map((row) => row[i])));
  table.createCaption().textContent = split + " confusion matrix";
  const heading = table.createTHead().insertRow();
  for (const label of ["Actual ↓", ...labels, "Total"]) {
    const th = element("th", label);
    th.scope = "col";
    heading.append(th);
  }
  const body = table.createTBody();
  for (const [i, label] of labels.entries()) {
    const row = body.insertRow();
    const th = element("th", label);
    th.scope = "row";
    row.append(th);
    for (const [j, count] of matrix[i].entries()) {
      const cell = row.insertCell();
      cell.textContent = rates ? (totals[i] ? (100 * count / totals[i]).toFixed(1) + "%" : "—") : count;
      cell.title = label + " predicted as " + labels[j] + " · " + count;
      const shade = count / Math.max(totals[i], 1);
      cell.className = i === j ? "correct" : "missed";
      cell.style.setProperty("--shade", String(0.08 + shade * 0.9));
    }
    row.insertCell().textContent = totals[i];
  }
  const footer = table.createTFoot().insertRow();
  footer.append(element("th", "Predicted"));
  for (const count of counts) footer.insertCell().textContent = count;
  footer.insertCell().textContent = "N=" + sum(totals);
  return table;
}

function chart(records, key, selected, select) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 240 60");
  svg.setAttribute("role", "img");
  const values = records.map((r) => r.metrics[key]);
  const min = Math.min(...values);
  const max = Math.max(...values);
  svg.setAttribute("aria-label", "Accuracy by round " + values.map(percent).join(", "));
  const points = values.map((v, i) => [6 + 25 * i, max === min ? 30 : 53 - 46 * (v - min) / (max - min)]);
  const line = document.createElementNS(svg.namespaceURI, "polyline");
  line.setAttribute("points", points.join(" "));
  const area = document.createElementNS(svg.namespaceURI, "polygon");
  area.setAttribute("points", [[points[0][0], 60], ...points, [points.at(-1)[0], 60]].join(" "));
  svg.append(area, line);
  for (const [i, [x, y]] of points.entries()) {
    const dot = document.createElementNS(svg.namespaceURI, "circle");
    dot.setAttribute("cx", x);
    dot.setAttribute("cy", y);
    dot.setAttribute("r", selected === i ? 5 : 3);
    const title = document.createElementNS(svg.namespaceURI, "title");
    title.textContent = "Round " + (i + 1) + " · " + percent(values[i]);

    dot.classList.toggle("current", selected === i);
    const target = document.createElementNS(svg.namespaceURI, "rect");
    target.setAttribute("x", x - 12);
    target.setAttribute("width", 24);
    target.setAttribute("height", 60);
    target.setAttribute("fill", "transparent");
    target.append(title);
    target.onclick = () => select(i);
    svg.append(target);

    svg.append(dot);
  }
  return svg;
}

export function resultsView(card, client, inspect) {
  const find = (selector) => card.querySelector(selector);
  const split = client ? "Validation" : "Global test";
  const key = client ? "validation_accuracy" : "global_test_accuracy";
  const scores = find(".scores");
  const trend = find(".trend");
  let selected = null;
  let records = [];

  function render(index) {
    const record = records[index];
    const m = record.metrics;
    const duration = client ? m.training_seconds : m.round_work_seconds;
    find(".timing").textContent = (client ? "Training " : "Round time ") + duration.toFixed(2) + " s";
    find(".selected").textContent = "Round " + (record.round + 1);
    find(".back").disabled = index === 0;
    find(".next").disabled = index === records.length - 1;
    find(".latest").disabled = selected === null;
    const fields = [
      [split + " accuracy", percent(m[key])],
      [split + " loss", decimal(client ? m.validation_loss : m.global_test_loss)],
      ["Macro F1", decimal(client ? m.validation_macro_f1 : m.global_test_macro_f1)],
    ];
    if (client) {
      fields.push(["Train accuracy", percent(m.train_accuracy)], ["Train loss", decimal(m.train_loss)]);
    } else {
      fields.push(["Mean validation", percent(m.mean_client_validation_accuracy)],
        ["Clients", m.participating_clients + " / 3"]);
    }
    scores.replaceChildren();
    for (const [name, value] of fields) {
      const row = document.createElement("div");
      row.append(element("span", name), element("strong", value));
      scores.append(row);
    }
    const values = records.map((r) => r.metrics[key]);
    trend.replaceChildren(element("span", "Accuracy · " + percent(Math.min(...values)) + " – " +
      percent(Math.max(...values))), chart(records, key, index, select));
    find(".matrix").replaceChildren(matrixTable(record, split), element("small", "Rows actual · columns predicted"));
  }

  function select(index) {
    selected = index;
    render(index ?? records.length - 1);
  }

  find(".back").onclick = () => select((selected ?? records.length - 1) - 1);
  find(".next").onclick = () => select(selected + 1);
  find(".latest").onclick = () => select(null);
  find(".inspect").onclick = () => inspect(selected ?? records.length - 1);
  return {
    select,
    reset() {
      records = [];
      selected = null;
      for (const button of find(".toolbar").querySelectorAll("button")) button.disabled = true;
      find(".selected").textContent = "No results yet";
      for (const selector of [".trend", ".timing", ".matrix", ".scores"]) find(selector).replaceChildren();
    },
    update(results) {
      records = results;
      find(".inspect").disabled = false;
      select(selected);
    },
  };
}

// The evaluation curve and the matrix refer to the same split. The dashed
// curve is provided for context and has no separate confusion matrix.
function accuracyPlot(rows, series, round, choose) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 440 184");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Accuracy across rounds. Select a round using the numbered buttons.");
  function draw(name, attributes, text) {
    const node = document.createElementNS(svg.namespaceURI, name);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    svg.append(node);
    return node;
  }
  const values = rows.flatMap(({ metrics }) => series.map(([key]) => metrics[key])).filter(Number.isFinite);
  const lower = Math.min(0.95, Math.floor(Math.min(...values) * 20) / 20);
  const x = (i) => 56 + i * 40;
  const y = (v) => 15 + 134 * (1 - v) / (1 - lower);
  for (let j = 0; j <= 4; j++) {
    const value = 1 - (1 - lower) * j / 4;
    draw("line", { x1: 48, x2: 430, y1: y(value), y2: y(value), stroke: "#d7dfe2" });
    draw("text", { x: 42, y: y(value) + 4, "text-anchor": "end" }, +(value * 100).toFixed(2) + "%");
  }
  draw("rect", { x: x(round) - 15, y: 4, width: 30, height: 176, rx: 6, fill: "#e4bb7040" });
  for (const [key, , color] of series) {
    const points = rows.filter((r) => Number.isFinite(r.metrics[key])).map((r) => [x(r.round), y(r.metrics[key])]);
    draw("polyline", { points: points.join(" "), style: "stroke:" + color });
    for (const [cx, cy] of points) draw("circle", { cx, cy, r: cx === x(round) ? 6 : 4,
      style: "fill:" + color, stroke: "white", "stroke-width": 1.5 });
  }
  for (const row of rows) {
    const i = row.round;
    draw("text", { x: x(i), y: 173, "text-anchor": "middle" }, String(i + 1));
    const hit = draw("rect", { x: x(i) - 20, y: 0, width: 40, height: 184, fill: "transparent" });
    const title = document.createElementNS(svg.namespaceURI, "title");
    const labels = series.map(([k, name]) => name + " " + percent(row.metrics[k]));
    title.textContent = ["Round " + (i + 1), ...labels].join(" · ");
    hit.append(title);
    hit.onclick = () => choose(i);
  }
  return svg;
}

export function explorer(results, panels) {
  const find = (selector) => document.querySelector(selector);
  const dialog = find("dialog");
  const agents = find("#agents");
  const rounds = find("#rounds");
  const units = find("#units");
  let key;
  let round;
  let rates = false;

  function choose(index) {
    if (!results.get(key)?.[index]) return;
    round = index;
    refresh();
  }

  function open(agent, index) {
    key = agent;
    dialog.dataset.agent = key;
    if (!agents.childElementCount) {
      for (const [id, panel] of panels) {
        const button = element("button", panel.label);
        button.value = id;
        button.onclick = () => open(id, round);
        agents.append(button);
      }
      for (let i = 0; i < 10; i++) {
        const button = element("button", i + 1);
        button.setAttribute("aria-label", "Round " + (i + 1));
        button.onclick = () => choose(i);
        rounds.append(button);
      }
    }
    if (!dialog.open) dialog.showModal();
    choose(index);
  }

  function refresh() {
    find("#explore").hidden = !results.size;
    if (!dialog.open) return;
    const rows = results.get(key);
    const record = rows[round];
    const client = key !== "coordinator";
    const split = client ? "Validation" : "Global test";
    const series = [
      [client ? "validation_accuracy" : "global_test_accuracy", split, "var(--accent)"],
      client ? ["train_accuracy", "Training", "#51616e"] :
        ["mean_client_validation_accuracy", "Mean client validation", "#51616e"],
    ];
    for (const button of agents.children) {
      button.disabled = !results.get(button.value)?.[round];
      button.setAttribute("aria-pressed", String(button.value === key));
    }
    Array.from(rounds.children).forEach((button, i) => {
      button.disabled = !rows[i];
      button.setAttribute("aria-pressed", String(i === round));
    });
    find("#focusRound").textContent = "Round " + (round + 1);
    find("#legend").replaceChildren(...series.map(([metric, label, color]) => {
      const item = element("span", label + " ");
      item.style.color = color;
      item.append(element("strong", percent(record.metrics[metric])));
      return item;
    }));
    find("#plot").replaceChildren(accuracyPlot(rows, series, round, choose));
    const m = record.metrics;
    const previous = rows[round - 1]?.metrics[series[0][0]];
    const change = 100 * (m[series[0][0]] - previous);
    const delta = Number.isFinite(change) ? (change > 0 ? "+" : "") + change.toFixed(2) + " pp" : "—";
    const fields = [
      ["Change vs prior round", delta],
      [split + " loss", decimal(client ? m.validation_loss : m.global_test_loss)],
      ["Macro F1", decimal(client ? m.validation_macro_f1 : m.global_test_macro_f1)],
    ];
    find("#stats").replaceChildren(...fields.map(([label, value]) => {
      const item = element("div", label);
      item.append(element("strong", value));
      return item;
    }));
    const total = sum(record.matrix.map(sum));
    const correct = sum(record.matrix.map((row, i) => row[i]));
    find("#heatmap").replaceChildren(matrixTable(record, split, rates));
    find("#outcomes").replaceChildren(
      element("b", correct + " correct · " + (total - correct) + " incorrect"),
      element("div", "Rows show actual classes and columns show predictions. " +
        (rates ? "Each row is normalised separately. Totals are counts." : "Shading shows the share of each row.")),
    );
    find("#apply").disabled = Array.from(panels.keys()).some((id) => !results.get(id)?.[round]);
  }

  find("#explore").onclick = () => {
    const id = results.has("coordinator") ? "coordinator" : results.keys().next().value;
    open(id, results.get(id).length - 1);
  };
  find("#close").onclick = () => dialog.close();
  find("#apply").onclick = () => {
    for (const panel of panels.values()) panel.showRound(round);
    dialog.close();
  };
  units.onclick = (event) => {
    if (event.target === units) return;
    rates = event.target === units.lastElementChild;
    for (const button of units.children) button.setAttribute("aria-pressed", String(button === event.target));
    refresh();
  };
  dialog.onkeydown = (event) => {
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      choose(round + (event.key === "ArrowLeft" ? -1 : 1));
    }
  };
  return { open, refresh };
}
