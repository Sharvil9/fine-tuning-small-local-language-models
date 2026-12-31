"use strict";
const $ = id => document.getElementById(id);
const state = {mode: "diagnostic", job: null, config: null, pending: false, dirty: false};
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const seconds = n => Number.isFinite(n) ? `${n.toFixed(2)} s` : "—";
const pct = n => `${(n * 100).toFixed(2)}%`;
const pretty = x => JSON.stringify(x, null, 2);
async function api(path, body) {
  const response = await fetch(path, body === undefined ? {cache: "no-store", signal: AbortSignal.timeout(30000)} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body), signal: AbortSignal.timeout(30000)
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `HTTP ${response.status}`);
  return value;
}
function slots(values) {
  if (!values.length) return node("p", "No slot occurrences", "no-slots");
  const table = node("table", undefined, "slots");
  const head = node("tr");
  head.append(node("th", "SLOT LABEL"), node("th", "VERBATIM VALUE")); table.append(head);
  values.forEach(slot => {const tr = node("tr"); tr.append(node("td", slot.name), node("td", slot.value)); table.append(tr);});
  return table;
}
function details(title, content) {
  const d = node("details"); d.append(node("summary", title), content); return d;
}
function prediction(container, condition) {
  container.replaceChildren();
  if (!condition) {container.append(node("p", "Enter a command to inspect a real prediction.", "empty")); return;}
  if (condition.error) container.append(node("p", condition.error, "error"));
  const r = condition.result;
  if (!r) {container.append(node("p", `${condition.phase} · ${state.config.variants[condition.variant].name}`, "empty")); return;}
  const v = r.views[state.mode], raw = r.views.strict;
  const badges = node("div", undefined, "badges");
  badges.append(node("span", `Raw JSON ${raw.json_valid ? "valid" : "invalid"}`, `badge ${raw.json_valid ? "pass" : "fail"}`));
  badges.append(node("span", `View validator ${v.valid ? "accepted" : "rejected"}`, `badge ${v.valid ? "pass" : "fail"}`));
  if (v.fence_treated) badges.append(node("span", "Single fence removed", "badge"));
  container.append(badges, node("div", "EXTRACTED INTENT", "intent-label"));
  container.append(node("div", v.parsed ? v.parsed.intent : "Unavailable", "intent"));
  if (v.parsed) container.append(slots(v.parsed.slots));
  if (v.errors.length) container.append(node("p", v.errors.join(" · "), "error"));
  if (r.generation_error) container.append(node("p", r.generation_error, "error"));
  const timing = node("dl", undefined, "timings");
  [["Generation", seconds(r.elapsed_seconds)], ["Load model", seconds(r.load_seconds)],
    ["Verify assets", seconds(r.verification_seconds)], ["Whole condition", seconds(r.condition_seconds)],
    ["Generated tokens", r.generation_tokens ?? "—"], ["Finish reason", r.finish_reason]].forEach(([label, value]) => {
      const div = node("div"); div.append(node("dt", label), node("dd", String(value))); timing.append(div);
    });
  container.append(timing);
  const reference = r.reference_scores?.[state.mode];
  container.append(node("p", reference ?
    `${reference.joint_exact ? "Matches" : "Differs from"} user-provided reference · intent ${reference.intent_correct ? "matches" : "differs"} · ${reference.missing_slots} missing / ${reference.extra_slots} extra slot occurrences.` :
    "Semantic correctness: unscored. No reference was supplied.", "semantic"));
  container.append(details("Raw model response · unchanged", node("pre", r.output)));
  const identity = node("div", undefined, "identity");
  [r.shared.model.repo, `Revision ${r.shared.model.revision}`,
    r.adapter ? `Adapter ${r.adapter.path}` : "No adapter · pretrained condition",
    `Adapter tensors verified: ${r.adapter_tensors_verified}`,
    `Adapter SHA-256: ${r.adapter?.weights_sha256 ?? "none"}`,
    `Worker PID: ${r.worker_pid}`, `Prompt: ${r.shared.prompt_version}`,
    `Prompt-token SHA-256: ${r.prompt_sha256}`,
    `Peak MLX: ${(r.peak_mlx_bytes / 1024 ** 3).toFixed(2)} GiB`].forEach(t => identity.append(node("div", t)));
  identity.append(node("pre", pretty(r.shared.generation)));
  container.append(details("Model identity & generation settings", identity));
}
function render() {
  const job = state.job;
  prediction($("left-result"), job?.conditions[0]);
  prediction($("right-result"), job?.conditions[1]);
  $("semantic-status").textContent = job?.reference_source ? "Scored against user-provided reference" : "Unscored · no reference";
  const root = $("differences"); root.replaceChildren(node("h2", "Prediction differences"));
  const diff = job?.differences?.[state.mode];
  if (job?.error) root.append(node("p", job.error, "error"));
  else if (!diff?.available) root.append(node("p", diff?.reason || "Unscored until both predictions finish. More fields do not imply a better interpretation.", "muted"));
  else {
    root.append(node("p", `${diff.same_intent ? "Same intent label" : "Different intent labels"} · ${diff.common.length} shared slot occurrences. These are neutral output differences.`, "muted"));
    const grid = node("div", undefined, "diff-grid");
    [["Only in left output", diff.only_left], ["Only in right output", diff.only_right]].forEach(([title, values]) => {
      const col = node("div"); col.append(node("h3", title), slots(values)); grid.append(col);
    }); root.append(grid);
  }
}
function invalidate() {
  state.dirty = true;
  if (!state.pending) {state.job = null; render(); $("run-status").textContent = "Input changed · run a new comparison.";}
}
function controls(disabled) {
  ["command", "examples", "reference", "left-model", "right-model", "compare"].forEach(id => $(id).disabled = disabled);
}
$("compare-form").addEventListener("submit", async event => {
  event.preventDefault(); if (state.pending) return;
  $("error").hidden = true; state.job = null; render();
  try {
    const body = {text: $("command").value, variants: [$("left-model").value, $("right-model").value]};
    if ($("reference").value.trim()) body.reference = JSON.parse($("reference").value);
    state.pending = true; controls(true); $("run-status").textContent = "Starting isolated comparison…";
    const {id} = await api("/api/compare", body);
    while (true) {
      const job = await api(`/api/jobs/${id}`);
      if (job.id !== id) throw new Error("Response identity mismatch; results discarded.");
      state.job = job; render();
      $("run-status").textContent = job.status === "running" ?
        job.conditions.map(c => `${state.config.variants[c.variant].name}: ${c.phase}`).join("  /  ") :
        `${job.status === "complete" ? "Completed" : "Completed with errors"} in ${seconds(job.elapsed_seconds)} · real sequential inference`;
      if (job.status !== "running") break;
      await new Promise(resolve => setTimeout(resolve, 500));
    }
  } catch (error) {$("error").textContent = error.message; $("error").hidden = false; $("run-status").textContent = "Comparison failed · inspect the error above.";}
  finally {state.pending = false; controls(false);}
});
$("examples").addEventListener("change", event => {
  if (event.target.value) {$("command").value = event.target.value; $("reference").value = ""; invalidate();}
});
["command", "reference"].forEach(id => $(id).addEventListener("input", invalidate));
["left-model", "right-model"].forEach(id => $(id).addEventListener("change", invalidate));
document.querySelectorAll("[data-mode]").forEach(button => button.addEventListener("click", () => {
  state.mode = button.dataset.mode;
  document.querySelectorAll("[data-mode]").forEach(b => {b.classList.toggle("active", b === button); b.setAttribute("aria-pressed", String(b === button));});
  $("mode-note").textContent = state.mode === "strict" ? "Strict view uses the unmodified raw response and original validator. Markdown fences are rejected." :
    "A single complete JSON fence may be removed for this view. Raw-format status stays visible. No content repair.";
  render();
}));
document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => {
  document.querySelectorAll(".view").forEach(v => v.hidden = v.id !== button.dataset.view);
  document.querySelectorAll("[data-view]").forEach(b => {b.classList.toggle("active", b === button); b.setAttribute("aria-selected", String(b === button));});
}));
function table(title, columns, rows) {
  const table = node("table", undefined, "bench-table"); table.append(node("caption", title));
  const head = node("tr"); ["Metric", ...columns].forEach(t => head.append(node("th", t))); table.append(head);
  rows.forEach(row => {const tr = node("tr"); row.forEach(v => tr.append(node("td", v))); table.append(tr);}); return table;
}
function benchmark(payload) {
  const outer = $("benchmark-content"); outer.replaceChildren();
  const picker = node("label", "Recorded experiment ", "experiment-picker");
  const select = node("select"); select.id = "recorded-selection";
  picker.htmlFor = select.id;
  payload.experiments.forEach(e => {const option = node("option", e.title); option.value = e.id; select.append(option);});
  picker.append(select); outer.append(picker);
  const root = node("div"); outer.append(root);
  function draw(experiment) {
    root.replaceChildren();
    const names = Object.keys(experiment.conditions), values = Object.values(experiment.conditions);
    root.append(node("p", `${experiment.completed ? "Completed " + experiment.completed : "Registered " + experiment.registered} · ${experiment.case_count.toLocaleString()} commands · recorded results`, "muted"));
    if (experiment.decision) root.append(node("p", experiment.decision, "semantic"));
    const mainRows = [["Joint exact match", "joint_exact"], ["Intent accuracy", "intent_accuracy"],
      ["Slot micro-F1", "slot_f1"], ["JSON validity", "json_valid_rate"], ["Full validator acceptance", "valid_rate"]];
    const metricRows = conditionValues => mainRows.map(([label, key]) => [label, ...conditionValues.map(v => pct(v.metrics[key]))]);
    root.append(table(experiment.title + (experiment.normalized ? " · symmetric single-fence" : ""), names, metricRows(values)));
    if (experiment.extra_metrics) root.append(table("Extraction detail", names, experiment.extra_metrics.map(([label, key]) => [label, ...values.map(v => pct(v.metrics[key]))])));
    root.append(table("Joint match by reference slot count", names,
      [["No slots", "no_slot"], ["Single slot", "single_slot"], ["Multiple slots", "multi_slot"]]
        .map(([label, key]) => [`${label} · ${values[0].by_slot_count[key].case_count.toLocaleString()} cases`, ...values.map(v => `${v.by_slot_count[key].joint_exact_count} · ${pct(v.by_slot_count[key].joint_exact)}`)])));
    if (experiment.strict_conditions) {
      const strict = Object.values(experiment.strict_conditions);
      root.append(details("Strict scoring · unmodified raw JSON", table("Strict results", names, metricRows(strict))));
    }
    if (experiment.diagnostic_conditions) {
      root.append(details("Single-fence diagnostic · identical policy for both", table("Diagnostic results", names, metricRows(Object.values(experiment.diagnostic_conditions)))));
    }
    if (experiment.experimental_adapter) {
      const artifact = experiment.experimental_adapter;
      root.append(node("h2", artifact.title), node("p", artifact.status, "semantic"));
      root.append(details("Saved adapter identity · verified reload", node("pre", pretty(artifact))));
    }
    if (experiment.selection_history) {
      const history = experiment.selection_history, points = Object.values(history.checkpoints);
      root.append(table("Checkpoint selection · separate from the comparison", Object.keys(history.checkpoints), [
        [`Slot-bearing joint · ${history.nonempty_count} cases`, ...points.map(p => String(p.nonempty_correct))],
        [`Overall joint · ${history.case_count} cases`, ...points.map(p => String(p.joint_correct))],
        [`No-slot joint · ${history.no_slot_count} cases`, ...points.map(p => String(p.no_slot_correct))],
        ["Validator accepted", ...points.map(p => String(p.validator_correct))],
        ["Validation loss", ...points.map(p => p.validation_loss.toFixed(6))],
        ["Selection status", ...points.map(p => p.status)]]));
    }
    Object.entries(experiment.paired).forEach(([rule, p]) => root.append(node("p",
      `${p.label || (rule === "strict" ? "Strict" : "Single-fence")}: ${p.improved.toLocaleString()} corrections / ${p.regressed} regressions · ${p.delta_pp >= 0 ? "+" : ""}${p.delta_pp.toFixed(2)} pp joint match · 95% interval ${p.ci95_pp.map(n => `${n >= 0 ? "+" : ""}${n.toFixed(2)}`).join(" to ")} pp.`, "muted")));
    if (experiment.cost) {
      const costs = Object.values(experiment.cost);
      root.append(table("Observed inference cost", names, [
        ["Mean prompt tokens", ...costs.map(c => c.mean_prompt_tokens.toFixed(1))],
        ["Mean generated tokens", ...costs.map(c => c.mean_output_tokens.toFixed(1))],
        ["Median generation latency", ...costs.map(c => seconds(c.median_generation_seconds))],
        ["Peak MLX allocation", ...costs.map(c => `${(c.peak_mlx_bytes / 1024 ** 3).toFixed(2)} GiB`)]]));
    }
    root.append(node("h2", "Scope & limitations")); const limits = node("ul", undefined, "limit-list");
    experiment.limitations.forEach(t => limits.append(node("li", t))); root.append(limits);
    root.append(node("h2", "Recorded successes & failures"), node("p", experiment.example_selection + " These are saved predictions, never live substitutions.", "muted"));
    experiment.examples.forEach(example => {
      const d = node("details", undefined, "recorded"); d.append(node("summary", `${example.kind} · “${example.text}”`));
      d.append(node("p", `${example.source_id} · Compared to preserved annotation under the single-fence diagnostic.`, "muted"));
      d.append(details("Recorded reference annotation", node("pre", pretty(example.reference))));
      const grid = node("div", undefined, "diff-grid");
      [[example.left_label || "Recorded pretrained response", example.base_raw], [example.right_label || "Recorded M13 response", example.adapted_raw]].forEach(([label, raw]) => {
        const col = node("div"); col.append(node("h3", label), node("pre", raw)); grid.append(col);
      }); d.append(grid); root.append(d);
    });
    root.append(details("Historical source identities · SHA-256", node("pre", pretty(experiment.sources_sha256))));
  }
  select.addEventListener("change", () => draw(payload.experiments.find(e => e.id === select.value)));
  if (payload.experiments.length) {select.value = payload.experiments[payload.experiments.length - 1].id; draw(payload.experiments[payload.experiments.length - 1]);}
}

async function boot() {
  try {
    state.config = await api("/api/config");
    ["left-model", "right-model"].forEach(id => Object.entries(state.config.variants).forEach(([key, v]) => {
      const option = node("option", v.name); option.value = key; $(id).append(option);
    })); $("left-model").value = "base"; $("right-model").value = "m13";
    state.config.demos.forEach(([label, text]) => {const option = node("option", label); option.value = text; $("examples").append(option);});
    benchmark(await api("/api/benchmarks"));
  } catch (error) {$("error").hidden = false; $("error").textContent = `Local setup error: ${error.message}`; $("compare").disabled = true;}
}
boot();
