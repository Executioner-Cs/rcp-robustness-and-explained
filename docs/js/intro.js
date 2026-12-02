import { dcg, discount, exampleNdcg, ndcg, rankedGains } from "./ndcg.js";

const example = await (await fetch("data/intro_example.json")).json();
const docs = Object.fromEntries(example.documents.map((d) => [d.id, d]));
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => v.toFixed(d);
const K = example.k;

// ---------- Opening: two engines ----------
const score = (system, view) => exampleNdcg(example, example.systems[system], view);
const toggle = $("duel-toggle");
const engines = ["older", "newer"];
let revealed = false;
let scoreFrame = 0;
$("duel-query").textContent = example.query;
$("duel").innerHTML = engines.map((system) => `
  <section class="engine" data-system="${system}">
    <h2>${system === "older" ? "Older engine" : "Newer engine"}</h2>
    <div class="result-score"><strong class="score-value" aria-hidden="true"></strong><span class="lead-flag">Leading</span></div>
    <div class="score-track" aria-hidden="true"><span></span></div>
    <ol>${example.systems[system].map((id, i) => `
      <li data-doc="${id}" style="--rank: ${i}"><span class="grade"></span><span class="result-title">${docs[id].title}</span></li>`).join("")}</ol>
  </section>`).join("");

function updateDuel(animate = false) {
  const mode = revealed ? "complete" : "judged";
  const values = engines.map((system) => score(system, mode));
  const panels = [...$("duel").querySelectorAll(".engine")];
  const starts = panels.map((panel, i) => Number(panel.querySelector(".score-value").textContent || values[i]));
  cancelAnimationFrame(scoreFrame);
  for (const [i, panel] of panels.entries()) {
    panel.querySelector(".score-track span").style.width = `${100 * values[i]}%`;
    for (const row of panel.querySelectorAll("[data-doc]")) {
      const item = docs[row.dataset.doc];
      const known = item.judged || revealed;
      const badge = row.querySelector(".grade");
      badge.textContent = known ? item.grade : "?";
      badge.setAttribute("aria-label", known ? `relevance ${item.grade}` : "unjudged, counts as zero");
      badge.classList.toggle("unknown", !known);
      badge.classList.toggle("revealed", revealed && !item.judged);
      row.classList.toggle("just-revealed", revealed && !item.judged);
    }
  }

  const start = performance.now();
  function draw(now) {
    const t = animate && !reducedMotion.matches ? Math.min(Math.max(0, (now - start - 140) / 560), 1) : 1;
    const progress = 1 - (1 - t) ** 3;
    const displayed = values.map((value, i) => fmt(starts[i] + (value - starts[i]) * progress));
    panels.forEach((panel, i) => {
      const leads = Number(displayed[i]) > Number(displayed[1 - i]);
      panel.classList.toggle("is-leading", leads);
      panel.querySelector(".lead-flag").hidden = !leads;
      panel.querySelector(".score-value").textContent = displayed[i];
    });
    if (t < 1) scoreFrame = requestAnimationFrame(draw);
  }
  draw(start);
  $("duel-verdict").textContent = revealed
    ? `The newer engine takes the lead. nDCG@5: ${fmt(values[1])} vs ${fmt(values[0])}. Three unjudged results now earn credit.`
    : `The older engine leads. nDCG@5: ${fmt(values[0])} vs ${fmt(values[1])}. Unjudged results count as zero.`;
  toggle.textContent = revealed ? "Reset judgments" : "Reveal missing judgments";
  toggle.setAttribute("aria-pressed", String(revealed));
}
updateDuel();
toggle.disabled = false;
toggle.addEventListener("click", () => {
  revealed = !revealed;
  updateDuel(true);
});

// ---------- Playground ----------
let order = [...example.systems.older, ...example.documents.map((d) => d.id).filter((id) => !example.systems.older.includes(id))];
const view = () => document.querySelector('input[name="pg-view"]:checked').value;
const tie = $("pg-tie");
let activeId = order[0];
let draggedId = null;
let previousContributions = [];
const gainOf = (id) => (view() === "complete" || docs[id].judged ? docs[id].grade : 0);

function engineScores() {
  // Higher score = higher position; the optional tie gives positions 2 and 3 equal scores.
  const scores = order.map((_, i) => order.length - i);
  if (tie.checked) scores[2] = scores[1];
  return scores;
}

function renderRanking(focus = null) {
  const list = $("pg-ranking");
  const before = new Map([...list.children].map((li) => [li.dataset.id, {
    top: li.getBoundingClientRect().top, grade: li.querySelector(".grade").textContent
  }]));
  list.innerHTML = order.map((id, i) => {
    const d = docs[id];
    const shown = view() === "complete" || d.judged;
    return `<li data-id="${id}" class="${i < K ? "in-cutoff" : ""}">
      <span class="position">${i + 1}</span>
      <span class="grade${shown ? "" : " unknown"}" aria-label="${shown ? `relevance ${d.grade}` : "not judged, counts as 0"}">${shown ? d.grade : "?"}</span>
      <button type="button" class="rank-title" draggable="true" aria-pressed="${id === activeId}">${d.title}</button>
      <span class="moves">
        <button type="button" data-move="-1" aria-label="Move ${d.title} up" ${i === 0 ? "disabled" : ""}>↑</button>
        <button type="button" data-move="1" aria-label="Move ${d.title} down" ${i === order.length - 1 ? "disabled" : ""}>↓</button>
      </span></li>`;
  }).join("");

  // Animate rows from their old to their new position (skipped for reduced motion).
  if (!reducedMotion.matches) {
    for (const li of list.children) {
      const old = before.get(li.dataset.id);
      if (old === undefined) continue;
      const badge = li.querySelector(".grade");
      badge.classList.toggle("term-change", old.grade !== badge.textContent);
      const shift = old.top - li.getBoundingClientRect().top;
      if (shift) {
        li.style.transform = `translateY(${shift}px)`;
        li.getBoundingClientRect();
        li.style.transition = "transform 260ms ease";
        li.style.transform = "";
      }
    }
  }
  // Keep keyboard focus on the moved document's button.
  if (focus) {
    const row = list.querySelector(`li[data-id="${focus.id}"]`);
    const same = row.querySelector(`button[data-move="${focus.dir}"]`);
    (same.disabled ? row.querySelector("button[data-move]:not([disabled])") : same).focus();
  }
  renderScore();
}

function tieText(gains, credited) {
  if (!tie.checked) return "";
  const [a, b] = [gains[1], gains[2]];
  return a === b
    ? `Positions 2 and 3 are tied, but both have gain ${a}, so the average changes nothing. Move a different document into one of them to see the effect.`
    : `Positions 2 and 3 are tied, so their gains ${a} and ${b} are both credited as the average, ${fmt(credited[1], 1)}.`;
}

function renderScore() {
  const gains = order.map(gainOf);
  const credited = rankedGains(engineScores(), gains);
  const ideal = dcg([...gains].sort((a, b) => b - a), K);
  const actual = dcg(credited, K);
  const value = ndcg(engineScores(), gains, K);

  const previousRows = new Map([...$("pg-table").querySelectorAll("tr[data-id]")].map((row) =>
    [row.dataset.id, [...row.cells].map((cell) => cell.textContent)]));
  const contributions = credited.slice(0, K).map((g, i) => g * discount(i + 1));
  $("pg-table").tBodies[0].innerHTML = credited.slice(0, K).map((g, i) => `<tr data-id="${order[i]}">
    <th scope="row">${i + 1}</th><td>${fmt(g, g % 1 ? 1 : 0)}</td><td>${fmt(discount(i + 1), 3)}</td>
    <td class="contribution">${fmt(contributions[i], 3)}<span class="contribution-bar" aria-hidden="true"
      style="width:${100 * (previousContributions[i] ?? contributions[i]) / 3}%"></span></td></tr>`).join("")
    + `<tr class="total"><th scope="row" colspan="3">DCG@5</th><td>${fmt(actual, 3)}</td></tr>`;

  for (const row of $("pg-table").querySelectorAll("tr[data-id]")) {
    const previous = previousRows.get(row.dataset.id);
    if (!previous) continue;
    [...row.cells].forEach((cell, i) => {
      if (i && cell.textContent !== previous[i]) cell.classList.add("term-change");
    });
  }
  const bars = $("pg-table").querySelectorAll(".contribution-bar");
  bars.forEach((bar, i) => {
    bar.getBoundingClientRect();
    bar.style.width = `${100 * contributions[i] / 3}%`;
  });
  previousContributions = contributions;
  selectTerm(activeId, credited);

  const unjudgedInTop = order.slice(0, K).filter((id) => !docs[id].judged).length;
  $("pg-live").innerHTML = `<span class="equation">nDCG@5 = ${fmt(actual, 3)} ÷ ${fmt(ideal, 3)} = ${fmt(value, 3)}</span>
    The ideal DCG, ${fmt(ideal, 3)}, comes from sorting ${view() === "complete" ? "all ten documents" : "the judged documents"} by gain.
    ${view() === "judged" && unjudgedInTop ? `${unjudgedInTop} unjudged document${unjudgedInTop > 1 ? "s" : ""} in the top five count${unjudgedInTop > 1 ? "" : "s"} as 0.` : ""}
    ${tieText(gains, credited)}`;
}

function selectTerm(id, credited = rankedGains(engineScores(), order.map(gainOf))) {
  activeId = id;
  const position = order.indexOf(id) + 1;
  for (const row of document.querySelectorAll("#pg-ranking li, #pg-table tr[data-id]")) {
    const selected = row.dataset.id === id;
    row.classList.toggle("term-active", selected);
    row.querySelector(".rank-title")?.setAttribute("aria-pressed", String(selected));
  }
  const term = $("pg-term");
  term.replaceChildren();
  const name = document.createElement("strong");
  name.textContent = `Position ${position}`;
  const value = document.createElement("span");
  value.textContent = position <= K
    ? `${fmt(credited[position - 1], 1)} gain × ${fmt(discount(position), 3)} discount = ${fmt(credited[position - 1] * discount(position), 3)}`
    : "Outside the top five, so this result contributes zero.";
  term.append(name, value);
}

const ranking = $("pg-ranking");
ranking.addEventListener("dragstart", (event) => {
  const title = event.target.closest(".rank-title");
  if (!title) return;
  draggedId = title.closest("li").dataset.id;
  event.dataTransfer.setData("text/plain", draggedId);
  event.dataTransfer.effectAllowed = "move";
});
ranking.addEventListener("dragover", (event) => {
  if (draggedId && event.target.closest("li")) event.preventDefault();
});
ranking.addEventListener("drop", (event) => {
  const row = event.target.closest("li");
  if (!draggedId || !row) return;
  event.preventDefault();
  const destination = order.indexOf(row.dataset.id);
  const id = draggedId;
  draggedId = null;
  order.splice(order.indexOf(id), 1);
  order.splice(destination, 0, id);
  activeId = id;
  renderRanking();
});
ranking.addEventListener("dragend", () => { draggedId = null; });
$("pg-table").addEventListener("click", (event) => {
  const row = event.target.closest("tr[data-id]");
  if (row) selectTerm(row.dataset.id);
});

$("pg-ranking").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-move]");
  if (!button) {
    const title = event.target.closest(".rank-title");
    if (title) selectTerm(title.closest("li").dataset.id);
    return;
  }
  const id = button.closest("li").dataset.id;
  const dir = Number(button.dataset.move);
  const i = order.indexOf(id), j = i + dir;
  if (j < 0 || j >= order.length) return;
  [order[i], order[j]] = [order[j], order[i]];
  activeId = id;
  renderRanking({ id, dir: String(dir) });
});

document.querySelectorAll("[data-load]").forEach((button) => button.addEventListener("click", () => {
  const which = button.dataset.load;
  if (which === "ideal") {
    order = [...order].sort((a, b) => gainOf(b) - gainOf(a));
  } else {
    const top = example.systems[which];
    order = [...top, ...order.filter((id) => !top.includes(id))];
  }
  renderRanking();
}));

document.querySelectorAll('input[name="pg-view"]').forEach((input) => input.addEventListener("change", () => renderRanking()));
tie.addEventListener("change", renderScore);
renderRanking();

if (new URLSearchParams(location.search).has("layoutcheck")) {
  import("./layout-check.js").then((module) => module.run());
}
