// Test hook, loaded only with ?layoutcheck. Reports horizontal overflow and
// overlapping controls into <pre id="layout-report"> for headless checks.

function overlaps(a, b) {
  return a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
}

// With &interact: press every scene's buttons first, record what they report,
// then check the layout with all reveals open.
export async function run() {
  const interactions = {};
  const interact = new URLSearchParams(location.search).has("interact");
  if (interact && document.getElementById("pg-live")) {
    const live = () => document.getElementById("pg-live").textContent.replace(/\s+/g, " ").trim();
    document.getElementById('duel-toggle').click();
    interactions.duel = document.getElementById("duel-verdict").textContent.replace(/\s+/g, " ").trim();
    interactions.playground = [live()];
    document.querySelector('#pg-ranking li:nth-child(6) button[data-move="-1"]').click();
    interactions.afterMove = [document.activeElement.getAttribute("aria-label"), live()];
    document.querySelector('input[name="pg-view"][value="complete"]').click();
    interactions.playground.push(live());
    document.getElementById("pg-tie").click();
    interactions.playground.push(live());
    for (const preset of ["older", "newer", "ideal"]) {
      document.querySelector(`[data-load="${preset}"]`).click();
      interactions.playground.push(`${preset}: ${live()}`);
    }
    document.querySelectorAll("details").forEach((d) => { d.open = true; });
  }
  if (interact && document.getElementById("bootstrap-step")) {
    for (const id of ["refit-zoom", "bootstrap-step", "approx-toggle"]) {
      document.getElementById(id).click();
    }
    interactions.bootstrap = document.getElementById("bootstrap-status").textContent.trim();
    interactions.refit = document.getElementById("refit-scale").textContent.trim();
  }
  if (interact && document.getElementById("s4-fit")) {
    const click = (selector) => document.querySelector(selector).click();
    const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    click('[data-choice="herbs"]');
    click("#s2-reveal");
    click('[data-check="yes"]');
    interactions.checkpoint = document.getElementById("checkpoint-feedback").textContent.replace(/\s+/g, " ").trim();
    click("#s5-stop");
    interactions.stopEarly = document.getElementById("s5-report").textContent.replace(/\s+/g, " ").trim();
    click("#s5-fit");
    click("#s4-fit");
    await wait(15000);
    interactions.scene1 = document.getElementById("scene1-verdict").textContent.replace(/\s+/g, " ").trim();
    interactions.fitTable = [...document.querySelectorAll("#s4-table tbody tr")].map((row) => row.textContent.replace(/\s+/g, " ").trim());
    interactions.boundary = document.getElementById("s5-report").textContent.replace(/\s+/g, " ").trim();
    interactions.scene4State = document.getElementById("scene4-desc").textContent;
    interactions.scene5State = document.getElementById("scene5-desc").textContent;
  }

  const width = document.documentElement.clientWidth;
  const problems = [];

  if (document.documentElement.scrollWidth > width + 1) {
    problems.push(`page scrolls horizontally: ${document.documentElement.scrollWidth}px > ${width}px`);
  }

  // Elements inside a horizontally scrollable wrapper are allowed to extend past it.
  document.querySelectorAll("body *").forEach((node) => {
    if (node.closest(".table-wrap, figure, pre") || node.id === "layout-report") return;
    const box = node.getBoundingClientRect();
    if (box.width && (box.right > width + 0.5 || box.left < -0.5)) {
      const name = node.id ? `#${node.id}` : (node.getAttribute("class") || node.textContent.slice(0, 30));
      problems.push(`outside viewport by ${Math.round(Math.max(box.right - width, -box.left))}px: ${node.tagName.toLowerCase()} ${name}`);
    }
  });

  const panels = [...document.querySelectorAll(".panel")].map((p) => p.getBoundingClientRect());
  panels.forEach((a, i) => panels.slice(i + 1).forEach((b, j) => {
    if (overlaps(a, b)) problems.push(`panels ${i} and ${i + j + 1} overlap`);
  }));

  document.querySelectorAll(".slider").forEach((row, i) => {
    const parts = [...row.children].map((child) => child.getBoundingClientRect());
    parts.forEach((a, k) => parts.slice(k + 1).forEach((b) => {
      if (a.width && b.width && overlaps(a, b)) problems.push(`slider row ${i}: label, input or value overlap`);
    }));
  });

  const pre = document.createElement("pre");
  pre.id = "layout-report";
  pre.style.whiteSpace = "pre-wrap";
  pre.style.overflowWrap = "anywhere";
  pre.textContent = JSON.stringify({ width, problems, interactions });
  document.body.appendChild(pre);
}
