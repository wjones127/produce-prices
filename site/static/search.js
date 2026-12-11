// Progressive enhancement: search by name and an A–Z toggle. The page works without it.
(() => {
  const list = document.getElementById("items");
  const rows = [...list.children];
  const q = document.getElementById("q");
  const sort = document.getElementById("sort");
  const none = document.getElementById("none");
  const byRank = rows.slice();
  const byName = rows.slice().sort((a, b) => a.dataset.name.localeCompare(b.dataset.name));

  q.addEventListener("input", () => {
    const terms = q.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    let shown = 0;
    for (const li of rows) {
      const hit = terms.every((t) => li.dataset.name.includes(t));
      li.hidden = !hit;
      shown += hit;
    }
    none.hidden = shown > 0;
  });

  sort.addEventListener("click", () => {
    const az = sort.getAttribute("aria-pressed") !== "true";
    sort.setAttribute("aria-pressed", String(az));
    sort.textContent = az ? "Sort by price for the season" : "Sort A–Z";
    list.append(...(az ? byName : byRank));
  });

  document.getElementById("controls").hidden = false;
})();
