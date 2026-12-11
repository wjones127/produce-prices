// Progressive enhancement: search by name and an A–Z toggle. The page works without it.
(() => {
  const list = document.getElementById("items");
  const rows = [...list.children]; // server order: cheapest for the season
  const q = document.getElementById("q");
  const sort = document.getElementById("sort");
  const none = document.getElementById("none");
  let byName; // built on first use from the build's data-az index; no string compares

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
    if (az && !byName) {
      byName = [];
      for (const li of rows) byName[li.dataset.az] = li;
    }
    list.append(...(az ? byName : rows));
  });
})();
