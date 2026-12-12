"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));
const modified = e => e.metaKey || e.ctrlKey || e.shiftKey || e.altKey;
document.documentElement.classList.remove("no-js");

// The four traces share one grid. Labels follow the method picked in the legend.
const radar = $("#radar");
const legend = $$(".legend button");
function highlight(button) {
  const series = button.dataset.series;
  const values = button.dataset.values.split("|");
  for (const b of legend) b.setAttribute("aria-pressed", b === button);
  const active = $('.trace[data-series="' + series + '"]', radar);
  $$(".trace", radar).forEach(trace => trace.classList.toggle("is-active", trace === active));
  radar.insertBefore(active, $(".axis", radar));
  radar.style.setProperty("--selected", getComputedStyle(button).getPropertyValue("--series"));
  $$(".value", radar).forEach((node, i) => node.textContent = values[i]);
  $("#series-description").textContent = button.textContent + ". " +
    $$(".axis", radar).map((node, i) => node.textContent + " " + values[i]).join(", ");
}
legend.forEach(button => button.addEventListener("click", () => highlight(button)));
highlight(legend.find(b => b.getAttribute("aria-pressed") === "true"));

// A fragment points at the active panel, including when opened from another section.
const groups = $$(".collection").map(root => {
  const tabs = $$(".tabs a", root);
  const panels = $$(".plate", root);
  const choose = (idx, update = false) => {
    tabs.forEach((tab, i) => {
      tab.setAttribute("aria-selected", i === idx);
      tab.tabIndex = i === idx ? 0 : -1;
      panels[i].hidden = i !== idx;
    });
    if (update) history.replaceState(null, "", tabs[idx].hash);
  };
  $(".tabs", root).setAttribute("role", "tablist");
  tabs.forEach((tab, i) => {
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", panels[i].id);
    panels[i].setAttribute("role", "tabpanel");
    panels[i].setAttribute("aria-labelledby", tab.id);
    tab.addEventListener("click", e => {
      if (modified(e)) return;
      e.preventDefault();
      choose(i, true);
    });
    tab.addEventListener("keydown", e => {
      const n = tabs.length;
      const target = {ArrowLeft:(i+n-1)%n, ArrowRight:(i+1)%n, Home:0, End:n-1}[e.key];
      if (target === undefined) return;
      e.preventDefault();
      choose(target, true);
      tabs[target].focus();
    });
  });
  choose(0);
  return {tabs, panels, choose};
});
function openFragment() {
  for (const {tabs, panels, choose} of groups) {
    const idx = tabs.findIndex(t => t.hash === location.hash);
    if (idx < 0) continue;
    choose(idx);
    panels[idx].scrollIntoView({block:"start"});
  }
}
window.addEventListener("hashchange", openFragment);
openFragment();
const menu = $$(".bar nav a");
function updateMenu() {
  const offset = $(".mast").offsetHeight + 90;
  const current = menu.filter(a => $(a.hash).getBoundingClientRect().top < offset).pop();
  menu.forEach(a => a === current ? a.setAttribute("aria-current","location") : a.removeAttribute("aria-current"));
}
document.addEventListener("scroll", updateMenu, {passive:true});
updateMenu();

$$(".table-picker").forEach(picker => {
  const table = document.getElementById(picker.dataset.controls);
  const buttons = $$("button", picker);
  const select = b => {
    buttons.forEach(item => item.setAttribute("aria-pressed", item === b));
    table.dataset.show = b.dataset.which;
    if (table.querySelector("[aria-sort]")) table.querySelector('[data-sort="0"]').click();
  };
  buttons.forEach(b => b.onclick = () => select(b));
  select(buttons[0]);
});

const bench = $("#bench");
const tbody = bench.tBodies[0];
const original = Array.from(tbody.rows);
const cols = $$("button[data-sort]",bench);
cols.forEach(btn => {
  const idx = Number(btn.dataset.sort);
  btn.title = idx ? "Sort by " + ($(".long-label", btn)?.textContent || btn.textContent.slice(0,-2)) : "Restore original order";
  btn.addEventListener("click", () => {
    const last = btn.parentElement.getAttribute("aria-sort");
    const direction = last ? (last === "ascending" ? -1 : 1) : idx === 1 ? 1 : -1;
    const sorted = original.slice();
    if (idx) sorted.sort((a,b) => {
      const v = Number(a.cells[idx].textContent), w = Number(b.cells[idx].textContent);
      if (Number.isNaN(v) || Number.isNaN(w)) return Number(Number.isNaN(v)) - Number(Number.isNaN(w));
      return (v-w) * direction;
    });
    cols.forEach(b => b.parentElement.removeAttribute("aria-sort"));
    if (idx) btn.parentElement.setAttribute("aria-sort",direction === 1 ? "ascending" : "descending");
    tbody.append(...sorted);
  });
});

const compare = $("#comparison");
const range = $(".swipe input");
function slide() {
  $(".swipe").style.setProperty("--split", range.value+"%");
  range.setAttribute("aria-valuetext",range.value+"% MVSFormer++, "+(100-range.value)+"% RelayMVS");
  $(".names span:first-child").style.visibility = range.value < 28 ? "hidden" : "visible";
  $(".names span:last-child").style.visibility = range.value > 78 ? "hidden" : "visible";
}
range.addEventListener("input",slide);
$$(".sample").forEach(row => row.addEventListener("click", () => {
  $("#compare-title").textContent = row.dataset.scene === "horse" ? "Horse · Pedestal" : "Playground · Swing frame";
  $(".first",compare).src = row.children[1].src;
  $(".second",compare).src = row.children[2].src;
  range.value = 50;
  slide();
  compare.showModal();
  range.focus({preventScroll:true});
}));

const viewer = $("#viewer"), box = $(".viewport"), detail = $("#detail");
let zoom = 1, ratio = 1, pan;
function scale(to, focusX = box.clientWidth/2, focusY = box.clientHeight/2) {
  const inImage = (x, scroll, width, total) => (x + scroll - Math.max(0,total-width)/2) / Math.max(width,1);
  const u = inImage(focusX,box.scrollLeft,detail.clientWidth,box.clientWidth);
  const v = inImage(focusY,box.scrollTop,detail.clientHeight,box.clientHeight);
  zoom = Math.max(1, Math.min(8, to));
  const width = Math.min(box.clientWidth-12, (box.clientHeight-12)*ratio) * zoom;
  detail.style.width = Math.floor(width) + "px";
  detail.style.height = Math.floor(width/ratio) + "px";
  box.scrollLeft = zoom === 1 ? 0 : u*width-focusX;
  box.scrollTop = zoom === 1 ? 0 : v*width/ratio-focusY;
  $("#minus").disabled = zoom <= 1;
  $("#plus").disabled = zoom >= 8;
  box.classList.toggle("pannable",zoom > 1);
}
$$("[data-expand]").forEach(link => link.addEventListener("click",e => {
  if (modified(e)) return;
  e.preventDefault();
  const plate = link.closest(".plate");
  const photo = plate ? $("img",plate) : null;
  const title = link.dataset.name || $("h3",plate).textContent;
  ratio = photo ? photo.getAttribute("width") / photo.getAttribute("height") : 3600/1358;
  $("#view-title").textContent = title;
  detail.alt = photo ? photo.alt : title;
  $("#source").href = link.href;
  detail.src = link.dataset.preview || photo.src;
  const full = new Image();
  full.onload = () => {
    if (viewer.open && $("#source").href === full.src) detail.src = full.src;
  };
  viewer.showModal();
  scale(1);
  full.src = link.href;
}));
$("#fit").onclick = () => scale(1);
$("#minus").onclick = () => scale(zoom/1.6);
$("#plus").onclick = () => scale(zoom*1.6);
window.addEventListener("resize", () => {if(viewer.open) scale(1)});
box.addEventListener("dblclick",e => {
  const rect = box.getBoundingClientRect();
  scale(zoom === 1 ? 2.5 : 1, e.clientX-rect.left, e.clientY-rect.top);
});
box.addEventListener("pointerdown", e => {
  if (zoom === 1 || e.pointerType !== "mouse" || e.button !== 0) return;
  e.preventDefault();
  pan = {x:box.scrollLeft+e.clientX,y:box.scrollTop+e.clientY};
  box.setPointerCapture(e.pointerId);
  box.classList.add("panning");
});
box.addEventListener("pointermove",e => {
  if (pan) box.scrollTo(pan.x-e.clientX,pan.y-e.clientY);
});
box.addEventListener("lostpointercapture",() => {pan = null;box.classList.remove("panning")});
$$("dialog").forEach(dialog => {
  $("[data-dismiss]",dialog).onclick = () => dialog.close();
  dialog.addEventListener("click",e => {
    const r = dialog.getBoundingClientRect();
    if (e.target === dialog && (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom)) dialog.close();
  });
});
