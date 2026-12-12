const links = document.querySelectorAll("[data-figure]");
const diagram = document.querySelector("#figure");
const full = document.querySelector("#enlarge");
const imageLink = document.querySelector("#image-link");
const caption = document.querySelector("#caption");
const description = document.querySelector("#explanation");

function selectFigure(link) {
  links.forEach(item => item.removeAttribute("aria-current"));
  link.setAttribute("aria-current", "true");
  full.href = imageLink.href = diagram.src = link.href;
  caption.textContent = diagram.alt = link.dataset.title;
  description.textContent = link.dataset.copy;
}

links.forEach((link, i) => {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    selectFigure(link);
  });
  link.addEventListener("keydown", event => {
    const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!direction) return;
    event.preventDefault();
    const next = links[(i + direction + links.length) % links.length];
    next.focus();
    selectFigure(next);
  });
});

const benchmarks = document.querySelector(".benchmarks");
const results = document.querySelector("table");
const choices = benchmarks.querySelectorAll("button");
benchmarks.hidden = false;
results.dataset.set = "dtu";
choices.forEach(button => {
  button.addEventListener("click", () => {
    choices.forEach(option => option.setAttribute("aria-pressed", String(option === button)));
    results.dataset.set = button.dataset.set;
  });
});
