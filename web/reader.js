"use strict";

const toc = document.querySelector("aside details");
const nav = toc.querySelector("nav");
const small = matchMedia("(max-width: 800px)");
const links = Array.from(nav.querySelectorAll("a"));
const targets = links.map(link => document.getElementById(link.hash.slice(1)));
let active = null, pending = false;

function showCurrent() {
  pending = false;
  // Contents links follow document order. Look up the visible section in logarithmic time.
  let low = 0, high = targets.length;
  while (low + 1 < high) {
    const middle = Math.floor((low + high) / 2);
    if (targets[middle].getBoundingClientRect().top <= innerHeight * .38) low = middle;
    else high = middle;
  }
  const item = links[low];
  if (active === item) return;
  active?.removeAttribute("aria-current");
  active = item;
  active.setAttribute("aria-current", "location");
  if (toc.open) {
    const box = active.getBoundingClientRect(), container = nav.getBoundingClientRect();
    if (box.top < container.top || box.bottom > container.bottom) {
      nav.scrollTop += box.top - container.top - nav.clientHeight / 2;
    }
  }
}
function goToPassage() {
  if (small.matches) toc.open = false;
  document.getElementById("evidence").scrollIntoView({block: "center"});
  showCurrent();
}
toc.open = !small.matches;
nav.addEventListener("click", event => {
  if (event.target.hash === "#markdown") document.getElementById("markdown").open = true;
  if (small.matches) toc.open = false;
});
document.querySelector(".jump").addEventListener("click", event => {
  event.preventDefault();
  history.replaceState(null, "", "#evidence");
  goToPassage();
});
window.addEventListener("scroll", () => {
  if (!pending) requestAnimationFrame(showCurrent);
  pending = true;
}, {passive: true});
if (!location.hash || location.hash === "#evidence") requestAnimationFrame(goToPassage);
else showCurrent();
