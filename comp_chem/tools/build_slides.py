"""Build the introductory slide show as one self-contained web page for GitHub Pages.

    python tools/build_slides.py

Reads   slides/src/deck.json   (title and slide order)
        slides/src/deck.css    (the shared slide styles)
        slides/src/slides/<id>.html   (one <section> per slide, speaker notes in its <aside>)
Writes  slides/intro.html      (linked from compute.html in the repository root)

The sources are the files of the online deck (claude.ai Slides). After editing the online deck, download its
files into slides/src/ (or edit them here) and rebuild.

Viewer keys: → / Space / PageDown next · ← / PageUp previous · Home / End · N speaker notes · F full screen.
A slide can be linked directly as intro.html#5.
"""
import html
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "slides", "src")
OUT = os.path.join(ROOT, "slides", "intro.html")

VIEWER_CSS = """
html, body { margin: 0; height: 100%; background: #14161C; overflow: hidden; }
h1, h2, h3, p, ul, ol, table { margin: 0; }
#stage { position: absolute; left: 0; top: 0; width: 1920px; height: 1080px; transform-origin: 0 0; }
#stage > section { position: absolute; left: 0; top: 0; width: 1920px; height: 1080px; box-sizing: border-box;
  overflow: hidden; }
#stage > section:not(.current) { display: none !important; }
section aside { display: none; }
x-shape { display: block; }
x-shape[kind="arrow-right"] { clip-path: polygon(0 30%, 60% 30%, 60% 0, 100% 50%, 60% 100%, 60% 70%, 0 70%); }
table.t { border-collapse: collapse; }
table.t th, table.t td { text-align: left; padding: 0.35em 0.6em; border-bottom: 1px solid #DDD5CC; vertical-align: top; }
table.t th { font-weight: 600; }
#bar { position: fixed; right: 16px; bottom: 12px; display: flex; gap: 8px; align-items: center;
  font: 14px/1 Inter, Arial, sans-serif; color: #E8E4DE; z-index: 5; opacity: 0.35; transition: opacity 0.2s; }
#bar:hover, #bar:focus-within { opacity: 1; }
#bar button { font: inherit; color: inherit; background: rgba(0,0,0,0.55); border: 1px solid #6B6F7A;
  border-radius: 6px; padding: 6px 10px; cursor: pointer; }
#notes { position: fixed; left: 0; right: 0; bottom: 0; max-height: 38%; overflow: auto; z-index: 4;
  background: rgba(20,22,28,0.94); color: #F1ECE6; font: 18px/1.5 Inter, Arial, sans-serif; padding: 16px 24px 56px; }
"""

VIEWER_JS = """
(function () {
  var stage = document.getElementById('stage');
  var slides = Array.prototype.slice.call(stage.children);
  var notes = document.getElementById('notes');
  var count = document.getElementById('count');
  var i = 0;
  function fit() {
    var s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
    stage.style.transform = 'translate(' + (window.innerWidth - 1920 * s) / 2 + 'px,' +
      (window.innerHeight - 1080 * s) / 2 + 'px) scale(' + s + ')';
  }
  function show(n) {
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach(function (el, k) { el.classList.toggle('current', k === i); });
    var a = slides[i].querySelector('aside');
    notes.textContent = a ? a.textContent : '';
    count.textContent = (i + 1) + ' / ' + slides.length;
    if (location.hash !== '#' + (i + 1)) history.replaceState(null, '', '#' + (i + 1));
  }
  function fromHash() { var n = parseInt(location.hash.slice(1), 10); show(isNaN(n) ? 0 : n - 1); }
  document.getElementById('prev').onclick = function () { show(i - 1); };
  document.getElementById('next').onclick = function () { show(i + 1); };
  document.getElementById('tnotes').onclick = function () { notes.hidden = !notes.hidden; };
  document.getElementById('tfull').onclick = function () {
    if (document.fullscreenElement) document.exitFullscreen(); else document.documentElement.requestFullscreen();
  };
  document.addEventListener('keydown', function (e) {
    var k = e.key;
    if (k === 'ArrowRight' || k === 'PageDown' || k === ' ') { show(i + 1); e.preventDefault(); }
    else if (k === 'ArrowLeft' || k === 'PageUp') { show(i - 1); e.preventDefault(); }
    else if (k === 'Home') show(0);
    else if (k === 'End') show(slides.length - 1);
    else if (k === 'n' || k === 'N') notes.hidden = !notes.hidden;
    else if (k === 'f' || k === 'F') document.getElementById('tfull').onclick();
  });
  var x0 = null;
  document.addEventListener('touchstart', function (e) { x0 = e.touches[0].clientX; }, { passive: true });
  document.addEventListener('touchend', function (e) {
    if (x0 === null) return;
    var dx = e.changedTouches[0].clientX - x0; x0 = null;
    if (Math.abs(dx) > 50) show(i + (dx < 0 ? 1 : -1));
  });
  window.addEventListener('resize', fit);
  window.addEventListener('hashchange', fromHash);
  fit(); fromHash();
})();
"""


def main():
    deck = json.load(open(os.path.join(SRC, "deck.json"), encoding="utf-8"))
    css = open(os.path.join(SRC, "deck.css"), encoding="utf-8").read()
    hrefs = sorted({f["href"] for f in deck.get("faces", {}).values() if "href" in f})
    sections = []
    for sid in deck["order"]:
        s = open(os.path.join(SRC, "slides", sid + ".html"), encoding="utf-8").read().strip()
        if not re.match(r'<section id="%s"' % re.escape(sid), s):
            raise SystemExit(f"slides/{sid}.html must start with <section id=\"{sid}\"")
        sections.append(s)
    title = html.escape(deck.get("title", "Slides"))
    page = "\n".join([
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        f"<title>{title}</title>",
        '<link rel="icon" type="image/svg+xml" href="../../favicon.svg">',
        *[f'<link rel="stylesheet" href="{html.escape(h)}">' for h in hrefs],
        "<!-- generated by comp_chem/tools/build_slides.py from comp_chem/slides/src/; edit those, not this file -->",
        "<style>", css, VIEWER_CSS, "</style>",
        "</head>",
        "<body>",
        '<div id="stage">',
        *sections,
        "</div>",
        '<div id="notes" hidden></div>',
        '<div id="bar"><button id="prev" aria-label="Previous slide">←</button><span id="count"></span>'
        '<button id="next" aria-label="Next slide">→</button><button id="tnotes">Notes (N)</button>'
        '<button id="tfull">Full screen (F)</button></div>',
        "<script>", VIEWER_JS, "</script>",
        "</body>",
        "</html>",
    ])
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {os.path.relpath(OUT, ROOT)}: {len(sections)} slides, {len(page) // 1024} KB")


if __name__ == "__main__":
    main()
