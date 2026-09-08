/* PathRIR demo page — progressive enhancement only.
   Every piece of content works with JavaScript disabled; this file adds
   a lightbox, BibTeX copying, scroll-spy and single-stream audio. */
(function () {
  'use strict';

  /* ---- copy BibTeX ---------------------------------------------------- */
  document.querySelectorAll('.copy').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var pre = document.getElementById(btn.dataset.target);
      if (!pre) return;
      var text = pre.innerText.trim();
      var done = function () {
        var was = btn.textContent;
        btn.textContent = 'Copied';
        btn.classList.add('done');
        setTimeout(function () { btn.textContent = was; btn.classList.remove('done'); }, 1600);
      };
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(done, fallback);
      } else { fallback(); }
      function fallback() {
        var ta = document.createElement('textarea');
        ta.value = text; ta.setAttribute('readonly', '');
        ta.style.cssText = 'position:absolute;left:-9999px';
        document.body.appendChild(ta); ta.select();
        try { document.execCommand('copy'); done(); } catch (e) { /* no-op */ }
        document.body.removeChild(ta);
      }
    });
  });

  /* ---- one audio stream at a time ------------------------------------- */
  var players = Array.prototype.slice.call(document.querySelectorAll('audio'));
  players.forEach(function (a) {
    a.addEventListener('play', function () {
      players.forEach(function (other) { if (other !== a && !other.paused) other.pause(); });
    });
  });

  /* ---- switching signal tab stops whatever is playing ------------------ */
  document.querySelectorAll('.audio-block > input[type="radio"]').forEach(function (radio) {
    radio.addEventListener('change', function () {
      players.forEach(function (a) { if (!a.paused) a.pause(); });
    });
  });

  /* ---- lightbox -------------------------------------------------------- */
  var box = document.querySelector('.lightbox');
  var boxImg = box && box.querySelector('img');
  if (box && boxImg) {
    document.querySelectorAll('[data-zoom]').forEach(function (img) {
      img.addEventListener('click', function () {
        boxImg.src = img.dataset.zoom || img.currentSrc || img.src;
        boxImg.alt = img.alt || '';
        box.classList.add('open');
        box.setAttribute('aria-hidden', 'false');
        document.body.style.overflow = 'hidden';
      });
    });
    var close = function () {
      box.classList.remove('open');
      box.setAttribute('aria-hidden', 'true');
      boxImg.removeAttribute('src');
      document.body.style.overflow = '';
    };
    box.addEventListener('click', close);
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && box.classList.contains('open')) close();
    });
  }

  /* ---- reveal on scroll ------------------------------------------------
     Fade-up matching the personal site (14px travel, .6s ease, threshold .08),
     plus a short stagger and a single trigger per element. Which elements take
     part is decided in the markup (class="reveal") and the hidden state lives
     in the stylesheet, so it is in place at first paint -- this file only ever
     adds .is-in. Only opacity and transform animate, so nothing here moves the
     layout or shifts an anchor target. */
  if (document.documentElement.classList.contains('js-reveal')) {
    var STEP = 70, MAX_DELAY = 280;
    var revealed = Array.prototype.slice.call(document.querySelectorAll('.reveal'));

    var show = function (el, i) {
      if (i) el.style.setProperty('--rd', Math.min(i * STEP, MAX_DELAY) + 'ms');
      el.classList.add('is-in');
    };

    if ('IntersectionObserver' in window) {
      var ro = new IntersectionObserver(function (entries) {
        entries.filter(function (en) { return en.isIntersecting; })
          // whatever crosses in the same frame is staggered top-to-bottom, so a
          // row of cards cascades while a lone paragraph still appears at once
          .sort(function (a, b) { return a.boundingClientRect.top - b.boundingClientRect.top; })
          .forEach(function (en, i) { show(en.target, i); ro.unobserve(en.target); });
      }, { threshold: 0.08 });
      revealed.forEach(function (el) { ro.observe(el); });
    } else {
      revealed.forEach(function (el) { show(el, 0); });
    }
  }

  /* ---- scroll-spy ------------------------------------------------------
     Position-based rather than IntersectionObserver-based: the sections here
     differ a lot in height, and comparing intersectionRatio (which is relative
     to each target's own size) let a tall section outrank the one actually
     under the nav bar. This picks the last target whose top has passed the
     sticky bar, which is unambiguous at any section height. */
  var links = Array.prototype.slice.call(document.querySelectorAll('.nav a[href^="#"]'));
  var spied = [];
  links.forEach(function (l) {
    var el = document.getElementById(l.getAttribute('href').slice(1));
    if (el) spied.push({ link: l, el: el });
  });

  if (spied.length) {
    var queued = false;

    var spy = function () {
      queued = false;
      // Anchor jumps land a section top at html{scroll-padding-top}; read that
      // value so the highlight line and the landing position cannot drift apart.
      var pad = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop);
      var line = (pad || 72) + 10;
      var active = null;
      spied.forEach(function (s) {
        if (s.el.getBoundingClientRect().top <= line) active = s;
      });
      // the last section rarely reaches the line, so claim it at the page foot
      if (window.innerHeight + window.pageYOffset >=
          document.documentElement.scrollHeight - 2) active = spied[spied.length - 1];
      spied.forEach(function (s) { s.link.classList.toggle('is-active', s === active); });
    };

    var queue = function () {
      if (queued) return;
      queued = true;
      window.requestAnimationFrame(spy);
    };

    window.addEventListener('scroll', queue, { passive: true });
    window.addEventListener('resize', queue);
    spy();
  }
})();
