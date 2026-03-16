/* ToxiScan — Frontend Logic */

const commentInput = document.getElementById('commentInput');
const charCount    = document.getElementById('charCount');
const analyseBtn   = document.getElementById('analyseBtn');
const clearBtn     = document.getElementById('clearBtn');

const idleState    = document.getElementById('idleState');
const loadingState = document.getElementById('loadingState');
const resultState  = document.getElementById('resultState');
const errorState   = document.getElementById('errorState');

const verdictBadge = document.getElementById('verdictBadge');
const toxicBar     = document.getElementById('toxicBar');
const safeBar      = document.getElementById('safeBar');
const toxicPct     = document.getElementById('toxicPct');
const safePct      = document.getElementById('safePct');
const cleanedText  = document.getElementById('cleanedText');
const confidence   = document.getElementById('confidence');
const errorMsg     = document.getElementById('errorMsg');

// ── character counter ────────────────────────────────────────────────────────
commentInput.addEventListener('input', () => {
  charCount.textContent = commentInput.value.length;
});

// ── sample chips ─────────────────────────────────────────────────────────────
document.querySelectorAll('.sample-chip').forEach(btn => {
  btn.addEventListener('click', () => {
    commentInput.value = btn.dataset.text;
    charCount.textContent = btn.dataset.text.length;
  });
});

// ── clear ────────────────────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  commentInput.value = '';
  charCount.textContent = 0;
  showState('idle');
});

// ── analyse ──────────────────────────────────────────────────────────────────
analyseBtn.addEventListener('click', analyse);
commentInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.ctrlKey) analyse();
});

async function analyse() {
  const comment = commentInput.value.trim();
  if (!comment) {
    showError('Please enter a comment before analysing.');
    return;
  }

  showState('loading');
  analyseBtn.classList.add('loading');
  analyseBtn.querySelector('.btn-text').textContent = 'Analysing…';

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ comment }),
    });
    const data = await res.json();

    if (!res.ok || data.error) {
      showError(data.error || 'Prediction failed. Is the model trained?');
      return;
    }

    renderResult(data);
  } catch (err) {
    showError('Network error – is the Flask server running?');
  } finally {
    analyseBtn.classList.remove('loading');
    analyseBtn.querySelector('.btn-text').textContent = 'Analyse Comment';
  }
}

// ── render result ─────────────────────────────────────────────────────────────
function renderResult(data) {
  const isToxic = data.label === 1;

  verdictBadge.textContent = isToxic ? '☠ TOXIC' : '✓ NON-TOXIC';
  verdictBadge.className   = 'verdict-badge ' + (isToxic ? 'toxic' : 'safe');

  // Reset bars then animate
  toxicBar.style.width = '0%';
  safeBar.style.width  = '0%';
  requestAnimationFrame(() => {
    setTimeout(() => {
      toxicBar.style.width = data.toxic_prob + '%';
      safeBar.style.width  = data.nontoxic_prob + '%';
    }, 50);
  });

  toxicPct.textContent = data.toxic_prob + '%';
  safePct.textContent  = data.nontoxic_prob + '%';

  const conf = Math.max(data.toxic_prob, data.nontoxic_prob);
  confidence.textContent  = conf.toFixed(1) + '% — ' + confLabel(conf);
  cleanedText.textContent = data.cleaned_text || '(empty after preprocessing)';

  showState('result');

  // scroll results into view on mobile
  if (window.innerWidth < 860) {
    document.getElementById('resultPanel')
      .scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

function confLabel(pct) {
  if (pct >= 90) return 'Very High';
  if (pct >= 75) return 'High';
  if (pct >= 60) return 'Moderate';
  return 'Low';
}

// ── state management ──────────────────────────────────────────────────────────
function showState(state) {
  idleState.classList.add('hidden');
  loadingState.classList.add('hidden');
  resultState.classList.add('hidden');
  errorState.classList.add('hidden');

  if (state === 'idle')    idleState.classList.remove('hidden');
  if (state === 'loading') loadingState.classList.remove('hidden');
  if (state === 'result')  resultState.classList.remove('hidden');
  if (state === 'error')   errorState.classList.remove('hidden');
}

function showError(msg) {
  errorMsg.textContent = msg;
  showState('error');
}

// ── nav active state on scroll ────────────────────────────────────────────────
const sections = document.querySelectorAll('section[id]');
const navLinks  = document.querySelectorAll('.pill-nav a');
window.addEventListener('scroll', () => {
  let current = '';
  sections.forEach(s => {
    if (window.scrollY >= s.offsetTop - 120) current = s.id;
  });
  navLinks.forEach(a => {
    a.classList.toggle('active', a.getAttribute('href') === '#' + current);
  });
}, { passive: true });
