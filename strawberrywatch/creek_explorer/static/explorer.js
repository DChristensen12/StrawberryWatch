// The menu button and dark mode, as the website's static/js/site.js does them, and the
// storm buttons on Water chemistry. Every storm is already on the page. This only
// switches which one shows.

const navToggle = document.getElementById('navToggle');
const navLinks = document.getElementById('navLinks');
if (navToggle && navLinks) {
  navToggle.addEventListener('click', () => {
    const open = navLinks.classList.toggle('show');
    navToggle.setAttribute('aria-expanded', String(open));
  });
}

const darkButton = document.getElementById('toggleDarkMode');
const darkIcon = document.getElementById('dark-mode-icon');
const darkLabel = document.getElementById('mode-label');

function showMode(dark) {
  if (darkIcon) darkIcon.textContent = dark ? '☀️' : '🌙';
  if (darkLabel) darkLabel.textContent = dark ? 'Light Mode' : 'Dark Mode';
  if (darkButton) darkButton.setAttribute('aria-pressed', String(dark));
}

showMode(document.body.classList.contains('dark-mode'));
if (darkButton) {
  darkButton.addEventListener('click', () => {
    const dark = !document.body.classList.contains('dark-mode');
    document.body.classList.toggle('dark-mode', dark);
    document.documentElement.classList.toggle('dark', dark);
    try {
      localStorage.setItem('darkMode', String(dark));
    } catch (e) {
      // Storage can be blocked. Then the mode only lasts for this page
    }
    showMode(dark);
  });
}

const pills = document.querySelectorAll('[data-storm-button]');
pills.forEach((pill) => {
  pill.addEventListener('click', () => {
    const chosen = pill.getAttribute('data-storm-button');
    pills.forEach((other) => {
      other.setAttribute('aria-pressed', String(other === pill));
    });
    document.querySelectorAll('[data-storm]').forEach((storm) => {
      storm.hidden = storm.getAttribute('data-storm') !== chosen;
    });
  });
});
