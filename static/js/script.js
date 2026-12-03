document.addEventListener('click', function (event) {
  const btn = event.target.closest('#toggleTextBtn');
  if (!btn) return;

  const container = document.getElementById('jupyterContainer');
  if (!container) return;

  const expandido = container.classList.toggle('full-text-mode');

  if (expandido) {
    btn.innerHTML = '➖ Recolher Texto';
    btn.classList.remove('btn-outline-secondary');
    btn.classList.add('btn-primary');
  } else {
    btn.innerHTML = '🔍 Expandir Texto Completo';
    btn.classList.remove('btn-primary');
    btn.classList.add('btn-outline-secondary');
  }
});