'use strict';
const form = document.getElementById('form');
const error = document.getElementById('error');
const submit = document.getElementById('submit');

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  error.textContent = '';
  submit.disabled = true;
  submit.textContent = 'Verifying…';
  try {
    const r = await fetch('/api/login', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      credentials: 'same-origin',
      body: JSON.stringify({
        user: document.getElementById('user').value.trim(),
        password: document.getElementById('password').value,
      }),
    });
    if (r.ok) { location.replace('/'); return; }
    const j = await r.json().catch(() => ({}));
    error.textContent = j.error || `Sign-in failed (${r.status}).`;
    document.getElementById('password').select();
  } catch {
    error.textContent = 'Device unreachable.';
  }
  submit.disabled = false;
  submit.textContent = 'Sign in';
});
