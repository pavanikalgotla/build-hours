"use strict";

const form = document.getElementById("ask-form");
const input = document.getElementById("question");
const submit = document.getElementById("submit");
const card = document.getElementById("answer-card");
const answerText = document.getElementById("answer-text");
const citationLink = document.getElementById("citation-link");
const dateLine = document.getElementById("date-line");
const routeLine = document.getElementById("route-line");
const errorBox = document.getElementById("error");

// Clicking an example fills the input; it never auto-submits.
document.querySelectorAll(".example").forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.textContent.trim();
    input.focus();
  });
});

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearError() {
  errorBox.hidden = true;
  errorBox.textContent = "";
}

function render(envelope) {
  answerText.textContent = envelope.answer;
  citationLink.textContent = envelope.citation.label;
  citationLink.href = envelope.citation.url;
  dateLine.textContent = `Last updated from sources: ${envelope.last_updated}`;
  routeLine.textContent = `route: ${envelope.route}`;
  card.hidden = false;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) {
    return;
  }

  clearError();
  submit.disabled = true;
  submit.textContent = "Asking…";

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    if (!response.ok) {
      let detail = `Request failed (${response.status}).`;
      try {
        const body = await response.json();
        if (body && body.detail) {
          detail = body.detail;
        }
      } catch (ignored) {
        /* keep the default message */
      }
      showError(detail);
      card.hidden = true;
      return;
    }

    render(await response.json());
  } catch (err) {
    showError("Could not reach the assistant. Please try again.");
    card.hidden = true;
  } finally {
    submit.disabled = false;
    submit.textContent = "Ask";
  }
});
