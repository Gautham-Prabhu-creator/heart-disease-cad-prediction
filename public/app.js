const form = document.querySelector("#prediction-form");
const result = document.querySelector("#result");
const resultContent = document.querySelector("#result-content");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const formData = new FormData(form);
  const payload = {};
  for (const [key, value] of formData.entries()) {
    if (["age", "trestbps", "chol", "thalch", "oldpeak", "ca"].includes(key)) {
      payload[key] = Number(value);
    } else if (["fbs", "exang"].includes(key)) {
      payload[key] = value === "true";
    } else {
      payload[key] = value;
    }
  }

  const submitButton = form.querySelector('button[type="submit"]');
  submitButton.disabled = true;
  submitButton.textContent = "Analysing...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Prediction failed.");

    const positive = data.prediction === 1;
    resultContent.innerHTML = `<strong class="${positive ? "result-positive" : "result-negative"}">${data.classification}</strong><br><span>${positive ? "Elevated likelihood of Coronary Artery Disease detected." : "Low likelihood of Coronary Artery Disease detected."}</span>`;
    result.hidden = false;
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    resultContent.innerHTML = `<strong class="result-positive">${error.message}</strong>`;
    result.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.textContent = "Predict";
  }
});
