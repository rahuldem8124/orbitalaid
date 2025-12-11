function log(line) {
  const out = document.getElementById("logOutput");
  const p = document.createElement("p");
  p.textContent = line;
  out.appendChild(p);
  out.scrollTop = out.scrollHeight;
}

async function postJSON(url, payload) {
  const res = await fetch(url, {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload || {})
  });
  const data = await res.json();
  if (!res.ok || !data.ok) throw new Error(data.error || "Request failed");
  return data;
}

document.addEventListener("DOMContentLoaded", () => {
  const trainBtn = document.getElementById("trainBtn");
  const predictBtn = document.getElementById("predictBtn");
  const refreshBtn = document.getElementById("refreshBtn");

  trainBtn.addEventListener("click", async () => {
    trainBtn.disabled = true;
    try {
      const trainPath = document.getElementById("trainPath").value.trim();
      const labelCol = document.getElementById("labelColumn").value.trim() || null;
      const thresholdKm = parseFloat(document.getElementById("thresholdKm").value) || 50.0;

      log(`🧠 Training with ${trainPath} (label=${labelCol || "derived"}, thr=${thresholdKm} km) ...`);
      const resp = await postJSON("http://127.0.0.1:5000/train", {
        train_csv: trainPath, label_column: labelCol, threshold_km: thresholdKm
      });
      log("✅ Model trained and saved: " + resp.model_path);
      if (resp.metrics) {
        log(`Accuracy: ${resp.metrics.accuracy.toFixed(4)} | F1: ${resp.metrics.f1.toFixed(4)}`);
        log(resp.metrics.report);
      }
    } catch (e) {
      log("❌ Train error: " + e.message);
    } finally {
      trainBtn.disabled = false;
    }
  });

  predictBtn.addEventListener("click", async () => {
    predictBtn.disabled = true;
    try {
      const testPath = document.getElementById("testPath").value.trim();
      const labelCol = document.getElementById("testLabelColumn").value.trim() || null;
      const thresholdKm = parseFloat(document.getElementById("testThresholdKm").value) || 50.0;

      log(`🔎 Predicting on ${testPath} (label=${labelCol || "none"}, thr=${thresholdKm} km) ...`);
      const resp = await postJSON("http://127.0.0.1:5000/predict", {
        test_csv: testPath, label_column: labelCol, threshold_km: thresholdKm
      });
      log(`Rows: ${resp.rows}`);
      if (resp.metrics) {
        log(`Accuracy: ${resp.metrics.accuracy.toFixed(4)} | F1: ${resp.metrics.f1.toFixed(4)}`);
        log(resp.metrics.report);
      }
      if (resp.preview && resp.preview.length) {
        log("Preview (first few rows):");
        resp.preview.forEach(r => log(JSON.stringify(r)));
      }
    } catch (e) {
      log("❌ Predict error: " + e.message);
    } finally {
      predictBtn.disabled = false;
    }
  });

  // Optional: use refresh to re-run last prediction quickly (or repopulate UI)
  refreshBtn.addEventListener("click", () => {
    log("🔄 Ready. Use Train/Predict buttons above.");
  });
});
