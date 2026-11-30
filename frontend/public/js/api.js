/**
 * api.js talks to our FastAPI backend over HTTP using the browser's `fetch()` API.
 * All URLs start with `/api/...`, which Nginx automatically forwards to the backend container.
 */

/** Helper for GET/POST JSON requests that throws a readable Error if the server returns 4xx/5xx. */
async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        message = typeof errBody.detail === "string"
          ? errBody.detail
          : JSON.stringify(errBody.detail);
      }
    } catch {
      // If the error wasn't JSON (e.g., an Nginx 502 HTML page), keep the HTTP status text.
    }
    throw new Error(message);
  }
  return response.json();
}

export function checkHealth() {
  return requestJson("/api/health", { method: "GET" });
}

export function fetchMetadata() {
  return requestJson("/api/metadata", { method: "GET" });
}

export function runPipeline(payload) {
  return requestJson("/api/process", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runCompareModes(payload) {
  return requestJson("/api/compare", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function inspectSingleToken(payload) {
  return requestJson("/api/token", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runBatchItems(payload) {
  return requestJson("/api/batch", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** Upload a real file using FormData (note: never set Content-Type manually for FormData—the browser adds the boundary!). */
export async function uploadBatchFile({ file, task_mode, use_placeholders, anonymize_pii, text_column }) {
  const form = new FormData();
  form.append("file", file);
  form.append("task_mode", task_mode);
  form.append("use_placeholders", String(use_placeholders));
  form.append("anonymize_pii", String(anonymize_pii));
  if (text_column) {
    form.append("text_column", text_column);
  }

  const response = await fetch("/api/batch/upload", {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    let message = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) message = String(errBody.detail);
    } catch {
      // ignore non-JSON body
    }
    throw new Error(message);
  }
  return response.json();
}

/**
 * Trigger a browser file download from a POST response!
 * Since normal `<a href>` links only send GET requests, we fetch the file as a Blob,
 * create a temporary `blob:` URL, click an invisible `<a>` tag, and clean up memory right after.
 */
async function triggerBlobDownload(url, bodyObj, fallbackName) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(bodyObj),
  });
  if (!response.ok) {
    throw new Error(`Export failed (HTTP ${response.status})`);
  }
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") || "";
  const match = disposition.match(/filename="([^"]+)"/);
  const filename = match ? match[1] : fallbackName;

  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(objectUrl);
}

export function downloadExport(payload, format) {
  return triggerBlobDownload(
    "/api/export",
    { ...payload, format },
    `nlp-result.${format}`
  );
}

export function downloadBatchExport(payload, format) {
  return triggerBlobDownload(
    `/api/batch/export?format=${encodeURIComponent(format)}`,
    payload,
    `nlp-batch.${format}`
  );
}
