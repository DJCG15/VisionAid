// Vision Aid — interfaz móvil.
// Flujo: foto -> /api/describe (descripción + ¿hay texto?) -> audio
//        si hay texto: Sí -> /api/read-text -> audio | No -> fin

const $ = (id) => document.getElementById(id);

const el = {
  home: $("screen-home"),
  result: $("screen-result"),
  inputs: [$("input-camera"), $("input-upload")],
  preview: $("preview"),
  status: $("status"),
  statusText: $("status-text"),
  descriptionBlock: $("description-block"),
  description: $("description"),
  replayDescription: $("replay-description"),
  question: $("question"),
  yes: $("answer-yes"),
  no: $("answer-no"),
  textBlock: $("text-block"),
  text: $("text"),
  replayText: $("replay-text"),
  error: $("error"),
  restartBlock: $("restart-block"),
  restart: $("restart"),
  restartTop: $("restart-top"),
  player: $("player"),
};

const state = { imageId: null, descriptionAudio: null, textAudio: null, previewUrl: null };

// ---------- Audio ----------
// Los móviles (sobre todo iOS) solo dejan reproducir audio tras un toque del usuario.
// Al tocar un botón se "desbloquea" el reproductor con un audio vacío; después ya puede
// sonar solo cuando llega la respuesta del servidor.
const SILENCE =
  "data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=";
let unlocked = false;

function unlockAudio() {
  if (unlocked) return;
  unlocked = true;
  el.player.src = SILENCE;
  el.player.play().catch(() => {});
}

let speakingButton = null;

function play(url, button) {
  stopSpeakingIndicator();
  el.player.src = url;
  speakingButton = button;
  el.player
    .play()
    .then(() => button.classList.add("is-speaking"))
    .catch(() => {
      // Reproducción automática bloqueada: el botón "Escuchar" queda a mano.
      speakingButton = null;
      button.focus();
    });
}

function stopSpeakingIndicator() {
  if (speakingButton) speakingButton.classList.remove("is-speaking");
  speakingButton = null;
}

el.player.addEventListener("ended", stopSpeakingIndicator);
el.player.addEventListener("pause", stopSpeakingIndicator);

// ---------- Pantallas ----------

function setStatus(text) {
  el.status.hidden = !text;
  el.statusText.textContent = text || "";
}

function showError(message) {
  setStatus("");
  el.error.textContent = message;
  el.error.hidden = false;
  el.restartBlock.hidden = false;
}

function reset() {
  el.player.pause();
  state.imageId = state.descriptionAudio = state.textAudio = null;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  el.inputs.forEach((input) => (input.value = ""));
  for (const block of [el.descriptionBlock, el.question, el.textBlock, el.error, el.restartBlock]) {
    block.hidden = true;
  }
  el.restartTop.hidden = true;
  el.result.hidden = true;
  el.home.hidden = false;
  window.scrollTo(0, 0);
  $("home-title").focus?.();
}

async function postJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "El servidor no ha podido procesar la petición.");
  return data;
}

// ---------- Paso 1: describir la imagen ----------

async function handleImage(file) {
  if (!file) return;
  el.home.hidden = true;
  el.result.hidden = false;
  el.restartTop.hidden = false;
  state.previewUrl = URL.createObjectURL(file);
  el.preview.src = state.previewUrl;
  el.preview.alt = "Imagen que se está analizando";
  setStatus("Analizando la imagen… puede tardar unos segundos.");

  const form = new FormData();
  form.append("image", file);
  try {
    const data = await postJson("/api/describe", { method: "POST", body: form });
    state.imageId = data.image_id;
    state.descriptionAudio = data.audio_url;

    setStatus("");
    el.preview.alt = data.description;
    $("caption").textContent = data.caption;
    el.description.textContent = data.description;
    el.descriptionBlock.hidden = false;
    el.question.hidden = !data.has_text;
    el.restartBlock.hidden = data.has_text;
    el.description.focus({ preventScroll: true });
    play(data.audio_url, el.replayDescription);
  } catch (error) {
    showError(
      error instanceof TypeError
        ? "No se ha podido conectar con el servidor. Comprueba que el móvil está en la misma red Wi-Fi."
        : error.message,
    );
  }
}

// ---------- Paso 2: leer el texto (solo si se pulsa «Sí») ----------

async function readText() {
  unlockAudio();
  el.question.hidden = true;
  el.player.pause();
  setStatus("Leyendo el texto… puede tardar un poco más.");
  el.status.scrollIntoView({ behavior: "smooth", block: "center" });
  try {
    const data = await postJson("/api/read-text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: state.imageId }),
    });
    state.textAudio = data.audio_url;
    setStatus("");
    // Si el texto estaba en otro idioma y se ha traducido, el original va encima.
    $("text-original").textContent = data.text;
    $("text-original").hidden = !data.translated;
    el.text.textContent = data.spanish || "No se ha podido leer ningún texto en la imagen.";
    el.textBlock.hidden = false;
    el.restartBlock.hidden = false;
    el.text.focus({ preventScroll: true });
    el.textBlock.scrollIntoView({ behavior: "smooth", block: "start" });
    play(data.audio_url, el.replayText);
  } catch (error) {
    showError(error.message);
  }
}

// ---------- Eventos ----------

for (const input of el.inputs) {
  // El toque en el botón cuenta como gesto del usuario: se desbloquea el audio.
  document.querySelector(`label[for="${input.id}"]`).addEventListener("click", unlockAudio);
  input.addEventListener("change", () => handleImage(input.files[0]));
}

el.yes.addEventListener("click", readText);
el.no.addEventListener("click", () => {
  el.player.pause();
  el.question.hidden = true;
  el.restartBlock.hidden = false;
  el.restart.focus();
});
el.replayDescription.addEventListener("click", () => play(state.descriptionAudio, el.replayDescription));
el.replayText.addEventListener("click", () => play(state.textAudio, el.replayText));
el.restart.addEventListener("click", reset);
el.restartTop.addEventListener("click", reset);
