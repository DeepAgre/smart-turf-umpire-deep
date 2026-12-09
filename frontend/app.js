const $ = id => document.getElementById(id);
const canvas = $("canvas"), player = $("player");
const base = "/api/umpire/";
const reviewHistory = new Map();
const batchSelection = new Set();
let batch = null, refreshing = false;
let currentReview = null, cameraConnected = false, cameraReady = false;
let currentTracking = null, finishedTracking = null;
let bounceResultKey = "";
let autoCamera = false, cameraCursor = null, nextCameraReview = 0, cameraCoverageGap = 0;
let clipPreviewEnd = null;
let recordings = [], libraryKey = "";
let umpireReplay = null, replayEpoch = 0;
const videoQuery = id => "?video_id=" + encodeURIComponent(id);
const activeQuery = () => videoQuery(state.video_id);
const getState = id => api("state" + videoQuery(id));
let state = {}, points = [], background = null, dirty = false, busy = false, decisionKey = "";
async function api(path, payload) {
  const options = payload === undefined ? {} : payload instanceof FormData
    ? {method:"POST", body:payload}
    : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)};
  const result = await fetch(base + path, options);
  if (!result.ok) {
    const message = (await result.json().catch(() => ({}))).detail;
    if (typeof message === "string") throw Object.assign(Error(message), {status:result.status});
    if (path === "calibration" && Array.isArray(message)) {
      const fields = message.map(item => item.loc?.[1]);
      if (fields.some(field => ["bowler_reference", "release_point", "batsman_point"].includes(field))) {
        throw Error("Restart the Smart Turf Umpire server and refresh. The running server still expects the old calibration.");
      }
      if (fields.includes("line")) throw Error("Click both ends of the painted middle line.");
      if (fields.includes("pitch")) throw Error("Click all four pitch corners, starting at the bowler’s end.");
    }
    throw Error(Array.isArray(message) ? message[0]?.msg || "The request could not be saved." :
      "The request failed (HTTP " + result.status + ").");
  }
  return result.json();
}
function problem(message) {
  $("error").textContent = message;
  $("error").hidden = !message;
  if ($("analysis-error")) {
    $("analysis-error").textContent = message;
    $("analysis-error").hidden = !message;
  }
}
async function action(fn) {
  if (busy) return;
  busy = true;
  problem("");
  render();
  try { await fn(); } catch (err) { problem(err.message); }
  finally { busy = false; render(); }
}
async function library() {
  recordings = await api("videos");
  renderLibrary();
}
function renderLibrary() {
  const key = JSON.stringify([recordings, state.video_id]);
  if (key === libraryKey) return;
  libraryKey = key;
  const menu = $("recordings");
  menu.replaceChildren(new Option("Choose a recording", ""));
  menu.options[0].disabled = true;
  for (const item of recordings) menu.add(new Option(item.name + " · " + item.status, item.id));
  menu.value = state.video_id || "";
  $("library").replaceChildren();
  $("batch-recordings").replaceChildren();
  for (const item of recordings) {
    const label = document.createElement("label");
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = batchSelection.has(item.id);
    check.onchange = () => {
      if (check.checked) batchSelection.add(item.id);
      else batchSelection.delete(item.id);
      render();
    };
    label.append(check, item.name, item.status === "Needs calibration" ? " · Needs calibration" : "");
    $("batch-recordings").append(label);
    const row = element("div", "");
    row.className = "video-row";
    const open = element("button", item.name);
    open.className = "recording";
    open.setAttribute("aria-pressed", item.id === state.video_id);
    open.onclick = () => action(() => select(item.id));
    const counts = element("span", item.status + " · " + item.deliveries + " deliveries · " +
      item.legal + " legal · " + item.no_ball + " no-ball");
    const remove = element("button", "Remove");
    remove.setAttribute("aria-label", "Remove " + item.name + " from library");
    remove.onclick = () => action(async () => {
      await api("remove", {video_id:item.id});
      batchSelection.delete(item.id);
      await library();
      if (item.id === state.video_id) {
        if (recordings.length) await select(recordings[0].id);
        else {
          state = {}; points = []; dirty = false; background = null;
          player.removeAttribute("src"); player.load(); draw();
        }
      }
    });
    row.append(open, counts, remove);
    $("library").append(row);
  }
}
$("recordings").onchange = e => action(() => select(e.target.value));
const switchVideo = step => action(() => {
  const index = recordings.findIndex(item => item.id === state.video_id) + step;
  return select(recordings[index]?.id);
});
$("previous").onclick = () => switchVideo(-1);
$("next").onclick = () => switchVideo(1);
$("camera").onclick = () => action(async () => {
  await api("camera/connect", {device:0});
  cameraConnected = true;
  cameraReady = false;
  reviewHistory.delete("live-camera");
  cameraCursor = null;
  cameraCoverageGap = 0;
  state = {video_id:"live-camera", video_meta:{}};
  currentReview = null;
  stopUmpireReplay();
  player.pause(); player.hidden = true;
  background = null; points = []; dirty = false; draw();
});
$("disconnect").onclick = () => action(async () => {
  await api("camera/disconnect", {});
  cameraConnected = false; cameraReady = false;
  autoCamera = false;
  $("camera-preview").hidden = true;
  player.hidden = false;
  if (state.video_id === "live-camera") {
    state = {}; currentReview = null; background = null; points = []; draw();
    if (recordings.length) await select(recordings[0].id);
  }
});
const isLive = () => state.video_id === "live-camera";
async function frame(time, restore) {
  player.pause();
  await api("calibration/still", {video_id:state.video_id,time_s:time || 0});
  const img = new Image();
  img.src = base + "calibration/still.jpg" + activeQuery() + "&t=" + Date.now();
  await img.decode();
  background = img;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const cal = restore && state.calibration;
  points = cal ? [cal.p1, cal.p2, ...(cal.pitch || [])].filter(Boolean) : [];
  $("verified").checked = !!cal?.verified;
  dirty = !cal;
  draw();
}
async function select(id, {fromReviewLink = false} = {}) {
  if (!id) return;
  if (currentTracking) throw Error("Wait for the current ball-tracking run to finish or cancel it first.");
  autoCamera = false;
  state = await api("select", {video_id:id});
  dirty = false;
  player.hidden = false;
  $("camera-preview").hidden = true;
  stopUmpireReplay();
  finishedTracking = null;
  $("tracking-video").pause();
  $("tracking-video").removeAttribute("src");
  $("tracking-video").hidden = true;
  sessionStorage.removeItem("ballTrackingJob");
  sessionStorage.setItem("umpireVideo", id);
  player.src = base + "video" + videoQuery(id) + "&playback=1";
  background = null;
  points = [];
  draw();
  await frame(state.calibration?.reference_frame / state.video_meta.fps || 0, !!state.calibration);
  $("calibration-details").open = !state.calibration?.verified;
  if (state.frames_processed && state.running) $("tracking").src = base + "frame.jpg" + activeQuery() + "&t=" + Date.now();
}
async function loadSavedReview() {
  if (!state.video_id || isLive()) return;
  const model = $("review-model").value;
  const previous = reviewHistory.get(state.video_id) || [];
  if (previous.some(job => job.model === model)) return;
  const saved = await api("saved-review" + activeQuery() + "&model=" + model);
  if (saved) reviewHistory.set(state.video_id, [...previous, saved]);
}
function draw() {
  canvas.hidden = !background;
  if (!background) return;
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  ctx.drawImage(background,0,0);
  const size = Math.max(14,w/58);
  ctx.lineWidth = Math.max(2,w/500);
  if (points.length >= 2) {
    const [[x,y],[u,v], first, second] = points;
    const ref = second && first.map((value, index) => (value + second[index]) / 2);
    const length = Math.hypot(u-x,v-y) || 1;
    const nx = (y-v)/length, ny = (u-x)/length;
    if (ref) {
      const sign = Math.sign((ref[0]-x)*nx+(ref[1]-y)*ny);
      for (const bowler of [true,false]) {
        const k = sign*(bowler ? 1 : -1), span = 3*Math.hypot(w,h);
        const a = [x-ny*span,y+nx*span], b = [x+ny*span,y-nx*span];
        ctx.fillStyle = bowler ? "rgba(205,102,42,.19)" : "rgba(49,181,140,.18)";
        ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);
        ctx.lineTo(b[0]+nx*k*span,b[1]+ny*k*span);ctx.lineTo(a[0]+nx*k*span,a[1]+ny*k*span);ctx.fill();
        const label = bowler ? "BOWLER SIDE" : "BATSMAN SIDE";
        ctx.font = "bold "+size+"px sans-serif";
        const tx = Math.max(4, Math.min(w-ctx.measureText(label).width-8,(x+u)/2+nx*k*size*2));
        const ty = Math.max(size+4, Math.min(h-4,(y+v)/2+ny*k*size*2));
        ctx.strokeStyle="#14241c";ctx.strokeText(label,tx,ty);ctx.fillStyle="white";ctx.fillText(label,tx,ty);
      }
    }
    ctx.strokeStyle="white";ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
  }
  if (points.length > 2) {
    ctx.strokeStyle = "#ffe29b";
    ctx.beginPath();
    ctx.moveTo(...points[2]);
    for (const corner of points.slice(3)) ctx.lineTo(...corner);
    if (points.length === 6) ctx.closePath();
    ctx.stroke();
  }
  points.forEach(([x,y]) => {ctx.beginPath();ctx.arc(x,y,size/4,0,2*Math.PI);ctx.fillStyle="#ffe29b";ctx.fill();ctx.strokeStyle="#23362d";ctx.stroke();});
  $("step").textContent = ["Click one end of the middle line.","Click the other end.","Click the first corner at the bowler’s end.","Click the other corner at the bowler’s end.","Follow the pitch edge to the batting end and click its first corner.","Click the last corner.","Verify the calibration and save."][points.length];
}
function edited() { dirty=true; $("verified").checked=false; draw(); render(); }
canvas.onclick = e => {
  if (busy || state.running || state.queued || points.length===6) return;
  const r=canvas.getBoundingClientRect();
  points.push([(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height]);
  edited();
};
$("undo").onclick=()=>{points.pop();edited();};
$("clear").onclick=()=>{points=[];edited();};
$("verified").onchange=()=>{dirty=true;render();};
function selectedClipRange() {
  const start=Number($("clip-start").value), end=Number($("clip-end").value), duration=player.duration;
  if (!Number.isFinite(start) || !Number.isFinite(end) || !Number.isFinite(duration) ||
      start<0 || end>duration || end-start<1) return null;
  return {start,end};
}
function updateClipRange() {
  const range=selectedClipRange(), duration=player.duration;
  $("clip-start").max=Number.isFinite(duration)?duration:"";
  $("clip-end").max=Number.isFinite(duration)?duration:"";
  if (range) {
    const length=range.end-range.start;
    $("clip-duration").textContent=length.toFixed(1)+" s selected";
    $("clip-range-help").textContent="Selected source range: "+range.start.toFixed(2)+"–"+range.end.toFixed(2)+" s.";
  } else {
    $("clip-duration").textContent="Clip range needs attention";
    $("clip-range-help").textContent="Choose a start and end within the video; the clip must be at least 1 second long.";
  }
  render();
}
$("clip-start").oninput=$("clip-end").oninput=updateClipRange;
$("mark-clip-start").onclick=()=>{ $("clip-start").value=player.currentTime.toFixed(2);updateClipRange(); };
$("mark-clip-end").onclick=()=>{ $("clip-end").value=player.currentTime.toFixed(2);updateClipRange(); };
player.addEventListener("loadedmetadata",()=>{
  $("clip-start").value="0";
  $("clip-end").value=player.duration.toFixed(2);
  clipPreviewEnd=null;
  updateClipRange();
});
player.addEventListener("timeupdate",()=>{
  if (clipPreviewEnd!=null && player.currentTime>=clipPreviewEnd) {
    player.pause();clipPreviewEnd=null;
  }
});
$("preview-clip").onclick=()=>{
  const range=selectedClipRange();
  if (!range) {problem("Choose a valid clip range of at least 1 second first.");return;}
  problem("");clipPreviewEnd=range.end;player.currentTime=range.start;player.play().catch(()=>{});
};
$("clip-start-frame").onclick=()=>action(async()=>{
  const range=selectedClipRange();
  if(!range)throw Error("Choose a valid clip range first.");
  await frame(range.start,false);
});
$("upload").onchange = () => action(async () => {
  let last;
  for (const file of $("upload").files) {
    const body = new FormData();
    body.append("file", file);
    last = await api("upload", body);
  }
  await library();
  if (last) await select(last.id);
  $("upload").value = "";
});
$("capture").onclick=()=>action(()=>frame(player.currentTime,false));
$("save").onclick=()=>action(async()=>{
  state.calibration=await api("calibration",{video_id:state.video_id,line:points.slice(0,2),
    pitch:points.slice(2),verified:$("verified").checked,band_px:state.calibration?.band_px ?? 6,line_convention:state.calibration?.line_convention ?? "review"});
  if (!isLive()) state=await getState(state.video_id);
  dirty=false;
  $("calibration-details").open=false;
});
function submitReview(scope, endTime = player.currentTime, automatic = false) {
  return action(async () => {
    const range = scope === "clip" ? selectedClipRange() : null;
    if (scope === "clip" && !range) throw Error("Choose a valid clip range of at least 1 second first.");
    const time = isLive() || scope === "clip" ? null : endTime;
    player.pause();
    stopUmpireReplay();
    if (scope === "window" && !isLive() && endTime !== player.currentTime) player.currentTime = endTime;
    const job = await api("review", {video_id:state.video_id, time_s:time,
      model:$("review-model").value, scope, start_s:range?.start, end_s:range?.end,
      camera_after_s:automatic ? cameraCursor : null});
    if (automatic) job.automatic = true;
    currentReview = job;
    sessionStorage.setItem("umpireReview", JSON.stringify({id:job.id, model:job.model}));
    render();
  });
}
$("start").onclick = () => action(async () => {
  const range = selectedClipRange();
  if (!range) throw Error("Choose a clip range of at least half a second first.");
  if (!state.video_id || isLive()) throw Error("Load a video before starting ball tracking.");
  if (!state.calibration?.verified || !state.calibration?.pitch || dirty)
    throw Error("Verify and save the pitch calibration before analyzing this clip.");
  player.pause();
  finishedTracking = null;
  const output = $("tracking-video");
  output.pause(); output.removeAttribute("src"); output.hidden = true;
  currentTracking = await api("tracking", {video_id:state.video_id,
    start_s:range.start, end_s:range.end, model:$("review-model").value,
    color_mode:$("ball-color").value, small_ball_search:$("small-ball-search").checked,
    trajectory_mode:$("trajectory-mode").value});
  sessionStorage.setItem("ballTrackingJob", currentTracking.id);
});
$("redraw-trail").onclick = () => action(async () => {
  if (!finishedTracking || currentTracking) return;
  currentTracking = await api("tracking/" + finishedTracking.id + "/render", {trajectory_mode:$("trajectory-mode").value});
  sessionStorage.setItem("ballTrackingJob", currentTracking.id);
});
$("review-recording").onclick = () => submitReview("recording");
$("review-selected").onclick = () => action(async () => {
  const ids = recordings.filter(item => batchSelection.has(item.id));
  batch = {pending: ids.map(item => item.id), model: $("review-model").value, results: []};
  await startNextBatchReview();
});
$("stop-batch").onclick = () => {
  if (batch) batch.pending.length = 0;
  render();
};
async function startNextBatchReview() {
  while (batch?.pending.length) {
    const id = batch.pending.shift();
    try {
      const job = await api("review", {video_id:id, model:batch.model, scope:"recording"});
      currentReview = job;
      sessionStorage.setItem("umpireReview", JSON.stringify({id:job.id, model:job.model}));
      return;
    } catch (error) {
      batch.results.push((recordings.find(item => item.id === id)?.name || id) + " · " + error.message);
    }
  }
  if (batch) $("batch-status").textContent = batch.results.join("\n");
  batch = null;
}
$("auto-camera").onclick = () => {
  autoCamera = !autoCamera;
  if (autoCamera) {
    cameraCursor = null;
    nextCameraReview = 0;
    cameraCoverageGap = 0;
  }
  render();
  if (autoCamera) refresh();
};
$("review-model").onchange = () => render();
$("cancel-review").onclick = () => action(async () => {
  currentReview = await api("review/" + currentReview.id + "/cancel", {});
});
$("cancel-tracking").onclick = () => action(async () => {
  if (currentTracking) currentTracking = await api("tracking/" + currentTracking.id + "/cancel", {});
});
function element(tag,text) {const el=document.createElement(tag);el.textContent=text;return el;}
const replayOverlay = $("replay-overlay");
const closeup = $("replay-closeup");

function stopUmpireReplay() {
  replayEpoch++;
  if (!umpireReplay) return;
  umpireReplay = null;
  player.pause();
  player.controls = true;
  player.playbackRate = 1;
  $("replay-view").classList.remove("replaying");
  $("replay-view").classList.remove("theater");
  $("studio-mode").textContent = $("status").textContent;
  for (const tile of $("replay-timeline").children) tile.removeAttribute("aria-current");
  for (const id of ["replay-controls", "replay-overlay", "replay-verdict", "replay-closeup"]) $(id).hidden = true;
  $("replay-position").textContent = "";
  $("replay-contact").textContent = "Select a delivery to view bounce evidence.";
  $("replay-measurements").replaceChildren();
  $("replay-bounce").disabled = true;
  $("bounce-frame-controls").hidden = true;
}

function replayNumber(number) {
  const delivery = state.deliveries?.find(row => row.delivery === number);
  if (delivery) replay(delivery);
}

function replay(delivery) {
  if (isLive() || !delivery.trajectory?.length) return;
  const samples = delivery.trajectory;
  const fps = delivery.reviewJob.fps || state.video_meta.fps;
  if (!(fps > 0)) return;
  const first = samples[0], last = samples.at(-1);
  const candidate = !delivery.bounce_point || delivery.contact_evidence_type === "credible_unconfirmed_contact";
  const frame = delivery.bounce_frame ?? delivery.candidate?.frame;
  const contact = delivery.bounce_point || delivery.candidate?.point;
  const timeOf = index => {
    if (index == null) return null;
    return samples.find(s => s.frame === index)?.time_s ?? first.time_s + (index - first.frame) / fps;
  };
  const contactTime = contact ? timeOf(frame) : null;
  const decisionTime = delivery.bounce_point ? contactTime :
    Math.max(last.time_s, timeOf(delivery.termination_frame) ?? last.time_s);
  const start = Math.max(0, first.time_s - .40);
  const end = Math.min(player.duration || delivery.replay_end_s,
                       Math.max(last.time_s, decisionTime, contactTime ?? 0) + .60);
  umpireReplay = {delivery, samples, fps, start, end, contact, contactTime, frame, candidate, decisionTime};
  const epoch = ++replayEpoch;
  $("replay-view").classList.add("replaying");
  $("studio-mode").textContent = "Umpire replay";
  updateDeliveryTimeline(delivery.delivery);
  $("replay-measurements").replaceChildren();
  $("replay-contact").textContent = contact ? "Waiting for contact" : "Bounce evidence unavailable";
  player.controls = false;
  for (const id of ["replay-controls", "replay-evidence", "replay-overlay"]) $(id).hidden = false;
  $("replay-verdict").hidden = true;
  closeup.hidden = true;
  $("delivery").value = String(delivery.delivery);
  $("replay-position").textContent = "Delivery " + delivery.delivery + " of " + state.deliveries.length;
  $("replay-prev").disabled = delivery.delivery <= 1;
  $("replay-next").disabled = delivery.delivery >= state.deliveries.length;
  $("replay-bounce").disabled = contactTime == null;
  $("bounce-frame-controls").hidden = frame == null || !contact;
  $("bounce-prev").disabled = frame === 0;
  $("bounce-next").disabled = false;
  const seek = $("replay-seek");
  seek.min = start; seek.max = end; seek.value = start;
  player.currentTime = start;
  if (!document.fullscreenElement && delivery.delivery === 1) $("replay-view").scrollIntoView({block:"nearest"});
  player.play().catch(e => { if (epoch === replayEpoch && e.name !== "AbortError") problem(e.message); });
  if (player.requestVideoFrameCallback) {
    const nextFrame = (_, metadata) => {
      if (epoch !== replayEpoch) return;
      if (!player.seeking) updateReplay(metadata.mediaTime);
      if (epoch === replayEpoch) player.requestVideoFrameCallback(nextFrame);
    };
    player.requestVideoFrameCallback(nextFrame);
  }
}

function replayGeometry(delivery) {
  const calibration = delivery.reviewJob.replay_calibration || state.calibration;
  const isSavedCalibration = !!delivery.reviewJob.replay_calibration;
  const pitch = delivery.pitch_polygon_at_contact || calibration?.pitch;
  if (!calibration?.p1 || !calibration.p2) return {pitch};
  const aligned = isSavedCalibration && delivery.pitch_polygon_at_contact && calibration.pitch;
  const shift = aligned ? pitch[0].map((v, i) => v - calibration.pitch[0][i]) : [0, 0];
  const offset = point => point?.map((v, i) => v + shift[i]);
  return {pitch, line:[offset(calibration.p1), offset(calibration.p2)], bowler:offset(calibration.bowler_reference)};
}

function updateReplay(time) {
  const current = umpireReplay;
  if (!current || player.seeking || !player.videoWidth || player.readyState < 2) return;
  const {delivery, samples, fps, start, end, contact, contactTime, frame, candidate, decisionTime} = current;
  if (time < start - 1/fps) return;
  if (time >= end && !player.paused) {
    if ($("replay-auto-next").checked && delivery.delivery < state.deliveries.length) {
      replayNumber(delivery.delivery + 1);
      return;
    }
    player.pause();
  }
  $("replay-seek").value = Math.min(end, time);
  $("replay-time").textContent = formatReplayTime(Math.max(0, Math.min(end, time) - start)) +
    " / " + formatReplayTime(end - start);
  const shown = time >= decisionTime - .001;
  const verdict = $("replay-verdict");
  if (shown && verdict.hidden) {
    verdict.className = delivery.outcome.toLowerCase();
    verdict.replaceChildren(
      element("span", "Delivery " + delivery.delivery + " · " + evidenceLabel(delivery)),
      element("strong", ({LEGAL:"✓", NO_BALL:"⚠", REVIEW:"!"}[delivery.outcome] || "") + " " + delivery.outcome_label),
      element("span", delivery.prediction_reason || delivery.reason)
    );
  }
  verdict.hidden = !shown;
  const contactVisible = contactTime != null && time >= contactTime - .001;
  const zoom = contactTime != null && time >= contactTime - .16 && time <= contactTime + .38;
  const setting = $("replay-speed").value;
  const speed = setting === "auto" ? (zoom && $("replay-slow").checked ? .65 : .85) : Number(setting);
  if (player.playbackRate !== speed) player.playbackRate = speed;
  $("replay-contact").textContent = contact == null ? "Bounce evidence unavailable" :
    contactVisible ? (candidate ? "Candidate contact" : "First-bounce estimate") + " · Frame " + frame +
      " · (" + contact.join(", ") + ") px" : "Bounce evidence ahead";
  if (shown && !$("replay-measurements").childElementCount) drawReplayMeasurements(current);
  if (!shown && $("replay-measurements").childElementCount) $("replay-measurements").replaceChildren();

  const width = player.videoWidth, height = player.videoHeight;
  if (replayOverlay.width !== width || replayOverlay.height !== height) {
    replayOverlay.width = width; replayOverlay.height = height;
    $("replay-view").style.setProperty("--replay-ratio", width / height);
  }
  const ctx = replayOverlay.getContext("2d");
  // Present the decoded frame and its graphics on the same surface. Embedded
  // browsers can lose the separate native video layer during compositing.
  ctx.drawImage(player, 0, 0, width, height);
  const geometry = replayGeometry(delivery);
  drawReplayOverlay(ctx, geometry, current, time, contactVisible);
  if (current.manualFrame != null || (current.pinnedContact && contactVisible && !zoom && $("replay-zoom").checked)) return;
  closeup.hidden = !zoom || !$("replay-zoom").checked;
  if (!zoom && contactVisible && $("replay-zoom").checked && !current.loadingContactFrame) {
    current.loadingContactFrame = true;
    showBounceFrame(frame, false);
  }
  if (!closeup.hidden) {
    const size = Math.min(width, height, Math.max(150, Math.round(width * .18)));
    const x = Math.max(0, Math.min(width-size, contact[0]-size/2));
    const y = Math.max(0, Math.min(height-size, contact[1]-size/2));
    if (closeup.width !== 360 || closeup.height !== 360) {closeup.width = 360; closeup.height = 360;}
    const crop = closeup.getContext("2d");
    crop.drawImage(player, x, y, size, size, 0, 0, 360, 360);
    crop.save();
    crop.scale(360/size, 360/size);
    crop.translate(-x, -y);
    if (geometry.line) replayLine(crop, geometry.line, "#fff", 2);
    if (contactVisible) replayMarker(crop, contact, candidate);
    crop.restore();
    const shownFrame = Math.round(samples[0].frame + (time - samples[0].time_s) * fps);
    crop.fillStyle = "#14251f"; crop.fillRect(0, 0, 360, 30);
    crop.font = "bold 16px Segoe UI"; crop.fillStyle = "white";
    crop.fillText("Playback · approx. frame " + shownFrame, 10, 21);
  }
}

function formatReplayTime(seconds) {
  const ticks = Math.floor(seconds * 10);
  return Math.floor(ticks / 600) + ":" + String(Math.floor(ticks / 10) % 60).padStart(2, "0") + "." + ticks % 10;
}

function drawReplayMeasurements({delivery, frame}) {
  const panel = $("replay-measurements");
  const title = element("p", delivery.outcome_label + " · " + evidenceLabel(delivery));
  title.className = "evidence-title " + delivery.outcome.toLowerCase();
  const reason = element("p", delivery.prediction_reason || delivery.reason);
  reason.className = "evidence-reason";
  const grid = document.createElement("dl");
  grid.className = "evidence-grid";
  const values = [
    ["Contact frame", frame],
    ["Middle-line distance", delivery.signed_px == null ? null :
      Math.abs(delivery.signed_px) + " px " + (delivery.signed_px > 0 ? "bowler side" : delivery.signed_px < 0 ? "batter side" : "on line")],
    ["Contact uncertainty", delivery.contact_measurement_uncertainty_px == null ? null : "±" + delivery.contact_measurement_uncertainty_px + " px"],
    ["Decision tolerance", $("decision-mode").value === "prototype" && delivery.decision_tolerance_px != null ? delivery.decision_tolerance_px + " px" : null],
  ];
  for (const [label, value] of values) {
    if (value == null) continue;
    const cell = document.createElement("div");
    cell.append(element("dt", label), element("dd", String(value)));
    grid.append(cell);
  }
  panel.replaceChildren(title, reason, grid);
}

function updateDeliveryTimeline(number) {
  for (const tile of $("replay-timeline").children) {
    const active = Number(tile.dataset.delivery) === number;
    if (active) {
      tile.setAttribute("aria-current", "true");
      const timeline = tile.parentElement;
      if (tile.offsetLeft < timeline.scrollLeft || tile.offsetLeft + tile.offsetWidth > timeline.scrollLeft + timeline.clientWidth) {
        timeline.scrollTo({left: Math.max(0, tile.offsetLeft - 8), behavior:"instant"});
      }
    } else tile.removeAttribute("aria-current");
  }
}

document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("replay-view").classList.contains("theater")) {
    $("replay-view").classList.remove("theater");
    return;
  }
  if (!umpireReplay || event.altKey || event.ctrlKey || event.metaKey || event.repeat ||
      event.target.closest("input, select, button, summary, textarea, [contenteditable]")) return;
  const shortcuts = {" ": "replay-play", ArrowLeft:"replay-prev", ArrowRight:"replay-next", r:"replay-repeat", f:"replay-fullscreen"};
  const command = shortcuts[event.key.length === 1 ? event.key.toLowerCase() : event.key];
  if (!command) return;
  event.preventDefault();
  $(command).click();
});

function replayLine(ctx, points, color, width, closed = false) {
  if (points.length < 2) return;
  ctx.beginPath(); ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  if (closed) ctx.closePath();
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
}

function replayMarker(ctx, [x,y], candidate) {
  const color = candidate ? "#ffad44" : "#ffe359";
  replayLine(ctx, [[x-12,y],[x+12,y]], color, 3);
  replayLine(ctx, [[x,y-12],[x,y+12]], color, 3);
  ctx.beginPath(); ctx.arc(x,y,8,0,2*Math.PI); ctx.strokeStyle=color; ctx.stroke();
}

function drawReplayOverlay(ctx, {pitch, line, bowler}, replayState, time, contactVisible) {
  if ($("replay-pitch").checked && pitch?.length && line && bowler) {
    const [a,b] = line;
    const dx=b[0]-a[0], dy=b[1]-a[1], length=Math.hypot(dx,dy);
    if (length > 0) {
      const unit=[dx/length,dy/length], normal=[-unit[1],unit[0]];
      const bowlerSign=Math.sign((bowler[0]-a[0])*normal[0]+(bowler[1]-a[1])*normal[1]);
      const span=3*Math.hypot(ctx.canvas.width,ctx.canvas.height);
      const point=(along,across)=>a.map((v,i)=>v+along*unit[i]+across*normal[i]);
      ctx.save(); ctx.beginPath(); ctx.moveTo(...pitch[0]);
      for (const corner of pitch.slice(1)) ctx.lineTo(...corner);
      ctx.closePath(); ctx.clip();
      for (const [sign,color] of [[bowlerSign,"#e18a4340"],[-bowlerSign,"#12b48245"]]) {
        ctx.beginPath(); ctx.moveTo(...point(-span,0)); ctx.lineTo(...point(span,0));
        ctx.lineTo(...point(span,sign*span)); ctx.lineTo(...point(-span,sign*span));
        ctx.closePath(); ctx.fillStyle=color; ctx.fill();
      }
      ctx.restore();
    }
  }
  if ($("replay-pitch").checked && pitch) replayLine(ctx, pitch, "#ffd381", 2.5, true);
  if (line) replayLine(ctx, line, "#fff", 3);
  const seen = replayState.samples.filter(s => s.time_s <= time + .001);
  if ($("replay-trail").checked) {
    for (let i=1;i<seen.length;i++) {
      if (seen[i].frame === seen[i-1].frame+1)
        replayLine(ctx, [seen[i-1].center,seen[i].center], "#38bdf8", 3);
    }
  }
  const last = seen.at(-1);
  if (last && time - last.time_s < .55/replayState.fps) {
    const [x,y]=last.center, [w,h]=last.size;
    ctx.strokeStyle="#38bdf8"; ctx.lineWidth=2;
    ctx.strokeRect(x-w/2,y-h/2,w,h);
  }
  if (contactVisible) replayMarker(ctx, replayState.contact, replayState.candidate);
}

player.addEventListener("error", () => {
  if (state.video_id) problem("This recording could not be loaded in the player.");
});
for (const event of ["seeked", "timeupdate", "pause"]) player.addEventListener(event, () => {
  if (!player.requestVideoFrameCallback || event !== "timeupdate") updateReplay(player.currentTime);
});
player.addEventListener("ended", () => {
  const current = umpireReplay;
  if (current && $("replay-auto-next").checked && current.delivery.delivery < state.deliveries.length)
    replayNumber(current.delivery.delivery + 1);
});
for (const event of ["play", "pause"]) player.addEventListener(event, () => {
  $("replay-play").textContent = player.paused ? "▶" : "❚❚";
  $("replay-play").setAttribute("aria-label", player.paused ? "Play" : "Pause");
});
$("umpire-replay").onclick = () => replayNumber(1);
$("replay-play").onclick = () => {
  if (!umpireReplay) return;
  if (player.paused && player.currentTime >= umpireReplay.end) replay(umpireReplay.delivery);
  else if (player.paused) player.play().catch(e => problem(e.message));
  else player.pause();
};
$("replay-prev").onclick = () => replayNumber(umpireReplay.delivery.delivery - 1);
$("replay-next").onclick = () => replayNumber(umpireReplay.delivery.delivery + 1);
$("replay-repeat").onclick = () => replay(umpireReplay.delivery);
$("replay-exit").onclick = stopUmpireReplay;
$("replay-seek").oninput = e => {
  umpireReplay.manualFrame = null;
  umpireReplay.pinnedContact = false;
  umpireReplay.loadingContactFrame = false;
  player.currentTime = Number(e.target.value);
};
$("replay-bounce").onclick = () => {
  if (!umpireReplay || umpireReplay.contactTime == null) return;
  umpireReplay.manualFrame = null;
  umpireReplay.pinnedContact = false;
  umpireReplay.loadingContactFrame = false;
  player.currentTime = Math.max(umpireReplay.start, umpireReplay.contactTime - .16);
  player.play().catch(e => problem(e.message));
};
$("bounce-exact").onclick = () => showBounceFrame(umpireReplay.frame);
$("bounce-prev").onclick = () => showBounceFrame((umpireReplay.manualFrame ?? umpireReplay.frame) - 1);
$("bounce-next").onclick = () => showBounceFrame((umpireReplay.manualFrame ?? umpireReplay.frame) + 1);
async function showBounceFrame(index, manual = true) {
  const current = umpireReplay;
  if (!current?.contact || index < 0 || Math.abs(index - current.frame) > 3) return;
  if (manual) {
    player.pause();
    current.manualFrame = index;
    $("bounce-prev").disabled = index <= Math.max(0, current.frame - 3);
    $("bounce-next").disabled = index >= current.frame + 3;
  }
  const d = current.delivery;
  const mode = $("decision-mode").value;
  const url = base + "review/" + d.reviewJob.id + "/delivery/" + d.evidenceDelivery +
    "/bounce-frame/" + index + "?mode=" + mode;
  try {
    const response = await fetch(url);
    if (!response.ok) throw Error("Source frame unavailable");
    const [x,y,size] = response.headers.get("X-Crop-Origin").split(",").map(Number);
    const bitmap = await createImageBitmap(await response.blob());
    if (current === umpireReplay && (manual ? current.manualFrame === index :
         current.manualFrame == null && player.currentTime > current.contactTime + .38)
         && $("replay-zoom").checked) {
      closeup.width = closeup.height = 360;
      const ctx = closeup.getContext("2d");
      ctx.drawImage(bitmap, 0, 0, 360, 360);
      ctx.save(); ctx.scale(360/size, 360/size); ctx.translate(-x,-y);
      const {line} = replayGeometry(d);
      if (line) replayLine(ctx, line, "#fff", 2);
      if (index === current.frame) replayMarker(ctx, current.contact, current.candidate);
      ctx.restore();
      ctx.fillStyle = "#14251f"; ctx.fillRect(0,0,360,30);
      ctx.fillStyle = "white"; ctx.font = "bold 16px Segoe UI";
      ctx.fillText((index === current.frame ? (current.candidate ? "Candidate · " : "Contact · ") : "") + "Source frame " + index,10,21);
      closeup.hidden = false;
      if (!manual) current.pinnedContact = true;
    }
    bitmap.close();
  } catch (error) {
    if (manual && current === umpireReplay && current.manualFrame === index) {
      closeup.hidden = true;
      $("replay-contact").textContent = error.message;
    }
  }
}
for (const id of ["replay-speed", "replay-zoom", "replay-trail", "replay-pitch", "replay-slow"])
  $(id).onchange = () => updateReplay(player.currentTime);
$("replay-zoom").onchange = () => {
  if (!umpireReplay) return;
  if (!$("replay-zoom").checked) closeup.hidden = true;
  else if (umpireReplay.manualFrame != null) showBounceFrame(umpireReplay.manualFrame);
  else {
    umpireReplay.pinnedContact = false;
    umpireReplay.loadingContactFrame = false;
    updateReplay(player.currentTime);
  }
};
$("studio-fullscreen").onclick = $("replay-fullscreen").onclick = async () => {
  const view = $("replay-view");
  if (view.classList.contains("theater")) {
    view.classList.remove("theater");
    return;
  }
  if (document.fullscreenElement) {
    await document.exitFullscreen();
    return;
  }
  const target = umpireReplay ? view : document.documentElement;
  try {
    await target.requestFullscreen();
    if (document.fullscreenElement) return;
  } catch {
    // Embedded browsers can restrict the native fullscreen API.
  }
  view.classList.add("theater");
};
$("replay").onclick = () => {
  const selected = state.deliveries?.find(d => String(d.delivery) === $("delivery").value);
  if (selected && !isLive()) replay(selected);
};
$("delivery").onchange = () => {
  $("replay").disabled = isLive() || !$("delivery").value;
  const delivery = state.deliveries.find(d => String(d.delivery) === $("delivery").value);
  if (delivery) replay(delivery);
};
function evidenceLabel(delivery) {
  if (delivery.outcome === "REVIEW") return delivery.bounce_point ? "Unresolved · Boundary or calibration" : "Unresolved · Insufficient bounce evidence";
  if (delivery.prediction_basis === "no_confirmed_bounce_rule") return "Provisional · No confirmed bounce";
  if (delivery.prediction_status === "provisional") return "Provisional · Low confidence";
  if (delivery.prediction_status === "verified") return "Verified · " + delivery.evidence_level;
  return "Evidence status unavailable";
}
function deliveries() {
  const model = $("review-model").value;
  const mode = $("decision-mode").value;
  const jobs = (reviewHistory.get(state.video_id) || []).filter(j => j.model === model && j.prediction_mode === "binary");
  const key = JSON.stringify([state.video_id, model, mode, jobs.map(j => j.id), currentReview?.id]);
  const timeline = [];
  for (const job of jobs) {
    if (job.status !== "finished") continue;
    if (job.scope === "recording") timeline.length = 0;
    for (const result of job.deliveries) {
      const match = timeline.findIndex(d => job.live
        ? Math.abs(job.start_s + result.start_time_s - (d.reviewJob.start_s + d.start_time_s)) <= 0.20
        : (result.bounce_frame != null && d.bounce_frame === result.bounce_frame) ||
          (result.frame_start === d.frame_start && result.frame_end === d.frame_end));
      const row = {...result, evidenceDelivery:result.delivery, reviewJob:job};
      if (match < 0) timeline.push(row);
      else if (timeline[match].prediction_status !== "verified" || row.prediction_status === "verified") timeline[match] = row;
    }
  }
  state.deliveries = timeline.sort((a,b) => a.reviewJob.live ? 0 : a.frame_start-b.frame_start)
    .map((row,index) => ({...row, ...(mode === "prototype" ? row.prototype_prediction : null), delivery:index+1}));
  $("umpire-replay").hidden = isLive() || !state.deliveries?.length;
  if(decisionKey===key)return;
  const timelinePanel = $("replay-timeline");
  const canReplay = !isLive() && !!state.deliveries?.length;
  timelinePanel.hidden = !canReplay;
  $("replay-view").classList.toggle("has-review", canReplay);
  if (!umpireReplay) {
    $("replay-evidence").hidden = !canReplay;
    $("replay-position").textContent = "";
    $("replay-contact").textContent = "Select a delivery to view bounce evidence.";
    $("replay-measurements").replaceChildren();
    $("replay-bounce").disabled = true;
  }
  timelinePanel.replaceChildren();
  if (canReplay) for (const delivery of state.deliveries) {
    const tile = document.createElement("button");
    tile.type = "button";
    tile.className = "delivery-tile " + delivery.outcome.toLowerCase();
    tile.dataset.delivery = delivery.delivery;
    tile.append(element("span", "Delivery " + delivery.delivery), element("strong", delivery.outcome_label),
                element("small", evidenceLabel(delivery)));
    tile.onclick = () => replay(delivery);
    timelinePanel.append(tile);
  }
  if (umpireReplay) updateDeliveryTimeline(umpireReplay.delivery.delivery);
  decisionKey=key;
  const list=$("decisions");
  list.replaceChildren();
  const results = state.deliveries || [];
  const legal = results.filter(d => d.outcome === "LEGAL").length;
  const noBall = results.filter(d => d.outcome === "NO_BALL").length;
  const provisional = results.filter(d => d.prediction_status === "provisional").length;
  const verified = results.filter(d => d.prediction_status === "verified" && d.outcome !== "REVIEW").length;
  const unresolved = results.filter(d => d.outcome === "REVIEW").length;
  const unobservable = results.filter(d => d.contact_status === "unobservable").length;
  const counts = $("summary");
  counts.replaceChildren();
  for (const [label,value,style] of [["Deliveries",results.length,""],["FAIR DELIVERY",legal,"legal"],["NO-BALL",noBall,"no_ball"],["Undetermined",unresolved,"review"]]) {
    const count = element("div","");
    count.className = style;
    count.append(element("strong",String(value)),element("span",label));
    counts.append(count);
  }
  $("result-meta").textContent = verified + " evidence-verified · " +
    provisional + " provisional · " + unresolved + " unresolved" +
    (unobservable ? " (" + unobservable + " contacts unobservable)" : "") + " · " +
    jobs.filter(j => j.status === "failed").length + " processing failures";
  const breakdown = $("breakdown");
  breakdown.replaceChildren();
  if (results.length) {
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    for (const label of ["Delivery","Start","Prediction","Model","YOLO ball confidence","Evidence"]) head.append(element("th",label));
    const body = table.createTBody();
    for (const d of [...results].sort((a,b) => a.delivery-b.delivery)) {
      const row = body.insertRow();
      const link = element("button", "Delivery " + d.delivery);
      link.onclick = () => isLive() ? document.getElementById("delivery-" + d.delivery)?.scrollIntoView() : replay(d);
      row.insertCell().append(link);
      for (const value of [d.start_time_s.toFixed(2)+" s", d.outcome_label, d.model.toUpperCase(), (d.yolo_near_contact ?? d.peak_yolo_detection)?.confidence.toFixed(3) ?? "—", evidenceLabel(d)]) {
        row.insertCell().textContent = value;
      }
    }
    breakdown.append(table);
  }
  const selected = $("delivery").value;
  $("delivery").replaceChildren(new Option("Choose a delivery", ""));
  for (const delivery of state.deliveries || []) $("delivery").add(new Option("Delivery " + delivery.delivery, delivery.delivery));
  $("delivery").value = selected;
  $("replay").disabled = isLive() || !$("delivery").value;
  const newest = jobs.at(-1);
  if (newest?.release_rejections?.length && !currentReview) {
    for (const rejected of newest.release_rejections) {
      list.append(element("p", "Rejected release candidate · Frame " + rejected.frame + " · " + rejected.reason));
    }
  }
  if (!currentReview && newest?.status === "finished" && !newest.deliveries.length) {
    const card = element("article", "");
    const verdict = element("h3", "No verified delivery in this interval");
    verdict.className = "review";
    card.append(verdict, element("p", newest.live ?
      "YOLO ran on the camera buffer. The tracker could not verify a bowling release." :
      "YOLO ran on " + newest.start_s.toFixed(2) + "–" + newest.end_s.toFixed(2) +
      " s. The tracker could not verify a bowling release in that interval."));
    if (!newest.live && newest.scope === "window") {
      card.append(element("p", "For a delivery after this interval, play past the bounce or move the review window forward."));
      const duration = state.video_meta.duration_s;
      const next = Math.min(duration, newest.end_s + 5);
      if (next - newest.end_s >= 1 / newest.fps) {
        const button = element("button", "Review through " + next.toFixed(2) + " s");
        button.onclick = () => submitReview("window", next);
        card.append(button);
      }
    }
    list.append(card);
  }
  if (!state.deliveries?.length) {
    if (!list.childElementCount) {
      list.textContent = currentReview ? "Analysis in progress." : (newest?.status === "cancelled" ?
        "Analysis cancelled." : newest?.error || "Waiting for a delivery.");
    }
    return;
  }
  for(const d of state.deliveries){
    const card=element("article","");
    card.id = "delivery-" + d.delivery;
    const verdict = d.outcome_label;
    const title=element("h3",verdict);
    title.className = d.outcome.toLowerCase();
    const number = element("span", "Delivery " + d.delivery);
    number.className = "delivery-number";
    card.append(number, title);
    card.append(element("p", d.model.toUpperCase()+" · "+d.start_time_s.toFixed(2)+"–"+d.end_time_s.toFixed(2)+
      " s · source frames "+d.frame_start+"–"+d.frame_end));
    card.append(element("p", "Release verified · Frame " + d.release_verified_frame));
    const checkpoint = d.checkpoint?.split(/[\\/]/).at(-1) ?? d.model.toUpperCase();
    card.append(element("p", "YOLO " + checkpoint + " · Bounce engine " +
      (d.reviewJob.bounce_engine?.toUpperCase() ?? "not recorded") +
      (mode === "prototype" && d.decision_tolerance_px != null ? " · Decision tolerance " + d.decision_tolerance_px + " px" : " · Strict policy")));
    const observation = d.yolo_near_contact ?? d.peak_yolo_detection;
    card.append(element("p", observation ? (d.yolo_near_contact ? "YOLO near contact " : "Peak YOLO ball confidence ")+observation.confidence.toFixed(3)+
      " · frame "+observation.frame : "YOLO confidence near contact unavailable"));
    const confidence = evidenceLabel(d);
    const badge = element("span", confidence);
    badge.className = d.provisional ? "confidence low" : "confidence";
    const reasonLabels = {pitch:"Pitch sideline", middle_line:"Middle line", calibration:"Calibration", alignment:"Camera alignment"};
    const reasonLabel = reasonLabels[d.decision_boundary];
    card.append(badge, element("p", reasonLabel ? reasonLabel + " · " + d.reason : d.reason));
    if (d.prediction_reason && d.prediction_reason !== d.reason) card.append(element("p", d.prediction_reason));
    const contactEvidence = {
      airborne_crossing: "Full toss · Airborne crossing verified through frame " + d.crossing_verified_frame,
      fitted_contact_with_consecutive_turn: "First contact fitted from consecutive approach and rebound frames",
      fitted_contact: "First contact fitted from measured trajectory",
      credible_unconfirmed_contact: "Credible first-contact estimate · Strict confirmation did not pass",
      unconfirmed_candidate: "Possible first contact remains unconfirmed",
      none: "First contact could not be established"
    }[d.contact_evidence_type];
    if (d.contact_status === "unobservable") {
      card.append(element("p", "First contact unobservable · Frame and position unavailable"));
    } else if (contactEvidence) card.append(element("p", contactEvidence));
    if (d.pitch_boundary_signed_px != null) {
      const edge = d.pitch_boundary_signed_px;
      const point = edge === 0 ? "on the edge" : Math.abs(edge) + " px " + (edge > 0 ? "inside" : "outside");
      const status = {inside:"Confirmed inside", outside:"Confirmed outside", boundary_overlap:"Uncertainty overlaps the edge"};
      card.append(element("p", "Pitch width · " + status[d.pitch_status] + " · fitted point " + point +
        (d.limiting_pitch_clearance_px == null
          ? " · position uncertainty ±" + d.pitch_uncertainty_px + " px"
          : " · limiting edge clearance " + d.limiting_pitch_clearance_px +
            " px · uncertainty toward that edge ±" + d.pitch_uncertainty_px + " px")));
    }
    if (d.tracking) {
      const tracked = ["observed_yolo", "recovered_crop", "recovered_appearance", "recovered_bracket"]
        .reduce((total, key) => total + (d.tracking[key] ?? 0), 0);
      card.append(element("p", "Ball track · " + tracked + " measured frames · " + d.tracking.missing_count + " missing"));
    }
    if(d.bounce_point) card.append(element("p",[(d.prediction_confidence==="low"?"Estimated contact":"First bounce")+" at "+d.bounce_time_s+" s",
      "Frame "+d.bounce_frame,"("+d.bounce_point.join(", ")+") px",
      d.distance_px == null ? "" : d.distance_px+" px from middle line ("+
        (d.signed_px > 0 ? "bowler side" : d.signed_px < 0 ? "batter side" : "on line")+")",
      d.contact_measurement_uncertainty_px == null ? "" :
        "Contact uncertainty ±"+d.contact_measurement_uncertainty_px+" px perpendicular to line",
      d.uncertainty_px==null ? "" : "Verification band ±"+d.uncertainty_px+" px"].filter(Boolean).join(" · ")));
    if (d.normalized_pitch_contact) {
      const [width, length] = d.normalized_pitch_contact;
      card.append(element("p", "Ground contact · " + (width * 100).toFixed(1) +
        "% across pitch · " + (length * 100).toFixed(1) + "% from bowler’s end"));
    }
    if(!d.bounce_point && d.candidate) card.append(element("p","Unconfirmed candidate · Frame "+d.candidate.frame+
      " · ("+d.candidate.point.join(", ")+") px"));
    const replayButton = element("button", "Replay delivery");
    replayButton.onclick = () => replay(d);
    if (!isLive() && d.frame_start != null) card.append(replayButton);
    if(d.evidence?.length){
      const details=element("details","");details.append(element("summary","View delivery evidence"));
      details.ontoggle=()=>{if(!details.open||details.children.length>1)return;
        for(const kind of [...d.evidence].sort((a,b) => Number(b === "strip") - Number(a === "strip"))){const img=new Image();img.alt=kind+" evidence for delivery "+d.delivery;
          img.className="evidence";img.src=base+"review/"+d.reviewJob.id+"/delivery/"+d.evidenceDelivery+"/evidence/"+kind;details.append(img);}
      };card.append(details);
    }
    list.append(card);
  }
}
$("decision-mode").onchange = () => { stopUmpireReplay(); render(); };
function render() {
  const lock=busy||state.running||state.queued, selected=!!state.video_id;
  renderLibrary();
  $("review-selected").disabled = busy || !!currentReview || !!batch || !batchSelection.size;
  $("stop-batch").hidden = !batch;
  if (batch) $("batch-status").textContent = [
    currentReview ? "Analysing " + (recordings.find(item => item.id === currentReview.video_id)?.name || currentReview.video_id) : "",
    batch.pending.length + " waiting",
    ...batch.results
  ].filter(Boolean).join("\n");
  $("upload").disabled = busy || !!currentTracking;
  $("mark-clip-start").disabled=busy||!state.video_id||isLive();
  $("mark-clip-end").disabled=busy||!state.video_id||isLive();
  $("preview-clip").disabled=busy||!selectedClipRange()||isLive();
  $("clip-start").disabled=busy||!state.video_id||isLive();
  $("clip-end").disabled=busy||!state.video_id||isLive();
  $("clip-start-frame").disabled=lock||!state.video_id||isLive();
  $("camera").disabled = busy || cameraConnected || !!currentReview;
  $("disconnect").hidden = !cameraConnected;
  $("disconnect").disabled = busy || !!currentReview;
  const index = recordings.findIndex(item => item.id === state.video_id);
  $("recordings").disabled = busy || !!currentReview || !!currentTracking;
  $("previous").disabled = busy || !!currentReview || !!currentTracking || index <= 0;
  $("next").disabled = busy || !!currentReview || !!currentTracking || index >= recordings.length-1;
  for(const id of ["capture","verified"]) $(id).disabled=lock||!selected;
  for(const id of ["clear","undo"]) $(id).disabled=lock||!points.length;
  $("save").disabled=lock||points.length!==6||!dirty;
  $("start").disabled=busy||!!currentTracking||!selectedClipRange()||!selected||isLive()||
    !state.calibration?.verified||!state.calibration?.pitch||dirty;
  $("review-recording").hidden = isLive();
  $("auto-camera").hidden = !isLive() || !cameraConnected;
  $("auto-camera").disabled = !autoCamera && $("start").disabled;
  $("auto-camera").setAttribute("aria-pressed", String(autoCamera));
  $("auto-camera").textContent = autoCamera ? "Stop automatic camera analysis" : "Start automatic camera analysis";
  $("review-recording").disabled = lock||!!currentReview||!state.calibration?.pitch||!state.calibration?.verified||dirty||isLive();
  $("review-model").disabled = !!currentTracking;
  $("ball-color").disabled = !!currentTracking;
  $("small-ball-search").disabled = !!currentTracking;
  $("trajectory-mode").disabled = !!currentTracking;
  $("redraw-trail").hidden = !finishedTracking || !!currentTracking;
  $("redraw-trail").disabled = busy || !!currentTracking;
  $("calStatus").textContent=dirty?"Unsaved calibration":state.calibration?(state.calibration.verified?"Verified calibration":"Saved as unverified"):"";
  if (!isLive()) $("meta").textContent=selected?state.video_meta.duration_s+" s · "+state.video_meta.fps.toFixed(2)+" fps":"Choose a recording to begin.";
  const progress = $("progress");
  $("cancel-review").hidden = !currentReview;
  $("cancel-review").disabled = busy || !["queued", "processing"].includes(currentReview?.status);
  $("cancel-tracking").hidden = !currentTracking;
  $("cancel-tracking").disabled = busy || !["queued", "processing"].includes(currentTracking?.status);
  const trackingJob = currentTracking || finishedTracking;
  if (currentTracking) {
    const done = currentTracking.processed_frames ?? 0;
    const total = currentTracking.total_frames ?? 0;
    const percent = total ? Math.floor(done / total * 100) : 0;
    progress.value = total ? done / total : 0;
    $("status").textContent = currentTracking.status === "queued" ? "Queued" :
      currentTracking.status === "cancelling" ? "Cancelling" :
      currentTracking.stage === "rendering" ? "Drawing ball paths…" :
      currentTracking.stage === "recovering" ? "Checking earlier release frames…" :
      currentTracking.stage === "recovering_shots" ? "Checking outgoing ball flight…" :
      currentTracking.stage === "encoding" ? "Preparing playback…" : "Tracking · " + percent + "%";
    $("stats").textContent = done + " / " + total + " frames · " +
      (currentTracking.candidate_detections ?? 0) + " ball candidates";
  } else if (finishedTracking?.status === "finished") {
    progress.value = 1;
    $("status").textContent = "Complete";
    $("stats").textContent = finishedTracking.model.toUpperCase() + " · " + finishedTracking.seconds +
      " s · " + finishedTracking.processed_frames + " frames processed · " +
      (finishedTracking.tracked_frames == null ? finishedTracking.candidate_detections + " candidates (previous tracker)" :
        finishedTracking.tracked_frames + " frames with a tracked ball") + " · " + finishedTracking.track_candidates + " track paths" +
        (finishedTracking.interpolated_positions ? " · " + finishedTracking.interpolated_positions + " estimated positions" : "") +
        (finishedTracking.recovered_shot_frames ? " · " + finishedTracking.recovered_shot_frames + " outgoing frames recovered" : "") +
        (finishedTracking.inference_reused ? " · trail updated from saved detections" : "");
  } else {
    progress.value = 0;
    $("status").textContent = finishedTracking?.status === "cancelled" ? "Cancelled" : "Ready";
    $("stats").textContent = !state.calibration?.verified || dirty ?
      "Choose a clip range, then verify and save the pitch calibration." :
      "Pitch calibrated. Analyze the selected clip to track the ball and review the first bounce.";
  }
  $("tracking").hidden = true;
  $("tracking-video").hidden = finishedTracking?.status !== "finished";
  const nextBounceKey = JSON.stringify([finishedTracking?.id,currentTracking?.id]);
  if (nextBounceKey !== bounceResultKey) {
    bounceResultKey = nextBounceKey;
    window.dispatchEvent(new CustomEvent("ball-tracking-result",{detail:{job:finishedTracking,processing:!!currentTracking}}));
  }
  $("studio-recording").textContent = isLive() ? "Live camera" : state.video_name || recordings.find(r => r.id === state.video_id)?.name || "No recording selected";
  $("studio-engine").textContent = (trackingJob?.model?.toUpperCase() || $("review-model").value.toUpperCase()) + " · Bounce analysis";
  $("studio-mode").textContent = $("status").textContent;
  deliveries();
}
async function refresh() {
  if (busy || refreshing) return;
  refreshing = true;
  try {
    if (currentTracking) {
      const job = await api("tracking/" + currentTracking.id);
      currentTracking = job;
      if (["finished", "failed", "cancelled"].includes(job.status)) {
        currentTracking = null;
        if (job.status === "finished") {
          sessionStorage.setItem("ballTrackingJob", job.id);
          finishedTracking = job;
          const output = $("tracking-video");
          output.src = base + "tracking/" + job.id + "/video";
          output.hidden = false;
          output.load();
          output.scrollIntoView({behavior:"smooth", block:"center"});
        } else {
          sessionStorage.removeItem("ballTrackingJob");
          if (job.status === "failed") problem(job.error || "Ball tracking failed");
        }
      }
    }
    if (isLive() && cameraConnected) {
      const info = await api("camera/state");
      cameraReady = info.ready;
      $("meta").textContent = info.error || ("Live buffer · " + info.buffer_seconds + " / 20 s" +
        (cameraCoverageGap ? " · " + cameraCoverageGap.toFixed(1) + " s of footage missed" : ""));
      if (!cameraReady && autoCamera) autoCamera = false;
      $("camera-preview").hidden = !info.buffer_seconds;
    }
    if (currentReview) {
      const job = await api("review/" + currentReview.id);
      if (currentReview.reused) job.reused = true;
      if (currentReview.automatic) job.automatic = true;
      if (["finished", "failed", "cancelled"].includes(job.status)) {
        const earlier = reviewHistory.get(job.video_id) || [];
        reviewHistory.set(job.video_id, [...earlier.filter(item => item.id !== job.id), job]);
        currentReview = null;
        sessionStorage.removeItem("umpireReview");
        if (job.automatic) {
          if (job.status === "finished") {
            cameraCursor = job.end_s;
            cameraCoverageGap += job.camera_coverage_gap_s || 0;
          } else autoCamera = false;
        }
        if (job.status === "failed") problem(job.error || "Review failed");
        if (batch) {
          const name = recordings.find(item => item.id === job.video_id)?.name || job.video_id;
          batch.results.push(name + " · " + (job.error || job.status));
          await startNextBatchReview();
        }
      } else currentReview = job;
    }
    render();
    if (autoCamera && isLive() && !$("start").disabled && Date.now() >= nextCameraReview) {
      nextCameraReview = Date.now() + 6000;
      await submitReview("window", 0, true);
    }
  } catch (err) {
    if (currentTracking && err.status === 404) {
      currentTracking = null;
      sessionStorage.removeItem("ballTrackingJob");
      render();
      problem("This tracking run was interrupted. Your recording is saved; start tracking again.");
    } else if (currentReview && err.status === 404) {
      currentReview = null;
      sessionStorage.removeItem("umpireReview");
      render();
      problem("This analysis is no longer active. Start a new review.");
    } else problem(err.message);
  } finally { refreshing = false; }
}
action(async () => {
  await library();
  let savedTracking = sessionStorage.getItem("ballTrackingJob");
  const id = sessionStorage.getItem("umpireVideo");
  if (recordings.some(item => item.id === id)) await select(id);
  if (savedTracking) {
    try {
      const savedJob = await api("tracking/" + savedTracking);
      if (savedJob.video_id !== state.video_id || !["queued", "processing", "cancelling"].includes(savedJob.status)) savedTracking = null;
    } catch (err) {
      if (err.status === 404) savedTracking = null;
      else throw err;
    }
  }
  if (!savedTracking && state.video_id && !isLive()) {
    try {
      const latest = await api("tracking/latest?video_id=" + encodeURIComponent(state.video_id));
      savedTracking = latest.id;
      sessionStorage.setItem("ballTrackingJob", latest.id);
    } catch (err) {
      if (err.status !== 404) throw err;
    }
  }
  if (savedTracking) {
    try {
      const job = await api("tracking/" + savedTracking);
      if (job.video_id === state.video_id && ["queued", "processing", "cancelling"].includes(job.status)) {
        currentTracking = job;
        $("review-model").value = job.model;
        $("ball-color").value = job.color_mode || "lime";
        $("small-ball-search").checked = job.small_ball_search !== false;
        $("trajectory-mode").value = job.trajectory_mode || "smooth";
        sessionStorage.setItem("ballTrackingJob", job.id);
      } else if (job.video_id === state.video_id && job.status === "finished") {
        finishedTracking = job;
        $("review-model").value = job.model;
        $("ball-color").value = job.color_mode || "lime";
        $("small-ball-search").checked = job.small_ball_search !== false;
        $("trajectory-mode").value = job.trajectory_mode || "smooth";
        $("tracking-video").src = base + "tracking/" + job.id + "/video";
        $("tracking-video").hidden = false;
      } else sessionStorage.removeItem("ballTrackingJob");
    } catch (err) {
      if (err.status === 404) sessionStorage.removeItem("ballTrackingJob");
      else throw err;
    }
  }
}).then(() => setInterval(refresh, 1300));

setInterval(() => {
  if (isLive() && cameraConnected && !$("camera-preview").hidden) {
    $("camera-preview").src = base + "camera/frame.jpg?t=" + Date.now();
  }
}, 250);
