/* Exact-source-frame bounce inspection; estimates never replace source pixels. */
(() => {
  "use strict";
  const el = id => document.getElementById(id);
  let job = null, data = null, event = null, frame = 0, point = null, bounds = null;
  let loading = false, processing = false, sequence = 0, objectUrl = null;
  let pointEdited = false;
  const image = el("bounce-image"), video = el("tracking-video");
  const url = path => "/api/umpire/tracking/"+job.id+path;
  const message = text => {el("bounce-message").textContent=text;};
  function showDecision() {
    const decision=data?.decision;
    const box=el("clip-decision");
    box.className="clip-decision "+(decision?.outcome==="LEGAL" ? "legal" :
      decision?.outcome==="NO_BALL" ? "no_ball" : "review");
    const prefix=decision?.status==="provisional" ? "Provisional · " :
      decision?.status==="reviewed" ? "Reviewed contact · " : "";
    el("clip-decision-label").textContent=prefix+(decision?.outcome_label || "REVIEW NEEDED");
    el("clip-decision-reason").textContent=decision?.reason || "Check the first bounce against the calibrated pitch.";
    el("clip-decision-detail").textContent=decision?.source_frame != null ?
      "Source frame "+decision.source_frame+" · contact uncertainty ±"+
      decision.contact_uncertainty_px+" px · "+
      (decision.status==="provisional" ? "Check adjacent frames before relying on this call." :
        "Based on your saved contact point and pitch calibration.") :
      "No fair or no-ball call is made without a usable first bounce.";
  }
  function controls() {
    const ready = !!data && !!bounds && !loading && !processing;
    el("review-bounce-prev").disabled=!ready || frame<=data.start_frame;
    el("review-bounce-next").disabled=!ready || frame>=data.end_frame;
    el("bounce-home").disabled=!ready || !event;
    el("bounce-confirm").disabled=!ready || !point;
    el("bounce-add").disabled=!data || loading || processing;
    el("bounce-update-video").disabled=!data || loading || processing || !data.events.length;
    el("bounce-event").disabled=loading || processing || !data?.events.length;
    el("bounce-zoom").disabled=loading || processing || !data;
  }
  async function response(path,options) {
    const r = await fetch(url(path),options);
    if (!r.ok) {const body=await r.json().catch(()=>({}));throw Error(body.detail || "Could not load bounce review.");}
    return r;
  }
  function paintPoint() {
    const marker=el("bounce-cross");
    marker.hidden=!pointEdited || !point || !bounds;
    if (marker.hidden) return;
    marker.style.left=((point[0]-bounds[0])/(bounds[2]-bounds[0])*100)+"%";
    marker.style.top=((point[1]-bounds[1])/(bounds[3]-bounds[1])*100)+"%";
  }
  function menu(selected) {
    el("bounce-event").replaceChildren(...data.events.map((e,i)=>new Option("Bounce "+(i+1)+" · frame "+e.frame,e.id)));
    if (selected) el("bounce-event").value=selected;
    event=data.events.find(e=>e.id===el("bounce-event").value) || null;
    el("bounce-kind").textContent=event?.status==="reviewed" ? "Reviewed" : event ? "Candidate" : "No candidate";
    if (!event) el("bounce-evidence").textContent="No bounce was established from this track. Pause the video near contact, then add a bounce for review.";
    else if (event.status==="reviewed") el("bounce-evidence").textContent="Bounce frame and contact point selected by you.";
    else {
      const [first,last]=event.frame_interval;
      el("bounce-evidence").textContent=(first!==last ? "Contact timing is uncertain across frames "+first+"–"+last+". " : "Estimated bounce at this sampled frame. ")+
        (Number.isFinite(event.fit_uncertainty_px) ? "Fit spread: "+event.fit_uncertainty_px.toFixed(1)+" source pixels. " : "")+
        "Review the adjacent source frames to check contact.";
    }
  }
  async function showFrame(target,sync=true) {
    const token=++sequence;
    frame=Math.max(data.start_frame,Math.min(data.end_frame,target));
    loading=true;controls();message("Loading source frame "+frame+"…");
    const query=new URLSearchParams({frame:String(frame),zoom:el("bounce-zoom").value==="full" ? "2" : el("bounce-zoom").value});
    if (event) query.set("event_id",event.id);
    if (el("bounce-zoom").value==="full" || !event) query.set("full","true");
    try {
      const r=await response("/bounce-frame?"+query);
      const cropBounds=JSON.parse(r.headers.get("X-Crop-Bounds"));
      const nextUrl=URL.createObjectURL(await r.blob());
      if (token!==sequence) {URL.revokeObjectURL(nextUrl);return;}
      const previous=objectUrl;
      image.src=nextUrl;objectUrl=nextUrl;
      await image.decode();
      if (previous) URL.revokeObjectURL(previous);
      if (token!==sequence) return;
      bounds=cropBounds;image.hidden=false;el("bounce-image-empty").hidden=true;
      if (!point && event) point=[...event.point];
      paintPoint();
      const delta=event ? frame-event.frame : null;
      el("bounce-frame-label").textContent="Source frame "+frame+" · "+(frame/data.fps).toFixed(3)+" s"+
        (delta===0 ? " · bounce frame" : delta!==null ? " · "+(delta>0 ? "+" : "")+delta+(Math.abs(delta)===1 ? " frame" : " frames") : "");
      el("bounce-download").href=nextUrl;el("bounce-download").download="bounce_source_frame_"+frame+".jpg";el("bounce-download").hidden=false;
      if (sync) {video.pause();video.currentTime=(frame-data.start_frame+.5)/data.fps;}
      message("Exact source frame. The target marks a fixed ground location for comparison.");
    } catch (error) {if(token===sequence) message(error.message);}
    finally {if(token===sequence) {loading=false;controls();}}
  }
  function guarded(action) {if(!loading && !processing) action().catch(error=>{message(error.message);loading=false;controls();});}
  el("review-bounce-prev").onclick=()=>guarded(()=>showFrame(frame-1));
  el("review-bounce-next").onclick=()=>guarded(()=>showFrame(frame+1));
  el("bounce-home").onclick=()=>guarded(()=>showFrame(event.frame));
  el("bounce-zoom").onchange=()=>guarded(()=>showFrame(frame,false));
  el("bounce-event").onchange=()=>guarded(async()=>{menu(el("bounce-event").value);point=null;pointEdited=false;await showFrame(event.frame);});
  image.onclick=click=>{
    if(loading || processing || !bounds) return;
    const rect=image.getBoundingClientRect();
    point=[Math.max(0,Math.min(data.width-1,bounds[0]+(click.clientX-rect.left)/rect.width*(bounds[2]-bounds[0]))),
      Math.max(0,Math.min(data.height-1,bounds[1]+(click.clientY-rect.top)/rect.height*(bounds[3]-bounds[1])))];
    pointEdited=true;paintPoint();controls();message("Contact point selected. Save this bounce frame to keep it.");
  };
  el("bounce-add").onclick=()=>guarded(async()=>{
    const target=data.start_frame+Math.floor(video.currentTime*data.fps);
    event=null;point=null;pointEdited=false;el("bounce-event").value="";el("bounce-zoom").value="full";
    el("bounce-kind").textContent="Manual review";
    await showFrame(target);
    message("Click the ground contact point, step through nearby frames, then save the bounce.");
  });
  el("bounce-confirm").onclick=()=>guarded(async()=>{
    loading=true;controls();
    try {
      const r=await response("/bounces",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({event_id:event?.id || null,frame,point})});
      data=await r.json();menu(data.saved_id);showDecision();point=[...event.point];pointEdited=false;
      el("bounce-zoom").value="2";
      await showFrame(event.frame);
      message("Bounce saved. Use Update video marker to include your correction in the recording.");
    } finally {loading=false;controls();}
  });
  el("bounce-update-video").onclick=()=>{if(!loading && !processing) el("redraw-trail").click();};
  window.addEventListener("ball-tracking-result",async ({detail})=>{
    processing=detail.processing;
    if(detail.job?.id===job?.id) {controls();return;}
    ++sequence;job=detail.job;data=null;event=null;bounds=null;point=null;pointEdited=false;loading=false;
    image.hidden=true;el("bounce-cross").hidden=true;el("bounce-download").hidden=true;
    el("bounce-image-empty").hidden=false;el("bounce-image-empty").textContent="Finding bounce candidates…";
    const visible=!!job && job.status==="finished";
    el("bounce-review").hidden=!visible;el("tracking-review-layout").classList.toggle("with-review",visible);
    controls();
    if(!visible) return;
    const id=job.id;
    try {
      const r=await response("/bounces");const found=await r.json();
      if(job?.id!==id) return;
      data=found;menu();showDecision();controls();
      if(event) {el("bounce-zoom").value="2";await showFrame(event.frame,false);}
      else {el("bounce-image-empty").textContent="Pause the video near a bounce and select Add bounce from video.";message(data.note);}
    } catch(error) {if(job?.id===id) message(error.message);}
  });
})();
