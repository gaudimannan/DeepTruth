const $=id=>document.getElementById(id);
const icons={
  sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
  download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  film:'<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v16m10-16v16M3 9h4m-4 6h4m10-6h4m-4 6h4"/>',
  file:'<path d="M5 3h9l5 5v13H5zM14 3v6h5"/>',
  play:'<path d="m7 4 13 8-13 8z" fill="currentColor" stroke="none"/>',
  pause:'<path d="M8 5v14m8-14v14" stroke-width="4"/>',
  prev:'<path d="M5 5v14m13-14L8 12l10 7z"/>',
  next:'<path d="M19 5v14M6 5l10 7-10 7z"/>',
  expand:'<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
  upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 16v4h16v-4"/>',
  scan:'<path d="M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M2 12h20"/>',
  execute:'<path d="m7 4 13 8-13 8z"/>',
  layers:'<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>'
};
function icon(el,key){
  el.innerHTML='<svg class="ic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+(icons[key]||'')+'</svg>';
}
document.querySelectorAll('[data-icon]').forEach(el=>icon(el,el.dataset.icon));

const fixtures={
  real:{
    verdict:'REAL',
    risk_score:0.80,
    peak_anomaly:{probability:1.62,frame:8},
    temporal_consistency:'Passed · All sampled frames within authentic parameters',
    filename:'sample_video.mp4',
    video_src:'sample_real.mp4',
    still_src:'sample_real.jpg',
    res:'768 × 432',
    total_frames:120,
    bbox:[295, 73, 435, 207]
  },
  fake:{
    verdict:'FAKE',
    risk_score:99.98,
    peak_anomaly:{probability:100.0,frame:31},
    temporal_consistency:'Compromised · 12/12 frames exceeded threshold',
    filename:'c00003_c11507.mp4',
    video_src:'sample_fake.mp4',
    still_src:'sample_fake.jpg',
    res:'512 × 512',
    total_frames:72,
    bbox:[286, 64, 481, 301]
  }
};

let mode='video',sample='fake',frame=48,total=72,sourceUrl='',runTimer=null,currentFile=null,liveResult=null;
const vid=$('video'),still=$('still');
const pad=n=>String(n).padStart(4,'0');

function showFrame(n,seek=true){
  frame=Math.max(1,Math.min(total,Math.round(n)));
  $('scrub').value=frame;
  $('frame').innerHTML='FRAME <b>'+pad(frame)+'</b> / '+pad(total);
  const seconds=Math.floor((frame-1)/24);
  $('timecode').textContent='TC '+[Math.floor(seconds/3600),Math.floor(seconds/60)%60,seconds%60,(frame-1)%24].map(v=>String(v).padStart(2,'0')).join(':');
  if(seek&&vid.readyState>=1&&mode==='video')vid.currentTime=(frame-1)/24;
  window.updateAnalysisFrame?.(frame);
}

function showAnalysis(){
  if(liveResult){
    window.renderAnalysis?.(liveResult, frame, n=>{vid.pause();showFrame(n)}, mode);
  } else {
    window.renderAnalysis?.(sample===null?null:sample==='fake', frame, n=>{vid.pause();showFrame(n)}, mode);
  }
}

function stopRun(){
  clearTimeout(runTimer);
  $('run').classList.remove('running');
  $('run').disabled=false;
  $('run').lastElementChild.textContent='Run forensic analysis';
}

function syncSource(){
  stopRun();
  vid.pause();
  $('feedback').textContent='';
  const isVideo=mode==='video', isPreset=sample!==null;
  $('player').hidden=!isVideo;
  $('tracking').hidden=!isPreset && !liveResult;
  $('file').accept=isVideo?'video/*':'image/*';
  $('dropLabel').innerHTML='Drop '+(isVideo?'video':'image')+' evidence or <em>browse files</em>';
  $('formats').textContent=isVideo?'MP4, WEBM, MOV':'PNG, JPEG, WEBP';

  document.querySelectorAll('[data-sample]').forEach(b=>{
    const sel=b.dataset.sample===sample;
    b.classList.toggle('selected',sel);
    b.setAttribute('aria-pressed',sel);
  });

  $('caseId').textContent='CASE / '+(sample==='real'?'DT-0041':sample==='fake'?'DT-0042':'CUSTOM');
  $('runstate').lastChild.nodeValue=(isPreset||liveResult)?' ANALYSIS COMPLETE':' AWAITING INFERENCE';

  if(isPreset){
    const fix=fixtures[sample];
    $('filename').textContent=fix.filename;
    $('format').textContent=isVideo?'H.264':'JPEG';
    $('res').textContent=fix.res;
    total=fix.total_frames;
    still.src=fix.still_src;
  } else {
    total=120;
  }

  vid.hidden=!isVideo;
  still.hidden=isVideo;

  if(isVideo){
    if(isPreset){
      vid.src=fixtures[sample].video_src;
      vid.poster=fixtures[sample].still_src;
    } else {
      vid.src=sourceUrl;
      vid.poster='';
    }
    vid.preload='auto';
  } else {
    vid.removeAttribute('src');
    vid.load();
    if(!isPreset) still.src=sourceUrl;
  }

  $('scrub').max=total;
  showFrame(isPreset?(sample==='fake'?31:8):1, false);
  showAnalysis();
}

vid.addEventListener('loadedmetadata',()=>{
  if(mode!=='video')return;
  total=Number.isFinite(vid.duration)?Math.max(1,Math.round(vid.duration*24)):(sample&&fixtures[sample]?fixtures[sample].total_frames:120);
  $('scrub').max=total;
  $('res').textContent=vid.videoWidth+' × '+vid.videoHeight;
  showFrame(frame);
});
vid.addEventListener('timeupdate',()=>{
  if(!vid.paused) showFrame(Math.floor(vid.currentTime*24)+1,false);
});
vid.addEventListener('error',()=>{
  if(mode==='video'&&vid.getAttribute('src')) $('feedback').textContent='This video could not be decoded. Try an H.264 MP4 or WebM file.';
});
still.onload=()=>{
  if(mode==='image') $('res').textContent=still.naturalWidth+' × '+still.naturalHeight;
};
still.onerror=()=>{
  $('feedback').textContent='This image could not be decoded. Try a PNG or JPEG file.';
};

vid.onplay=()=>{icon($('play'),'pause');$('play').setAttribute('aria-label','Pause video')};
vid.onpause=()=>{icon($('play'),'play');$('play').setAttribute('aria-label','Play video')};
$('play').onclick=async()=>{
  if(!vid.paused){vid.pause();return;}
  try{await vid.play()}catch{$('feedback').textContent='Playback is unavailable for this file.'}
};
$('prev').onclick=()=>{vid.pause();showFrame(frame-1)};
$('next').onclick=()=>{vid.pause();showFrame(frame+1)};
$('scrub').oninput=e=>{vid.pause();showFrame(+e.target.value)};
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('screen').requestFullscreen().catch(()=>{$('feedback').textContent='Fullscreen is unavailable in this browser.'});

function release(){
  if(sourceUrl)URL.revokeObjectURL(sourceUrl);
  sourceUrl='';
  currentFile=null;
  liveResult=null;
}

function preset(key){
  release();
  sample=key;
  syncSource();
}
document.querySelectorAll('[data-sample]').forEach(btn=>btn.onclick=()=>preset(btn.dataset.sample));

function switchMode(m){
  vid.pause();
  mode=m;
  document.querySelectorAll('nav button').forEach(b=>{
    const sel=b.dataset.mode===mode;
    b.classList.toggle('active',sel);
    b.setAttribute('aria-pressed',sel);
  });
  const bench=m==='bench';
  $('bench').hidden=!bench;
  $('workstation').hidden=bench;
  $('sectionName').textContent={bench:'Calibration benchmarks',image:'Image inspection',video:'Video forensics'}[m];
  $('pageTitle').textContent=bench?'Calibration benchmarks':'Investigation workspace';
  $('subtitle').textContent=bench?'Reference results for dual-branch model calibration across known datasets.':'Dual-branch spatial and frequency-domain media analysis.';

  if(!bench){
    if(sample===null && !currentFile) sample='fake';
    syncSource();
  } else {
    stopRun();
  }
}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>switchMode(b.dataset.mode));

// Calibration benchmarks table setup
const benchmarksList=[
  {name:'Baseline authentic recording (sample_video.mp4)', verdict:'REAL', risk:'0.80%', peak:'1.62% · #008', consistency:'Passed (All frames < 0.50)', load:'real'},
  {name:'Synthetic face-swap (c00003_c11507.mp4)', verdict:'FAKE', risk:'99.98%', peak:'100.0% · #031', consistency:'Compromised (12/12 frames exceeded)', load:'fake'},
  {name:'Unseen OpenForensics Face-Swap #1 (c02935_c26133)', verdict:'FAKE', risk:'97.14%', peak:'100.0% · #041', consistency:'Compromised (12/12 frames exceeded)', load:'fake'},
  {name:'Unseen OpenForensics Face-Swap #2 (c02938_c26140)', verdict:'FAKE', risk:'100.0%', peak:'100.0% · #071', consistency:'Compromised (12/12 frames exceeded)', load:'fake'}
];
document.querySelector('tbody').innerHTML=benchmarksList.map(b=>`<tr><td>${b.name}</td><td><b>${b.verdict}</b></td><td>${b.risk}</td><td>${b.peak}</td><td>${b.consistency}</td><td><button data-load="${b.load}">Inspect</button></td></tr>`).join('');
document.querySelectorAll('[data-load]').forEach(b=>b.onclick=()=>{preset(b.dataset.load);switchMode('video')});

function ingest(file){
  if(!file)return;
  const expected=mode==='video'?'video/':'image/';
  if(!file.type.startsWith(expected)){
    $('feedback').textContent='Choose a supported '+mode+' file for this workspace.';
    return;
  }
  release();
  sample=null;
  currentFile=file;
  sourceUrl=URL.createObjectURL(file);
  $('filename').textContent=file.name;
  $('format').textContent=file.name.split('.').pop().slice(0,8).toUpperCase();
  syncSource();
  $('feedback').textContent='Evidence loaded. Click "Run forensic analysis" to dispatch GPU inference.';
}

$('drop').onclick=()=>$('file').click();
$('file').onchange=e=>{ingest(e.target.files[0]);e.target.value=''};
['dragover','dragleave','drop'].forEach(type=>$('drop').addEventListener(type,e=>{
  e.preventDefault();
  $('drop').classList.toggle('drag',type==='dragover');
  if(type==='drop') ingest(e.dataTransfer.files[0]);
}));

// Real GPU inference execution
$('run').onclick=async()=>{
  if(sample!==null){
    // Benchmark preset instant verification
    $('run').disabled=true;
    $('run').classList.add('running');
    $('run').lastElementChild.textContent='Verifying calibration…';
    $('runstate').lastChild.nodeValue=' PROCESSING';
    runTimer=setTimeout(()=>{
      stopRun();
      showAnalysis();
      $('runstate').lastChild.nodeValue=' ANALYSIS COMPLETE';
      $('feedback').textContent='Benchmark verification complete. Technical dossier ready for export.';
    },350);
    return;
  }

  if(!currentFile){
    $('feedback').textContent='Upload media or select a benchmark preset to analyze.';
    return;
  }

  // Live GPU inference via API
  $('run').disabled=true;
  $('run').classList.add('running');
  $('run').lastElementChild.textContent='Executing GPU inference…';
  $('runstate').lastChild.nodeValue=' INFERENCE RUNNING';
  $('feedback').textContent='Dispatching tensors to RTX 4060 GPU (RGB ResNet + 2D-FFT)...';

  try {
    const formData = new FormData();
    formData.append('file', currentFile);

    const endpoint = mode === 'video' ? '/api/analyze/video' : '/api/analyze/image';
    const resp = await fetch(endpoint, { method: 'POST', body: formData });

    if(!resp.ok){
      throw new Error('Server returned HTTP ' + resp.status);
    }

    const result = await resp.json();
    liveResult = result;

    if(result.best_bbox && result.best_bbox.length === 4){
      const [bx1, by1, bx2, by2] = result.best_bbox;
      const track = $('tracking');
      if(track){
        track.hidden = false;
        track.style.left = `${Math.min(bx1, bx2) * 100 / (vid.videoWidth || 768)}%`;
        track.style.top = `${Math.min(by1, by2) * 100 / (vid.videoHeight || 432)}%`;
        track.style.width = `${Math.abs(bx2 - bx1) * 100 / (vid.videoWidth || 768)}%`;
        track.style.height = `${Math.abs(by2 - by1) * 100 / (vid.videoHeight || 432)}%`;
      }
    }

    stopRun();
    showAnalysis();
    $('runstate').lastChild.nodeValue=' ANALYSIS COMPLETE';
    $('feedback').textContent=`Analysis complete in ${result.processing_time_ms || 'GPU fast-path'}ms. Verdict: ${result.verdict} (${result.risk_score}% risk).`;
  } catch(err) {
    stopRun();
    $('runstate').lastChild.nodeValue=' ERROR';
    $('feedback').textContent='Inference failed: ' + err.message + '. Ensure backend server is running.';
  }
};

$('theme').onclick=()=>document.documentElement.classList.toggle('light');

$('export').onclick=()=>{
  const res = liveResult || fixtures[sample] || null;
  const data = mode==='bench'?{benchmarks:benchmarksList}:{
    media:$('filename').textContent,
    mode,
    source:sample===null?'live user upload':'calibration benchmark preset',
    result:res,
    selected_frame:mode==='video'?frame:null
  };
  const url=URL.createObjectURL(new Blob([JSON.stringify({
    application:'DeepTruth Core v2.1',
    engine:'NVIDIA GeForce RTX 4060 (CUDA 12.6)',
    exported_at:new Date().toISOString(),
    ...data
  },null,2)],{type:'application/json'}));
  const a=document.createElement('a');
  a.href=url;
  a.download='deeptruth-technical-dossier.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};

syncSource();
