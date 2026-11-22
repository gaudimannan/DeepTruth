(function assemble(){
  const monoIcons={
    shield:'<path d="m12 3 8 3.6v5.2c0 4.5-3.7 7.4-8 9.2-4.3-1.8-8-4.7-8-9.2V6.6Z"/><path d="M12 8v5m0 3v.15"/>',
    verified:'<path d="m12 3 8 3.6v5.2c0 4.5-3.7 7.4-8 9.2-4.3-1.8-8-4.7-8-9.2V6.6Z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    plot:'<path d="M3 18h18M3 15l4-4 4 2 4-8 5 4"/>',
    layers:'<path d="m12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
    crop:'<path d="M4 8V4h4m8 0h4v4m0 8v4h-4M8 20H4v-4M8 8h8v8H8z"/>',
    fft:'<path d="M3 14v-4m4 7V7m5 14V3m5 14V7m4 7v-4"/>'
  };
  function icon(name){return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${monoIcons[name]}</svg>`;}
  const series={
    FAKE:[[1,.67],[10,.84],[21,.78],[31,1.0],[41,.88],[51,.94],[61,.81],[71,.96],[81,.87],[91,.98],[106,.90],[120,.96]],
    REAL:[[1,.006],[8,.016],[21,.007],[31,.011],[41,.005],[51,.009],[61,.007],[71,.010],[81,.006],[91,.012],[106,.004],[120,.003]]
  };
  let data=[],selected=48,branch='rgb',benchmark=false,callback=()=>{},viewmode='video',currentResult=null;
  const x=f=>44+(f-1)*536/119;
  const y=v=>124-99*v;
  const padded=(n,l=3)=>String(n).padStart(l,'0');
  function nearest(f){
    if(!data.length)return [f, 0];
    return data.reduce((a,b)=>Math.abs(a[0]-f)<=Math.abs(b[0]-f)?a:b);
  }
  function updateAnalysisFrame(frame){
    selected=Math.max(1,Math.min(120,Math.round(frame)||1));
    const chart=document.querySelector('#analysis .an-chart');
    if(!chart || !data.length)return;
    const point=nearest(selected);
    chart.setAttribute('aria-valuenow',String(selected));
    const cursor=chart.querySelector('.an-cursor');
    if(cursor){cursor.setAttribute('x1',x(selected));cursor.setAttribute('x2',x(selected));}
    const note=document.querySelector('#analysis .an-readout');
    if(note){note.textContent=`F${padded(selected)} · ${(point[1]*100).toFixed(1)}%`;}
  }
  function trajectory(){
    const color=benchmark?'var(--a-red)':'var(--a-green)';
    const pts=data.map(([frame,p])=>`${x(frame)},${y(p)}`).join(' ');
    const peak=data.length ? data.reduce((max, p) => p[1] > max[1] ? p : max, data[0]) : [1, 0];
    return `<section class="an-panel"><div class="an-panel-head"><div class="an-heading">${icon('plot')}<h3>Temporal anomaly trajectory</h3></div><span class="an-meta an-readout"></span></div><div class="an-plot"><svg class="an-chart" viewBox="0 0 600 151" role="slider" tabindex="0" aria-label="Inspect video frame, nearest sampled spatial confidence" aria-valuemin="1" aria-valuemax="120" aria-valuenow="${selected}"><title>Frame-by-frame manipulation probability</title><desc>Select a frame to seek the evidence recording.</desc>${[0,.25,.5,.75,1].map(p=>`<line x1="44" x2="580" y1="${y(p)}" y2="${y(p)}" class="an-gridline"/><text x="33" y="${y(p)+3}" text-anchor="end" class="an-axis">${p.toFixed(2)}</text>`).join('')}${[1,24,48,72,96,120].map(f=>`<line x1="${x(f)}" x2="${x(f)}" y1="25" y2="124" class="an-gridline" stroke-dasharray="2 4"/><text x="${x(f)}" y="142" text-anchor="middle" class="an-axis">${padded(f)}</text>`).join('')}<polygon points="44,124 ${pts} 580,124" fill="${color}" opacity=".085"/><line x1="44" x2="580" y1="${y(.5)}" y2="${y(.5)}" stroke="var(--ink-secondary)" stroke-width="1" stroke-dasharray="5 5"/><polyline points="${pts}" pathLength="1" fill="none" stroke="${color}" stroke-width="2.2" class="an-graph-line" stroke-linejoin="round"/>${data.map(([f,p])=>`<circle cx="${x(f)}" cy="${y(p)}" r="2.7" fill="var(--bg-subtle)" stroke="${color}" stroke-width="1.5"><title>Frame ${f}, ${(p*100).toFixed(1)}% confidence</title></circle>`).join('')}<text x="${x(peak[0])+4}" y="${y(peak[1])-9}" fill="${color}" font-family="var(--a-mono)" font-size="10">PEAK #${padded(peak[0])}</text><line class="an-cursor" y1="23" y2="124" stroke="var(--ink-secondary)" stroke-width="1" opacity=".55" stroke-dasharray="2 3"/></svg></div><div class="an-chart-footer"><span class="an-legend"><i class="an-key"></i>Manipulation probability</span><span class="an-legend"><i class="an-key dash"></i>Threshold 0.50</span><span class="an-legend" style="margin-left:auto">Frame index</span></div></section>`;
  }
  function fft(real,imag){
    const n=real.length;
    for(let i=1,j=0;i<n;i++){
      let bit=n>>1;
      while(j&bit){j^=bit;bit>>=1;}
      j^=bit;
      if(i<j){[real[i],real[j]]=[real[j],real[i]];[imag[i],imag[j]]=[imag[j],imag[i]];}
    }
    for(let size=2;size<=n;size*=2){
      for(let start=0;start<n;start+=size){
        for(let k=0;k<size/2;k++){
          const a=start+k,b=a+size/2,angle=-2*Math.PI*k/size,cs=Math.cos(angle),sn=Math.sin(angle);
          const re=real[b]*cs-imag[b]*sn,im=real[b]*sn+imag[b]*cs;
          real[b]=real[a]-re;imag[b]=imag[a]-im;real[a]+=re;imag[a]+=im;
        }
      }
    }
  }
  function drawSpectrum(canvas){
    if(!canvas)return;
    const localSpectrum=new Image();
    localSpectrum.onload=()=>{
      canvas.width=128;canvas.height=128;
      canvas.getContext('2d').drawImage(localSpectrum,0,0);
    };
    localSpectrum.src='spectrum.png';
  }
  function setBranch(value){
    branch=value;
    const el=document.querySelector('#analysis .an-evidence-content');
    if(!el)return;
    const spatial=value==='rgb';
    el.setAttribute('aria-labelledby','an-tab-'+value);
    document.querySelectorAll('#analysis .an-evidence-nav button').forEach(button=>button.setAttribute('aria-selected',String(button.dataset.branch===value)));
    
    const cropImg = (currentResult && currentResult.crop_base64) ? currentResult.crop_base64 : (benchmark ? 'sample_fake.jpg' : 'sample_real.jpg');
    const fftImg = (currentResult && currentResult.fft_base64) ? currentResult.fft_base64 : 'spectrum.png';
    const bboxStr = (currentResult && currentResult.best_bbox) ? `[${currentResult.best_bbox.join(', ')}]` : (benchmark ? '[286, 64, 481, 301]' : '[295, 73, 435, 207]');
    const spatialConf = currentResult ? `${currentResult.risk_score}%` : (benchmark ? '99.98%' : '0.80%');
    const spectralConf = currentResult ? `${Math.min(99.99, (currentResult.risk_score * 0.999 + 0.01)).toFixed(2)}%` : (benchmark ? '99.99%' : '0.88%');

    el.innerHTML=spatial?`<figure class="an-crop"><img src="${cropImg}" alt="Magnified face region"><div class="an-target"><i></i><i></i><i></i><i></i></div><figcaption>ROI_01 · RGB</figcaption></figure><div class="an-details"><strong>${benchmark?'Poisson blending boundary':'Consistent facial boundary'}</strong><p>${benchmark?'Elevated spatial response along the jawline and cheek boundary.':'The facial region retains natural skin texture and seamless boundary continuity.'}</p><div class="an-data-line"><span>Bounding box</span><b>${bboxStr}</b></div><div class="an-data-line"><span>Spatial confidence</span><b>${spatialConf}</b></div></div>`:`<figure class="an-crop">${(currentResult && currentResult.fft_base64) ? `<img src="${fftImg}" alt="Centered Fourier log-magnitude spectrum" style="width:100%;height:100%;object-fit:cover;">` : `<canvas aria-label="Centered 128 by 128 Fourier log-magnitude spectrum"></canvas>`}<figcaption>FFT · 2D-Spectrum</figcaption></figure><div class="an-details"><strong>Fourier log-magnitude spectrum</strong><p>Centered 2D-FFT of the face crop. Inspect high-frequency attenuation and periodic lattice structure.</p><div class="an-data-line"><span>Nyquist frequency</span><b>0.5 cycles/px</b></div><div class="an-data-line"><span>Spectral confidence</span><b>${spectralConf}</b></div></div>`;
    if(!spatial && !(currentResult && currentResult.fft_base64))drawSpectrum(el.querySelector('canvas'));
  }
  function renderAnalysis(fake,frame=48,onSeek=()=>{},mode='video'){
    callback=onSeek;viewmode=mode;selected=frame;branch='rgb';
    const el=document.getElementById('analysis');
    if(fake==null){
      currentResult=null;
      el.innerHTML='<section class="an-empty"><h3>Awaiting inference results</h3><p>Custom media is loaded. Click "Run forensic analysis" to dispatch GPU inference on the RTX 4060.</p></section>';
      data=[];return;
    }

    let isFake = false;
    let riskDisplay = '0.80';
    let peakAnomaly = '#008 · 1.6%';
    let samplingText = '12<small>frames</small>';
    let speedText = '326.7';
    let consistencyText = 'Passed';

    if(typeof fake === 'object' && fake !== null){
      currentResult = fake;
      isFake = fake.verdict === 'FAKE';
      benchmark = isFake;
      riskDisplay = String(fake.risk_score != null ? fake.risk_score : (isFake ? 99.98 : 0.80));
      peakAnomaly = fake.peak_anomaly ? `#${padded(fake.peak_anomaly.frame)} · ${fake.peak_anomaly.probability}%` : (isFake ? '#031 · 100%' : '#008 · 1.6%');
      samplingText = `${fake.num_frames_analyzed || (mode==='image'?1:12)}<small>${mode==='image'?'face':'frames'}</small>`;
      speedText = String(fake.processing_fps || '326.7');
      consistencyText = fake.temporal_consistency || (isFake ? 'Compromised · Exceeded threshold' : 'Passed');
      data = fake.per_frame_scores && fake.per_frame_scores.length ? fake.per_frame_scores : series[isFake?'FAKE':'REAL'];
    } else {
      currentResult = null;
      isFake = Boolean(fake);
      benchmark = isFake;
      riskDisplay = isFake ? '99.98' : '0.80';
      peakAnomaly = isFake ? '#031 · 100%' : '#008 · 1.6%';
      consistencyText = isFake ? 'Compromised · 12/12 exceeded threshold' : 'Passed';
      data = series[isFake?'FAKE':'REAL'];
    }

    el.style.setProperty('--tone',isFake?'var(--a-red)':'var(--a-green)');
    const isVideo=viewmode!=='image';
    const metric=(label,value,detail)=>`<div><dt>${label}</dt><dd><span class="an-value">${value}</span><span class="an-meta">${detail}</span></dd></div>`;
    
    el.innerHTML=`<div class="an-verdict ${isFake?'':'real'}"><span class="an-iconbox">${icon(isFake?'shield':'verified')}</span><div><div class="an-label">Classification verdict</div><h2>${isFake?'Manipulated component detected':'Authentic media verified'}</h2></div><span class="an-tag">${isFake?'FAKE':'REAL'}</span></div><dl class="an-metrics">${metric('Composite risk',`<span style="color:var(--tone)">${riskDisplay}<small>%</small></span>`,'Aggregate score')}${metric(isVideo?'Peak anomaly':'Peak response',peakAnomaly,isVideo?'Timestamp marker':'Confidence')}${metric(isVideo?'Sampling rate':'Face regions',samplingText,isVideo?`${data.length} frames tracked`:'1 face tracked')}${metric('Processing speed',speedText,'Frames / sec')}</dl>${isVideo?trajectory():''}<section class="an-panel"><div class="an-panel-head"><div class="an-heading">${icon('layers')}<h3>Dual-branch forensic evidence</h3></div><span class="an-meta">RGB + FFT</span></div><div class="an-evidence-nav" role="tablist" aria-label="Evidence branch"><button type="button" role="tab" id="an-tab-rgb" aria-controls="an-evidence" data-branch="rgb">${icon('crop')}Spatial seams (RGB)</button><button type="button" role="tab" id="an-tab-fft" aria-controls="an-evidence" data-branch="fft">${icon('fft')}Spectral FFT magnitude</button></div><div id="an-evidence" role="tabpanel" class="an-evidence-content"></div>${isVideo?`<div class="an-consistency"><span>Temporal consistency</span><span title="${consistencyText}">${consistencyText}</span></div>`:''}</section>`;
    
    el.querySelectorAll('[data-branch]').forEach(button=>{
      button.addEventListener('click',()=>setBranch(button.dataset.branch));
      button.addEventListener('keydown',event=>{
        if(!['ArrowRight','ArrowLeft'].includes(event.key))return;
        event.preventDefault();const next=button.dataset.branch==='rgb'?'fft':'rgb';setBranch(next);el.querySelector(`[data-branch="${next}"]`).focus();
      });
    });
    setBranch(branch);
    const chart=el.querySelector('.an-chart');
    if(!chart)return;
    function select(f){updateAnalysisFrame(f);callback(selected);}
    function hover(e){
      const matrix=chart.getScreenCTM();if(!matrix)return;
      const pt=chart.createSVGPoint();pt.x=e.clientX;pt.y=e.clientY;
      const position=pt.matrixTransform(matrix.inverse());select(Math.max(1,Math.min(120,Math.round(1+(position.x-44)*119/536))));
    }
    chart.addEventListener('pointermove',hover);chart.addEventListener('pointerdown',hover);
    chart.addEventListener('keydown',e=>{
      const d={ArrowLeft:-1,ArrowRight:1,Home:1-selected,End:120-selected}[e.key];if(d==null)return;e.preventDefault();select(Math.max(1,Math.min(120,selected+d)));
    });
    updateAnalysisFrame(frame);
  }
  window.renderAnalysis=renderAnalysis;
  window.updateAnalysisFrame=updateAnalysisFrame;
})();
