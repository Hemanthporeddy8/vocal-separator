// ============================================================
//  Vox Separator — Studio Workspace Engine
// ============================================================

let isProcessing = false;
let progressInterval = null;
let wavesurferMusic = null;
let wavesurferVocal = null;

let isPlaying = false;
let songRid = null; // Backend session ID
let currentPitch = 0;
let currentTempo = 1.0;

// Track Mixer States
let isMutedMusic = false;
let isMutedVocal = false;
let isSoloMusic = false;
let isSoloVocal = false;

// ── Logging & UI Progress ────────────────────────────────────
function log(msg, type = 'info') {
  const box = document.getElementById('logBox');
  if (!box) return;
  const line = document.createElement('div');
  line.className = `log-line log-${type}`;
  line.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
}

function updateProgressUI(pct, label) {
  const bar = document.getElementById('progressBar');
  const txt = document.getElementById('progressLabel');
  if (bar) bar.style.width = pct + '%';
  if (txt) txt.textContent = `${pct}% — ${label}`;
}

function setStatus(msg) {
  const statusText = document.getElementById('statusText');
  if (statusText) statusText.textContent = msg;
}

async function fetchProgress() {
  try {
    const res = await fetch('/api/progress');
    const data = await res.json();
    updateProgressUI(data.percent, data.status);
    if (data.is_done) clearInterval(progressInterval);
  } catch (e) {
    console.error('Progress polling error:', e);
  }
}

// ── Wavesurfer Synchronization ───────────────────────────────
function initWaveformVisualizers(voiceUrl, musicUrl) {
  // Clear any existing wavesurfer instances
  if (wavesurferMusic) { wavesurferMusic.destroy(); }
  if (wavesurferVocal) { wavesurferVocal.destroy(); }

  log('Initializing waveform visualizers…');

  // Initialize wavesurfer for Music
  wavesurferMusic = WaveSurfer.create({
    container: '#musicWaveform',
    waveColor: 'rgba(6, 182, 212, 0.25)',
    progressColor: '#06b6d4',
    cursorColor: '#22d3ee',
    cursorWidth: 2,
    height: 80,
    barWidth: 2,
    barGap: 3,
    responsive: true
  });

  // Initialize wavesurfer for Vocals
  wavesurferVocal = WaveSurfer.create({
    container: '#vocalWaveform',
    waveColor: 'rgba(168, 85, 247, 0.25)',
    progressColor: '#a855f7',
    cursorColor: '#c084fc',
    cursorWidth: 2,
    height: 80,
    barWidth: 2,
    barGap: 3,
    responsive: true
  });

  // Load audio tracks
  wavesurferMusic.load(musicUrl);
  wavesurferVocal.load(voiceUrl);

  // Synced loading
  let musicLoaded = false;
  let vocalLoaded = false;

  const onLoaded = () => {
    if (musicLoaded && vocalLoaded) {
      log('Waveforms successfully rendered in workspace.', 'success');
      const duration = wavesurferMusic.getDuration();
      document.getElementById('totalTime').textContent = formatTime(duration);
      
      // Default volumes
      wavesurferMusic.setVolume(parseFloat(document.getElementById('musicFader').value));
      wavesurferVocal.setVolume(parseFloat(document.getElementById('vocalFader').value));
    }
  };

  wavesurferMusic.on('ready', () => { musicLoaded = true; onLoaded(); });
  wavesurferVocal.on('ready', () => { vocalLoaded = true; onLoaded(); });

  // Sync seek and scroll across tracks
  wavesurferMusic.on('interaction', () => {
    const time = wavesurferMusic.getCurrentTime();
    wavesurferVocal.setTime(time);
    updateSeekTimeDisplay(time);
  });

  wavesurferVocal.on('interaction', () => {
    const time = wavesurferVocal.getCurrentTime();
    wavesurferMusic.setTime(time);
    updateSeekTimeDisplay(time);
  });

  // Sync audio play finish
  wavesurferMusic.on('finish', () => {
    wavesurferVocal.pause();
    document.getElementById('masterPlayIcon').textContent = '▶';
    isPlaying = false;
  });
}

function updateSeekTimeDisplay(time) {
  document.getElementById('currentTime').textContent = formatTime(time);
}

// ── Playback Controls ────────────────────────────────────────
let timeTrackerInterval = null;

function toggleMasterPlayback() {
  if (!wavesurferMusic || !wavesurferVocal) return;
  const btn = document.getElementById('masterPlayIcon');

  if (isPlaying) {
    wavesurferMusic.pause();
    wavesurferVocal.pause();
    btn.textContent = '▶';
    isPlaying = false;
    clearInterval(timeTrackerInterval);
  } else {
    // Sync timeline before play
    wavesurferVocal.setTime(wavesurferMusic.getCurrentTime());
    wavesurferMusic.play();
    wavesurferVocal.play();
    btn.textContent = '⏸';
    isPlaying = true;
    
    // Start track timer polling
    timeTrackerInterval = setInterval(() => {
      if (wavesurferMusic) {
        updateSeekTimeDisplay(wavesurferMusic.getCurrentTime());
      }
    }, 250);
  }
}

function formatTime(sec) {
  if (isNaN(sec)) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? '0' : ''}${s}`;
}

// ── Mixer Track Operations ───────────────────────────────────
function updateVolume(type, val) {
  if (type === 'bg' && wavesurferMusic) {
    wavesurferMusic.setVolume(parseFloat(val));
  } else if (type === 'voice' && wavesurferVocal) {
    wavesurferVocal.setVolume(parseFloat(val));
  }
}

function toggleMute(type) {
  const isBg = (type === 'bg');
  const btn = document.getElementById(isBg ? 'muteBg' : 'muteVoice');
  
  if (isBg) {
    isMutedMusic = !isMutedMusic;
    if (wavesurferMusic) wavesurferMusic.setMuted(isMutedMusic);
    btn.classList.toggle('active-mute', isMutedMusic);
    log(`Music channel ${isMutedMusic ? 'muted' : 'unmuted'}.`);
  } else {
    isMutedVocal = !isMutedVocal;
    if (wavesurferVocal) wavesurferVocal.setMuted(isMutedVocal);
    btn.classList.toggle('active-mute', isMutedVocal);
    log(`Vocal channel ${isMutedVocal ? 'muted' : 'unmuted'}.`);
  }
}

function toggleSolo(type) {
  const isBg = (type === 'bg');
  const btn = document.getElementById(isBg ? 'soloBg' : 'soloVoice');
  const otherBtn = document.getElementById(isBg ? 'soloVoice' : 'soloBg');
  
  if (isBg) {
    isSoloMusic = !isSoloMusic;
    btn.classList.toggle('active-solo', isSoloMusic);
    
    // De-solo other track if active
    if (isSoloMusic) {
      isSoloVocal = false;
      otherBtn.classList.remove('active-solo');
    }
  } else {
    isSoloVocal = !isSoloVocal;
    btn.classList.toggle('active-solo', isSoloVocal);
    
    // De-solo other track if active
    if (isSoloVocal) {
      isSoloMusic = false;
      otherBtn.classList.remove('active-solo');
    }
  }
  
  // Apply solo rule: If a track is soloed, the other track is muted.
  if (isSoloMusic) {
    if (wavesurferMusic) wavesurferMusic.setMuted(false);
    if (wavesurferVocal) wavesurferVocal.setMuted(true);
  } else if (isSoloVocal) {
    if (wavesurferMusic) wavesurferMusic.setMuted(true);
    if (wavesurferVocal) wavesurferVocal.setMuted(false);
  } else {
    // Restore original mute rules
    if (wavesurferMusic) wavesurferMusic.setMuted(isMutedMusic);
    if (wavesurferVocal) wavesurferVocal.setMuted(isMutedVocal);
  }
  
  log(`Solo state adjusted: MusicSolo=${isSoloMusic}, VocalSolo=${isSoloVocal}`);
}

function downloadAll() {
  document.getElementById('dlVoice').click();
  setTimeout(() => document.getElementById('dlBg').click(), 400);
}

// ── Main Separation Call ─────────────────────────────────────
async function processAudio() {
  if (isProcessing) return;
  const fileInput = document.getElementById('audioInput');
  if (!fileInput.files.length) { alert('Please select a track.'); return; }

  isProcessing = true;
  document.getElementById('processBtn').disabled = true;
  document.getElementById('resultsSection').style.display = 'none';
  document.getElementById('songProfiler').style.display = 'none';
  
  const progressCard = document.getElementById('progressCard');
  progressCard.style.display = 'block';
  document.getElementById('logBox').innerHTML = '';

  const file = fileInput.files[0];
  log(`Starting professional isolation for: ${file.name}…`);
  setStatus('Uploading file…');
  updateProgressUI(0, 'Uploading track…');

  progressInterval = setInterval(fetchProgress, 800);

  try {
    const formData = new FormData();
    formData.append('audio', file);

    const response = await fetch('/api/separate', {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.error || 'Server processing error');
    }

    const data = await response.json();
    clearInterval(progressInterval);
    updateProgressUI(100, 'Complete!');
    log('Separation complete! Spectral bleed scrubbed.', 'success');
    setStatus('✅ Separation complete!');

    songRid = data.rid; // Cache request session ID

    // Populate Key & BPM
    document.getElementById('keyDisplay').textContent = data.key;
    document.getElementById('bpmDisplay').textContent = `${data.bpm} BPM`;
    document.getElementById('songProfiler').style.display = 'block';

    // Set Download Targets
    document.getElementById('dlVoice').href = data.voice_url;
    document.getElementById('dlBg').href = data.bg_url;

    // Load Waveforms
    initWaveformVisualizers(data.voice_url, data.bg_url);
    
    // Display results workspace
    document.getElementById('resultsSection').style.display = 'block';
    
  } catch (err) {
    clearInterval(progressInterval);
    log(`ERROR: ${err.message}`, 'error');
    setStatus('❌ Error occurred');
    updateProgressUI(0, 'Failed');
  } finally {
    isProcessing = false;
    document.getElementById('processBtn').disabled = false;
  }
}

// ── Pitch & Tempo Transposition Operations ───────────────────
function updatePitchDisplay(val) {
  currentPitch = parseInt(val);
  const sign = currentPitch > 0 ? '+' : '';
  document.getElementById('pitchVal').textContent = `${sign}${currentPitch} semitones`;
}

function updateTempoDisplay(val) {
  const percent = parseInt(val);
  currentTempo = percent / 100.0;
  document.getElementById('tempoVal').textContent = `${percent}% speed`;
}

async function applyPitchTempo() {
  if (!songRid) return;
  
  const applyBtn = document.getElementById('applyBtn');
  applyBtn.disabled = true;
  applyBtn.textContent = 'Transposing...';
  log(`Applying high-fidelity shift: Pitch=${currentPitch} st, Tempo=${currentTempo * 100}%…`);
  
  try {
    const response = await fetch('/api/pitch_tempo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        rid: songRid,
        pitch: currentPitch,
        tempo: currentTempo
      })
    });
    
    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.error || 'DSP shifting failed');
    }
    
    const data = await response.json();
    log('Pitch transposition successfully computed by studio engine!', 'success');
    
    // Reload waveforms with shifted files
    wavesurferMusic.load(data.bg_url);
    wavesurferVocal.load(data.voice_url);
    
    // Update downloads
    document.getElementById('dlVoice').href = data.voice_url;
    document.getElementById('dlBg').href = data.bg_url;
    
  } catch (e) {
    log(`Shifting Error: ${e.message}`, 'error');
    alert(`Transposition Error: ${e.message}`);
  } finally {
    applyBtn.disabled = false;
    applyBtn.textContent = 'Apply Transposition';
  }
}

function resetPitchTempo() {
  document.getElementById('pitchSlider').value = 0;
  document.getElementById('tempoSlider').value = 100;
  updatePitchDisplay(0);
  updateTempoDisplay(100);
  applyPitchTempo();
}

// ── Drag & Drop Event Wireframe ──────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const drop = document.getElementById('dropZone');
  const inp = document.getElementById('audioInput');
  if (!drop || !inp) return;
  
  drop.addEventListener('dragover', e => {
    e.preventDefault();
    drop.classList.add('drag-active');
  });
  
  drop.addEventListener('dragleave', () => drop.classList.remove('drag-active'));
  
  drop.addEventListener('drop', e => {
    e.preventDefault();
    drop.classList.remove('drag-active');
    if (e.dataTransfer.files.length) {
      inp.files = e.dataTransfer.files;
      document.getElementById('fileName').textContent = e.dataTransfer.files[0].name;
      log(`Ready to isolate: ${e.dataTransfer.files[0].name}`);
    }
  });
  
  inp.addEventListener('change', () => {
    if (inp.files.length) {
      document.getElementById('fileName').textContent = inp.files[0].name;
      log(`Ready to isolate: ${inp.files[0].name}`);
    }
  });
  
  drop.addEventListener('click', () => inp.click());
});
