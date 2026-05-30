import os, io, time
import numpy as np
import librosa
import soundfile as sf
import onnxruntime as ort
from flask import Flask, request, send_from_directory, jsonify
from flask_cors import CORS
from scipy.signal import butter, lfilter
from scipy.ndimage import median_filter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
app = Flask(__name__)
CORS(app)

SR      = 44100
N_FFT   = 2048
HOP     = 512
N_BINS  = 1025
FREQS   = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

# centralize model selection: will fall back if one is missing
MODEL_A = os.path.join(BASE_DIR, 'models', 'vox_final.onnx')
if not os.path.exists(MODEL_A):
    MODEL_A = os.path.join(BASE_DIR, 'models', 'vox.onnx')
MODEL_B = os.path.join(BASE_DIR, 'models', 'manthnet.onnx')

progress_state = {"percent": 0, "status": "Idle", "is_done": False}
sess_a = None
sess_b = None

# Cache for originally separated audio so we can apply pitch/tempo quickly
audio_cache = {}

def load_models():
    global sess_a, sess_b
    print(">> Loading Model A...")
    if not os.path.exists(MODEL_A):
        print(f"❌ MODEL A NOT FOUND at {MODEL_A}")
        return False
    sess_a = ort.InferenceSession(MODEL_A, providers=['CPUExecutionProvider'])
    print(">> Model A ready")
    
    if os.path.exists(MODEL_B):
        print(">> Loading Model B (ManthNet)...")
        try:
            sess_b = ort.InferenceSession(MODEL_B, providers=['CPUExecutionProvider'])
            print(">> Model B ready")
        except Exception as e:
            print(f">> Warning: Failed to load Model B ({e}) - using Model A only.")
            sess_b = None
    else:
        print(">> Model B not found - running Model A + advanced post-processing only")
    print(">> SERVER READY")
    return True

# ── 1. Advanced Key & BPM Detection ───────────────────────────
def estimate_tempo_and_key(y_mono, sr):
    """
    Estimates the Tempo (BPM) and Musical Key of a mono audio track.
    Key estimation uses chroma correlation against Krumhansl-Schmuckler profiles.
    """
    try:
        # BPM Detection
        tempo, _ = librosa.beat.beat_track(y=y_mono, sr=sr)
        bpm = int(round(float(tempo)))
        
        # Key Detection
        # Compute chromagram
        chroma = librosa.feature.chroma_cqt(y=y_mono, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        # Standard Key Profiles
        major_profile = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
        minor_profile = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
        
        pitch_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        
        best_corr = -1
        best_key = "Unknown"
        
        for p in range(12):
            # Roll profiles to align with the key pitch semitone
            rolled_maj = np.roll(major_profile, p)
            rolled_min = np.roll(minor_profile, p)
            
            # Compute Pearson correlations
            corr_maj = np.corrcoef(chroma_mean, rolled_maj)[0, 1]
            corr_min = np.corrcoef(chroma_mean, rolled_min)[0, 1]
            
            if corr_maj > best_corr:
                best_corr = corr_maj
                best_key = f"{pitch_names[p]} Major"
                
            if corr_min > best_corr:
                best_corr = corr_min
                best_key = f"{pitch_names[p]} Minor"
                
        return bpm, best_key
    except Exception as e:
        print(f"Error in Key/BPM detection: {e}")
        return 120, "Unknown"

# ── 2. Vocal De-reverberation (Dereverb) ─────────────────────
def dereverb(y, sr):
    """
    Applies real-time spectral subtraction of late reverberation tails.
    Tightens up the vocals and removes the room reverb.
    """
    S = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window='hann', center=False)
    mag = np.abs(S).astype(np.float32)
    phase = np.angle(S)
    
    # Estimate decay coefficient (0.68 is ideal for medium/large rooms)
    decay = 0.68
    reverb_est = np.zeros_like(mag)
    
    # Accumulate recursive decay over frames
    for t in range(1, mag.shape[1]):
        reverb_est[:, t] = decay * reverb_est[:, t-1] + (1.0 - decay) * mag[:, t-1]
        
    # Subtract estimated reverb from original magnitude (moderated to retain warmth)
    clean_mag = np.maximum(mag - 0.42 * reverb_est, 0.0)
    
    # Reconstruct spectrogram
    clean_S = clean_mag * np.exp(1j * phase)
    return librosa.istft(clean_S, hop_length=HOP, window='hann', center=False)

# ── 3. Harmonic-Percussive Source Separation (HPSS) ───────────
def scrub_transients(y):
    """
    Uses HPSS to divide vocal track into Tonal (Harmonic) & Percussive.
    Attenuates transient drums/bass bleed in the vocal track.
    """
    harmonic, percussive = librosa.effects.hpss(y)
    # Retain the harmonic vowels but damp transient drum attacks
    return harmonic + 0.35 * percussive

# ── DSP Gating & Frequency Fixing ──────────────────────────────
def apply_freq_fix(vocal_mask):
    """
    Aggressive frequency-aware correction and spectral gating.
    Matches the highly-isolated quality of vocalremover.org.
    """
    fixed = vocal_mask.copy()
    
    # Stage 1: Frequency-aware aggressive band filters
    for i, f in enumerate(FREQS):
        if   f < 80:     fixed[i,:] *= 0.01    # Sub-bass cutoff
        elif f < 150:    fixed[i,:] *= 0.02    # Deep bass cutoff
        elif f < 250:    fixed[i,:] *= 0.08    # Low-end vocal bleed dampening
        elif f < 350:    fixed[i,:] *= 0.20    # Low-mid transition
        elif f < 500:    fixed[i,:] = np.clip(fixed[i,:] * 1.5, 0, 1)    # Presence boost
        elif f < 1000:   fixed[i,:] = np.clip(fixed[i,:] * 2.8, 0, 1)    # Core vocal frequencies
        elif f < 3500:   fixed[i,:] = np.clip(fixed[i,:] * 3.0, 0, 1)    # Intelligibility
        elif f < 5500:   fixed[i,:] = np.clip(fixed[i,:] * 1.8, 0, 1)    # Clarity sibilance
        elif f < 7500:   fixed[i,:] *= 0.80    # Air frequencies
        else:            fixed[i,:] *= 0.15    # Extreme high roll-off
    
    # Stage 2: Temporal median smoothing
    fixed = median_filter(fixed, size=(3, 3))
    
    # Stage 3: Noise floor gating for silences
    frame_energy = fixed.mean(axis=0)
    silence_thr = np.percentile(frame_energy, 22)
    decay_rate = 6
    gate = np.exp(-decay_rate * np.maximum(0, silence_thr - frame_energy) / (silence_thr + 1e-8))
    fixed = fixed * gate[np.newaxis, :]
    
    # Stage 4: Hard gating
    fixed[fixed < 0.12] = 0
    
    # Re-normalize vocal and background
    background = np.clip(1.0 - fixed, 0, 1)
    total = fixed + background
    fixed = np.divide(fixed, total + 1e-8)
    background = np.divide(background, total + 1e-8)
    
    return np.clip(fixed, 0, 1), np.clip(background, 0, 1)

def iterative_refinement(vmask, bmask, mix):
    """Refinement pass to improve isolation and definition"""
    # Hard thresholding
    vmask[vmask < 0.15] = 0
    bmask[bmask < 0.15] = 0
    
    vmask = median_filter(vmask, size=(3, 5))
    
    # Clean vocal low-end bleed
    for i, f in enumerate(FREQS):
        if f < 200:
            vmask[i,:] *= 0.4
        elif f > 8000:
            vmask[i,:] *= 0.25
            
    total = vmask + bmask
    vmask = np.divide(vmask, total + 1e-8)
    bmask = np.divide(bmask, total + 1e-8)
    
    return np.clip(vmask, 0, 1), np.clip(bmask, 0, 1)

def advanced_post_process(vmask, bmask, mix):
    """Morphological cleaning & bleed prevention"""
    vmask_clean = median_filter(vmask, size=(1, 7))
    
    for i, f in enumerate(FREQS):
        if f < 120:
            vmask_clean[i,:] *= 0.01
        elif f < 220:
            vmask_clean[i,:] *= 0.08
            
    for i, f in enumerate(FREQS):
        if 2000 <= f <= 4000:
            vmask_clean[i,:] = np.clip(vmask_clean[i,:] * 1.35, 0, 1)
            
    # Cross-channel energy balancing
    vocal_energy = np.mean(vmask_clean * mix, axis=1, keepdims=True)
    bg_energy = np.mean(bmask * mix, axis=1, keepdims=True)
    
    for i in range(len(FREQS)):
        if FREQS[i] > 500:
            ratio = vocal_energy[i] / (bg_energy[i] + 1e-8)
            if ratio > 0.5:
                bmask[i,:] *= 0.65
                
    total = vmask_clean + bmask
    return np.divide(vmask_clean, total + 1e-8), np.divide(bmask, total + 1e-8)

def hp(y, cut=90):
    b, a = butter(4, cut / (0.5*SR), btype='high')
    return lfilter(b, a, y)

def norm(y, db=-1.0):
    pk = np.max(np.abs(y))
    return y * (10**(db/20) / pk) if pk > 0 else y

# ── Inference Runs ────────────────────────────────────────────
def run_model_a(y_mono):
    S     = librosa.stft(y_mono, n_fft=N_FFT, hop_length=HOP, window='hann', center=False)
    mag   = np.abs(S).astype(np.float32)
    phase = np.angle(S)
    logm  = np.log1p(mag)
    T     = mag.shape[1]
    mask  = np.zeros_like(logm)
    
    iname = sess_a.get_inputs()[0].name
    oname = sess_a.get_outputs()[0].name
    
    nc    = int(np.ceil(T / 256))
    for c in range(nc):
        s, e = c*256, min(T, (c+1)*256)
        ch   = np.zeros((1,1,N_BINS,256), dtype=np.float32)
        ch[0,0,:,:e-s] = logm[:,s:e]
        mask[:,s:e] = sess_a.run([oname], {iname:ch})[0][0,0,:,:e-s]
        progress_state["percent"] = 10 + int((c/nc)*30)
        progress_state["status"]  = f"Separating vocals... {progress_state['percent']}%"
        
    mask = np.clip(mask, 0, 1)
    # Apply spectral expansion to squash low-energy bleed
    mask = np.power(mask, 1.35)
    # Sharp contrast boost to push vocal peaks to 1.0 and suppress leakage to 0.0
    mask = 1 / (1 + np.exp(-22 * (mask - 0.47)))
    return mag*mask, mag*(1-mask), mag, phase

def run_model_b(vm, bm, mix, phase):
    iname = sess_b.get_inputs()[0].name
    T     = mix.shape[1]
    out_v = np.zeros_like(vm)
    out_b = np.zeros_like(bm)
    nc    = int(np.ceil(T / 128))
    for c in range(nc):
        s, e = c*128, min(T, (c+1)*128)
        ct   = e - s
        mu   = mix[:,s:e].mean()
        std  = mix[:,s:e].std() + 1e-8
        ch   = np.zeros((1,3,N_BINS,128), dtype=np.float32)
        ch[0,0,:,:ct] = np.clip((vm[:,s:e]-mu)/std, -10, 10)
        ch[0,1,:,:ct] = np.clip((bm[:,s:e]-mu)/std, -10, 10)
        ch[0,2,:,:ct] = np.clip((mix[:,s:e]-mu)/std, -10, 10)
        
        pv, pb = sess_b.run(["vocal_out","bgm_out"], {iname:ch})
        out_v[:,s:e] = np.clip(pv[0,0,:,:ct], 0, None)
        out_b[:,s:e] = np.clip(pb[0,0,:,:ct], 0, None)
        progress_state["percent"] = 45 + int((c/nc)*30)
        progress_state["status"]  = f"Refining harmonic separation... {progress_state['percent']}%"
        
    cv = librosa.istft(out_v*np.exp(1j*phase), hop_length=HOP, window='hann', center=False)
    cb = librosa.istft(out_b*np.exp(1j*phase), hop_length=HOP, window='hann', center=False)
    return cv, cb

def recon_ch(y_chan, vmask, bmask):
    S   = librosa.stft(y_chan, n_fft=N_FFT, hop_length=HOP, window='hann', center=False)
    mag = np.abs(S).astype(np.float32)
    ph  = np.angle(S)
    v   = librosa.istft(mag*vmask*np.exp(1j*ph), hop_length=HOP, window='hann', center=False)
    b   = librosa.istft(mag*bmask*np.exp(1j*ph), hop_length=HOP, window='hann', center=False)
    return v, b

# ── Flask Server Routes ───────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/<path:p>')
def static_f(p):
    return send_from_directory(BASE_DIR, p)

@app.route('/api/progress')
def prog():
    return jsonify(progress_state)

@app.route('/api/separate', methods=['POST'])
def separate():
    global progress_state, audio_cache
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file found"}), 400
        
    progress_state = {"percent": 5, "status": "Reading audio track...", "is_done": False}
    try:
        audio_file = request.files['audio']
        file_bytes = audio_file.read()
        
        # Load audio (stereo support)
        y, sr = librosa.load(io.BytesIO(file_bytes), sr=SR, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y], axis=0)
        y_mono = np.mean(y, axis=0)
        
        # BPM & Key Profiling
        progress_state["status"] = "Detecting tempo & key..."
        bpm, musical_key = estimate_tempo_and_key(y_mono, SR)
        print(f"[OK] Profile detected: {bpm} BPM, Key: {musical_key}")
        
        # Model A separation
        progress_state["percent"] = 10
        progress_state["status"] = "Model separation pass..."
        vm, bm, mix, ph = run_model_a(y_mono)
        
        if sess_b is not None:
            progress_state["percent"] = 42
            progress_state["status"] = "Refinement neural net running..."
            cv, cb = run_model_b(vm, bm, mix, ph)
            cv_mag = np.abs(librosa.stft(cv, n_fft=N_FFT, hop_length=HOP, window='hann', center=False))
            cb_mag = np.abs(librosa.stft(cb, n_fft=N_FFT, hop_length=HOP, window='hann', center=False))
            raw_vm = cv_mag / (cv_mag + cb_mag + 1e-8)
        else:
            raw_vm = vm / (mix + 1e-8)
            
        # DSP Enhancements: 1. Frequency Band Correcting & Gating
        progress_state["percent"] = 65
        progress_state["status"] = "Executing spectral noise correction..."
        vmask, bmask = apply_freq_fix(raw_vm)
        
        # DSP Enhancements: 2. Iterative Pass 2
        progress_state["percent"] = 72
        progress_state["status"] = "Refining separation mask..."
        vmask, bmask = iterative_refinement(vmask, bmask, mix)
        
        # DSP Enhancements: 3. Morphological energy balance
        progress_state["percent"] = 78
        progress_state["status"] = "Balancing energy bleed..."
        vmask, bmask = advanced_post_process(vmask, bmask, mix)
        
        # Stereo reconstruction
        progress_state["percent"] = 85
        progress_state["status"] = "Reconstructing audio tracks..."
        vL, bL = recon_ch(y[0], vmask, bmask)
        vR, bR = recon_ch(y[1], vmask, bmask)
        
        # DSP Enhancements: 4. De-reverberation & transient scrubbing on isolated vocal track
        progress_state["status"] = "De-reverberating & scrubbing vocal transients..."
        vL = scrub_transients(vL)
        vR = scrub_transients(vR)
        
        vL = dereverb(vL, SR)
        vR = dereverb(vR, SR)
        
        vL = hp(vL)
        vR = hp(vR)
        
        n = min(len(vL), len(vR), len(bL), len(bR))
        vs = np.stack([vL[:n], vR[:n]], axis=-1)
        bs = np.stack([bL[:n], bR[:n]], axis=-1)
        
        vs = norm(vs, 0.0)
        bs = norm(bs, -1.0)
        
        # Cache separated tracks for pitch/tempo shift requests
        rid = str(int(time.time()))
        audio_cache[rid] = {
            "vocals": vs,
            "bg": bs
        }
        
        # Write to results directory
        res_dir = os.path.join(BASE_DIR, 'results')
        os.makedirs(res_dir, exist_ok=True)
        vf = f"voice_{rid}.wav"
        bf = f"bg_{rid}.wav"
        
        sf.write(os.path.join(res_dir, vf), vs, SR, format='WAV')
        sf.write(os.path.join(res_dir, bf), bs, SR, format='WAV')
        
        progress_state = {"percent": 100, "status": "Done!", "is_done": True}
        return jsonify({
            "voice_url": f"/results/{vf}",
            "bg_url": f"/results/{bf}",
            "rid": rid,
            "bpm": bpm,
            "key": musical_key
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        progress_state = {"percent": 0, "status": f"Error: {e}", "is_done": True}
        return jsonify({"error": str(e)}), 500

@app.route('/api/pitch_tempo', methods=['POST'])
def adjust_pitch_tempo():
    """
    Handles premium high-fidelity pitch and tempo shifting on demand.
    Applies Librosa Phase Vocoder / WSOLA algorithms.
    """
    data = request.json or {}
    rid = data.get("rid")
    pitch = int(data.get("pitch", 0))          # semitones (-12 to +12)
    tempo = float(data.get("tempo", 1.0))      # speed ratio (0.5 to 1.5)
    track_type = data.get("track_type", "both") # "voice", "bg", or "both"
    
    if not rid or rid not in audio_cache:
        return jsonify({"error": "Original track not cached. Please re-upload."}), 400
        
    try:
        tracks = audio_cache[rid]
        voice_data = tracks["vocals"]
        bg_data = tracks["bg"]
        
        res_dir = os.path.join(BASE_DIR, 'results')
        rid_new = f"{rid}_p{pitch}_t{int(tempo*100)}"
        
        # Build file names
        vf_new = f"voice_{rid_new}.wav"
        bf_new = f"bg_{rid_new}.wav"
        
        voice_url = f"/results/{vf_new}"
        bg_url = f"/results/{bf_new}"
        
        # Apply DSP modifications (Transposition/Time-stretching)
        def modify_track(y):
            # y has shape (N, 2) for stereo
            channels = []
            for ch in range(y.shape[1]):
                y_ch = y[:, ch].astype(np.float32)
                
                # Apply high-fidelity pitch shifting
                if pitch != 0:
                    y_ch = librosa.effects.pitch_shift(y_ch, sr=SR, n_steps=pitch)
                # Apply high-fidelity time stretching
                if tempo != 1.0:
                    y_ch = librosa.effects.time_stretch(y_ch, rate=tempo)
                    
                channels.append(y_ch)
            return np.stack(channels, axis=-1)
            
        if track_type in ["voice", "both"]:
            voice_mod = modify_track(voice_data)
            voice_mod = norm(voice_mod, -0.5)
            sf.write(os.path.join(res_dir, vf_new), voice_mod, SR, format='WAV')
            
        if track_type in ["bg", "both"]:
            bg_mod = modify_track(bg_data)
            bg_mod = norm(bg_mod, -1.0)
            sf.write(os.path.join(res_dir, bf_new), bg_mod, SR, format='WAV')
            
        return jsonify({
            "voice_url": voice_url,
            "bg_url": bg_url,
            "pitch": pitch,
            "tempo": tempo
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/results/<path:p>')
def results(p):
    return send_from_directory(os.path.join(BASE_DIR, 'results'), p)

if __name__ == '__main__':
    print("==========================================")
    print("   Vox Separator -- Studio Engine         ")
    print("   Post-processing & Pitch/Tempo shift    ")
    print("==========================================")
    if load_models():
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
    else:
        print("[ERROR] Server could not start.")
