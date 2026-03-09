/* ─── State ─────────────────────────────────────────────────── */
let useDroidCam = false;            // true = DroidCam mode
let droidcamMode = 'usb';           // 'usb' | 'wifi'
let selectedCameraDeviceId = null;  // built-in mode deviceId
let videoDevices = [];              // all detected cameras
let captureStream = null;
let detectStream = null;
let capturedCount = 0;
const CAPTURE_LIMIT = 200;
let skills = [];
let detectInterval = null;
let detecting = false;

/* ─── Enumerate cameras on load, default to USB (index 1) ────── */
async function initCameraList() {
    try {
        const tmp = await navigator.mediaDevices.getUserMedia({ video: true });
        tmp.getTracks().forEach(t => t.stop());
    } catch (_) { /* permission denied – labels will be empty */ }

    const devices = await navigator.mediaDevices.enumerateDevices();
    videoDevices = devices.filter(d => d.kind === 'videoinput');

    // Default: built-in (index 0)
    selectedCameraDeviceId = videoDevices[0]?.deviceId || null;
    console.log('Cameras found:', videoDevices.map((d, i) => `[${i}] ${d.label}`));
}

document.addEventListener('DOMContentLoaded', initCameraList);

/* ─── Tab Switching ─────────────────────────────────────────── */
function switchTab(tab) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('page--active'));
    document.querySelectorAll('.tab-btn').forEach(b => {
        b.classList.remove('tab-btn--active', 'tab-btn--active-teal');
    });

    document.getElementById(`page-${tab}`).classList.add('page--active');

    if (tab === 'dataset') {
        document.getElementById('tab-dataset').classList.add('tab-btn--active');
    } else {
        document.getElementById('tab-detection').classList.add('tab-btn--active-teal');
    }
}

/* ─── Skills Input ──────────────────────────────────────────── */
function handleSkillKey(e) {
    if (e.key === 'Enter') { e.preventDefault(); addSkill(); }
}

function addSkill() {
    const input = document.getElementById('skill-input');
    const val = input.value.trim();
    if (!val || skills.includes(val)) { input.value = ''; return; }
    skills.push(val);
    renderSkillTags();
    input.value = '';
}

function removeSkill(idx) {
    skills.splice(idx, 1);
    renderSkillTags();
}

function renderSkillTags() {
    const container = document.getElementById('skills-tags');
    container.innerHTML = skills.map((s, i) =>
        `<span class="skill-tag">${s}<button type="button" onclick="removeSkill(${i})">×</button></span>`
    ).join('');
    document.getElementById('reg-skills').value = skills.join(', ');
}

/* ─── Student Registration ──────────────────────────────────── */
function registerStudent(e) {
    e.preventDefault();
    const btn = document.getElementById('btn-register');
    btn.disabled = true;
    btn.textContent = 'Registering…';

    const body = new URLSearchParams({
        ad_no: document.getElementById('reg-adno').value.trim(),
        name: document.getElementById('reg-name').value.trim(),
        course: document.getElementById('reg-course').value.trim(),
        semester: document.getElementById('reg-semester').value.trim(),
        contact: document.getElementById('reg-contact').value.trim(),
        email: document.getElementById('reg-email').value.trim(),
        skills: document.getElementById('reg-skills').value,
        marks: '',
        attendance: '',
        department: ''
    });

    fetch('/add_student', { method: 'POST', body })
        .then(r => {
            showStatus('reg-status', 'Student registered successfully!', 'success');
            clearForm();
            setTimeout(() => location.reload(), 1200);
        })
        .catch(() => showStatus('reg-status', 'Registration failed. Please try again.', 'error'))
        .finally(() => {
            btn.disabled = false;
            btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg> Register Student`;
        });
}

function clearForm() {
    document.getElementById('registration-form').reset();
    skills = [];
    renderSkillTags();
}

/* ─── Delete Student ────────────────────────────────────────── */
function deleteStudent(ad_no) {
    if (!confirm('Are you sure you want to delete this student?')) return;
    fetch(`/delete_student/${ad_no}`, { method: 'DELETE' })
        .then(r => r.json())
        .then(data => {
            const row = document.getElementById(`row-${ad_no}`);
            if (row) row.remove();
        })
        .catch(() => alert('Failed to delete student.'));
}

/* ─── Capture Photos (Browser Camera) ──────────────────────── */
function startCamera() {
    const adno = document.getElementById('capture-adno').value.trim();
    if (!adno) { showStatus('capture-status', 'Please enter an admission number first.', 'error'); return; }

    // First set the name on the server
    fetch('/set_student_name', {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({ name: adno })
    })
        .then(() => {
            navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } })
                .then(stream => {
                    captureStream = stream;
                    capturedCount = 0;
                    const video = document.getElementById('capture-video');
                    const placeholder = document.getElementById('capture-placeholder');
                    video.srcObject = stream;
                    video.style.display = 'block';
                    placeholder.style.display = 'none';

                    const controls = document.getElementById('capture-controls');
                    controls.style.display = 'flex';
                    updateCaptureCount();
                    showStatus('capture-status', `Camera started for ${adno}. Press "Capture Photo" to take photos.`, 'info');
                })
                .catch(() => showStatus('capture-status', 'Could not access webcam. Please allow camera permissions.', 'error'));
        })
        .catch(() => showStatus('capture-status', 'Failed to set student name.', 'error'));
}

function capturePhoto() {
    if (!captureStream) return;
    const video = document.getElementById('capture-video');
    const canvas = document.getElementById('capture-canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);

    canvas.toBlob(blob => {
        const fd = new FormData();
        fd.append('photo', blob, `face_${Date.now()}.jpg`);
        fd.append('count', capturedCount);

        fetch('/save_photo', { method: 'POST', body: fd })
            .then(r => r.json())
            .then(data => {
                capturedCount++;
                updateCaptureCount();
                if (capturedCount >= CAPTURE_LIMIT) {
                    showStatus('capture-status', `All ${CAPTURE_LIMIT} photos captured! You can now train the model.`, 'success');
                    stopCamera();
                }
            })
            .catch(() => showStatus('capture-status', 'Failed to save photo.', 'error'));
    }, 'image/jpeg', 0.9);
}

function stopCamera() {
    if (captureStream) {
        captureStream.getTracks().forEach(t => t.stop());
        captureStream = null;
    }
    document.getElementById('capture-video').style.display = 'none';
    document.getElementById('capture-placeholder').style.display = 'flex';
    document.getElementById('capture-controls').style.display = 'none';
}

function updateCaptureCount() {
    document.getElementById('capture-count').textContent = `${capturedCount} / ${CAPTURE_LIMIT} captured`;
}

/* ─── Train Model ───────────────────────────────────────────── */
function trainModel() {
    const btn = document.getElementById('btn-train');
    btn.disabled = true;
    btn.textContent = '⏳ Training in progress…';
    showStatus('train-status', 'Training started. This may take several minutes. Do not close the page.', 'info');

    fetch('/train_model')
        .then(r => {
            if (r.ok) {
                showStatus('train-status', '✅ Model trained and saved successfully! Go to Face Detection.', 'success');
            } else {
                showStatus('train-status', '❌ Training failed. Check server logs.', 'error');
            }
        })
        .catch(() => showStatus('train-status', '❌ Training request failed.', 'error'))
        .finally(() => {
            btn.disabled = false;
            btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg> Train Model`;
        });
}

/* ─── DroidCam Sub-Mode (USB / Wi-Fi) ───────────────── */
function selectDroidCamMode(mode, el) {
    droidcamMode = mode;
    const isWifi = (mode === 'wifi');
    document.getElementById('dc-usb-info').style.display = isWifi ? 'none' : 'block';
    document.getElementById('dc-wifi-info').style.display = isWifi ? 'block' : 'none';
    // Update sub-toggle active style
    document.getElementById('dc-usb-btn').classList.toggle('cam-btn--active', !isWifi);
    document.getElementById('dc-wifi-btn').classList.toggle('cam-btn--active', isWifi);
}

/* ─── Camera Source Selection ─────────────────────── */
function selectCamera(index, el) {
    useDroidCam = (index === 1);  // index 1 = DroidCam

    if (useDroidCam) {
        // Show DroidCam panel, hide built-in hint
        document.getElementById('droidcam-row').style.display = 'block';
        document.getElementById('cam-hint-builtin').style.display = 'none';
        // Ensure USB sub-mode is active by default
        selectDroidCamMode('usb', document.getElementById('dc-usb-btn'));
    } else {
        document.getElementById('droidcam-row').style.display = 'none';
        document.getElementById('cam-hint-builtin').style.display = 'flex';
        const dev = videoDevices[index];
        selectedCameraDeviceId = dev ? dev.deviceId : null;
    }

    document.querySelectorAll('.cam-btn').forEach(b => b.classList.remove('cam-btn--active'));
    el.classList.add('cam-btn--active');
    // Re-activate the correct sub-toggle button (selectDroidCamMode may have removed it)
    if (useDroidCam) document.getElementById('dc-usb-btn').classList.add('cam-btn--active');
    console.log(useDroidCam ? `DroidCam ${droidcamMode} mode selected` : `Built-in camera [${index}]`);
}

/* ─── Face Detection (DroidCam or Browser Camera) ─────────── */
function toggleDetection() {
    if (!detecting) startDetection();
    else stopDetection();
}

function startDetection() {
    if (useDroidCam) {
        startDroidCamDetection();
    } else {
        startBuiltinDetection();
    }
}

/* —— DroidCam path: MJPEG stream + poll /latest_detection —— */
function startDroidCamDetection() {
    // USB mode: always 127.0.0.1 (DroidCam PC client forwards USB)
    // Wi-Fi mode: user-entered IP
    let ip;
    if (droidcamMode === 'usb') {
        ip = '127.0.0.1';
    } else {
        ip = (document.getElementById('droidcam-ip')?.value || '').trim();
        if (!ip) {
            alert('Please enter your phone\'s IP address shown in the DroidCam app.');
            return;
        }
    }

    // Tell the server to open the DroidCam MJPEG stream
    fetch('/start_droidcam', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ip })
    })
        .then(r => r.json())
        .then(data => {
            if (data.error) { alert('Error: ' + data.error); return; }

            detecting = true;

            // Point the img tag at the server’s MJPEG stream
            const img = document.getElementById('droidcam-img');
            img.src = '/droidcam_feed?t=' + Date.now(); // cache-bust
            img.style.display = 'block';
            document.getElementById('detect-video').style.display = 'none';
            document.getElementById('detection-placeholder').style.display = 'none';

            // Update button
            const btn = document.getElementById('btn-start-detect');
            btn.classList.add('active');
            btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="6" width="12" height="12"/></svg> Stop Detection`;

            // Poll server for latest detected student every 1.5 s
            detectInterval = setInterval(pollLatestDetection, 1500);
        })
        .catch(err => alert('Could not connect to DroidCam.\nError: ' + err.message));
}

function pollLatestDetection() {
    fetch('/latest_detection')
        .then(r => r.json())
        .then(data => {
            if (data.detected && data.student) {
                showDetectedStudent(data.student, data.confidence);
            } else if (data.detected && !data.student) {
                showStranger(data.confidence);
            }
            // else: no face currently — leave panel as-is
        })
        .catch(() => { });
}

/* —— Built-in webcam path: browser getUserMedia + send frames —— */
function startBuiltinDetection() {
    // Use exact deviceId so the USB webcam is reliably selected on desktop
    const videoConstraint = selectedCameraDeviceId
        ? { deviceId: { exact: selectedCameraDeviceId } }
        : true;

    navigator.mediaDevices.getUserMedia({ video: videoConstraint })
        .then(stream => {
            detectStream = stream;
            detecting = true;

            const video = document.getElementById('detect-video');
            video.srcObject = stream;
            video.style.display = 'block';
            document.getElementById('droidcam-img').style.display = 'none';
            document.getElementById('detection-placeholder').style.display = 'none';

            const btn = document.getElementById('btn-start-detect');
            btn.classList.add('active');
            btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="6" y="6" width="12" height="12"/></svg> Stop Detection`;

            // Send frames every 1.5 s for server-side ML detection
            detectInterval = setInterval(sendDetectFrame, 1500);
        })
        .catch(err => {
            console.error('Camera error:', err);
            alert('Could not open camera.\nError: ' + err.message);
        });
}


function stopDetection() {
    detecting = false;
    clearInterval(detectInterval);

    if (useDroidCam) {
        // Stop the server-side DroidCam capture thread
        fetch('/stop_droidcam', { method: 'POST' }).catch(() => { });
        const img = document.getElementById('droidcam-img');
        img.src = '';
        img.style.display = 'none';
    } else {
        if (detectStream) { detectStream.getTracks().forEach(t => t.stop()); detectStream = null; }
        document.getElementById('detect-video').style.display = 'none';
    }

    document.getElementById('detection-placeholder').style.display = 'flex';
    const btn = document.getElementById('btn-start-detect');
    btn.classList.remove('active');
    btn.innerHTML = `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Start Detection`;
    resetDetectedPanel();
}


function sendDetectFrame() {
    const video = document.getElementById('detect-video');
    const canvas = document.getElementById('detect-canvas');
    if (!video.videoWidth) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);

    canvas.toBlob(blob => {
        const fd = new FormData();
        fd.append('frame', blob, 'frame.jpg');

        fetch('/detect_frame', { method: 'POST', body: fd })
            .then(r => r.json())
            .then(data => {
                if (data.detected && data.student) {
                    showDetectedStudent(data.student, data.confidence);
                } else if (data.detected && !data.student) {
                    // Face found but not in DB – show "Stranger"
                    showStranger(data.confidence);
                }
                // If not detected at all, leave panel as-is
            })
            .catch(() => {/* silently ignore network hiccups */ });
    }, 'image/jpeg', 0.8);
}

function showDetectedStudent(s, confidence) {
    document.getElementById('detected-body').style.display = 'none';
    const info = document.getElementById('detected-info');
    info.style.display = 'flex';

    // Avatar letter
    const avatarEl = document.getElementById('det-avatar');
    avatarEl.textContent = (s.name || '?')[0].toUpperCase();
    avatarEl.style.background = 'linear-gradient(135deg, #0ea5a0, #2663eb)';

    document.getElementById('det-name').textContent = s.name || '—';
    document.getElementById('det-dept').textContent = s.department || 'No Dept';
    document.getElementById('det-sem').textContent = s.semester || 'No Sem';
    document.getElementById('det-adno').textContent = s.ad_no || '—';
    document.getElementById('det-course').textContent = s.course || '—';
    document.getElementById('det-marks').textContent = s.mark != null ? s.mark : '—';
    document.getElementById('det-att').textContent = s.attendance != null ? s.attendance + '%' : '—';
    document.getElementById('det-contact').textContent = s.contact || '—';
    document.getElementById('det-email').textContent = s.email || '—';
    document.getElementById('det-confidence').textContent =
        confidence ? `✅ Confidence: ${(confidence * 100).toFixed(1)}%` : '';
}

function showStranger(confidence) {
    document.getElementById('detected-body').style.display = 'none';
    const info = document.getElementById('detected-info');
    info.style.display = 'flex';

    const avatarEl = document.getElementById('det-avatar');
    avatarEl.textContent = '?';
    avatarEl.style.background = 'linear-gradient(135deg, #dc2626, #7c3aed)';

    document.getElementById('det-name').textContent = 'Unknown Person';
    document.getElementById('det-dept').textContent = '—';
    document.getElementById('det-sem').textContent = '—';
    document.getElementById('det-adno').textContent = '—';
    document.getElementById('det-course').textContent = '—';
    document.getElementById('det-marks').textContent = '—';
    document.getElementById('det-att').textContent = '—';
    document.getElementById('det-contact').textContent = '—';
    document.getElementById('det-email').textContent = '—';
    document.getElementById('det-confidence').textContent =
        confidence ? `⚠️ Confidence: ${(confidence * 100).toFixed(1)}%` : '';
}

function resetDetectedPanel() {
    document.getElementById('detected-body').style.display = 'flex';
    document.getElementById('detected-info').style.display = 'none';
}

/* ─── Utility ───────────────────────────────────────────────── */
function showStatus(id, msg, type) {
    const el = document.getElementById(id);
    el.textContent = msg;
    el.className = `status-msg ${type}`;
    el.style.display = 'block';
    if (type === 'success' || type === 'info') {
        setTimeout(() => { if (el) el.style.display = 'none'; }, 6000);
    }
}
