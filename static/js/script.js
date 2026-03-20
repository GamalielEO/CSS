
document.addEventListener('DOMContentLoaded', () => {
    console.log('App Initialized');
    const path = window.location.pathname;

    if (path.endsWith('/surveillance')) {
        initSurveillance();
    } else if (path.endsWith('/registration')) {
        setupRegistrationForm();
    }
});

function initSurveillance() {
    const videoContainer = document.getElementById('camera-feeds');
    const resultsDiv = document.getElementById('recognition-results');
    
    if (!videoContainer) return;

    const video = document.createElement('video');
    video.autoplay = true;
    video.muted = true;
    video.playsInline = true;
    video.style.width = '100%';
    video.style.maxWidth = '640px';
    video.style.borderRadius = '8px';

    videoContainer.appendChild(video);

    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
        navigator.mediaDevices.getUserMedia({ video: true })
            .then(stream => {
                video.srcObject = stream;
                video.onloadedmetadata = () => {
                    startFaceRecognition(video, resultsDiv);
                };
            })
            .catch(err => {
                console.error('Error accessing camera:', err);
                videoContainer.innerHTML = `<p style="color:red;">Could not access the camera: ${err.message}</p>`;
            });
    } else {
        videoContainer.innerHTML = '<p style="color:red">Your browser does not support webcam access.</p>';
    }
}

function startFaceRecognition(video, resultsDiv) {
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');
    const captureInterval = 2000; // Capture a frame every 2 seconds

    setInterval(() => {
        // Set canvas size to match video display size
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        // Draw the current video frame to the canvas
        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        // Convert the canvas image to a Blob
        canvas.toBlob(blob => {
            if (blob) {
                sendFrameForRecognition(blob, resultsDiv);
            }
        }, 'image/jpeg');
    }, captureInterval);
}

async function sendFrameForRecognition(frameBlob, resultsDiv) {
    const formData = new FormData();
    formData.append('image', frameBlob, 'frame.jpg');

    try {
        const response = await fetch('/api/recognize', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorData = await response.json();
            updateRecognitionUI(resultsDiv, errorData.message, true);
            return;
        }

        const result = await response.json();

        if (result.success) {
            const message = `Welcome, ${result.name}!`;
            updateRecognitionUI(resultsDiv, message, false);
        } else {
            updateRecognitionUI(resultsDiv, 'ACCESS DENIED', true);
        }
    } catch (error) {
        console.error('Error during recognition:', error);
        updateRecognitionUI(resultsDiv, 'Network error. Please check the connection.', true);
    }
}

function updateRecognitionUI(resultsDiv, message, isError) {
    if (!resultsDiv) return;
    
    resultsDiv.textContent = message;
    resultsDiv.style.color = isError ? '#e74c3c' : '#2ecc71';
    resultsDiv.style.borderColor = isError ? '#e74c3c' : '#2ecc71';
    resultsDiv.style.display = 'block';
}

function setupRegistrationForm() {
    const form = document.getElementById('registration-form');
    const messageDiv = document.getElementById('message');

    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const formData = new FormData(form);
        const name = formData.get('name');
        const images = formData.getAll('images');

        // Basic validation
        if (!name.trim()) {
            showMessage('Please enter a name.', true);
            return;
        }
        if (images.length === 0 || images.every(img => img.size === 0)) {
            showMessage('Please select at least one image.', true);
            return;
        }

        showMessage('Registering... Please wait.', false);

        try {
            const response = await fetch('/api/register-face', {
                method: 'POST',
                body: formData
            });
            
            const result = await response.json();

            if (response.ok && result.success) {
                showMessage(result.message, false);
                form.reset();
            } else {
                showMessage(result.message || 'Registration failed. Please try again.', true);
            }
        } catch (error) {
            console.error('Error during registration:', error);
            showMessage('An unexpected error occurred. Please check the console.', true);
        }
    });
}

function showMessage(message, isError) {
    const messageDiv = document.getElementById('message');
    if (!messageDiv) return;

    messageDiv.textContent = message;
    messageDiv.className = isError ? 'error' : 'success';
    messageDiv.style.display = 'block';
}
