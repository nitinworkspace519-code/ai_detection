const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const browseBtn = document.getElementById('browseBtn');
const fileInfo = document.getElementById('fileInfo');
const imageOption = document.getElementById('imageOption');
const videoOption = document.getElementById('videoOption');

browseBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', () => handleFile(fileInput.files[0]));

['dragenter', 'dragover', 'dragleave', 'drop'].forEach(event =>
    dropZone.addEventListener(event, e => e.preventDefault())
);

dropZone.addEventListener('dragover', () => dropZone.classList.add('drag-over'));
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));

dropZone.addEventListener('drop', e => {
    dropZone.classList.remove('drag-over');
    handleFile(e.dataTransfer.files[0]);
});

function handleFile(file) {
    if (!file) return;

    fileInput.files = new DataTransfer().files;
    fileInfo.textContent = `${file.type.startsWith('image/') ? 'Image' : 'Video'} selected: ${file.name}`;

    if (file.type.startsWith('image/')) {
        imageOption.checked = true;
        toggleOption(true);
    } else if (file.type.startsWith('video/')) {
        videoOption.checked = true;
        toggleOption(false);
    }
}

function toggleOption(isImage) {
    document.querySelectorAll('.option')[0].classList.toggle('selected', isImage);
    document.querySelectorAll('.option')[1].classList.toggle('selected', !isImage);
}

imageOption.addEventListener('change', () => toggleOption(true));
videoOption.addEventListener('change', () => toggleOption(false));
