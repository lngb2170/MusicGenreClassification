# sửa nhẹ: đảm bảo device, load label map nếu có, convert mel -> PIL trực tiếp
import gradio as gr
import numpy as np
import librosa
import torch
from PIL import Image
import io
import torchvision.transforms as T
from torchvision.models import resnet18
import torch.nn as nn
import os

labels = ["blues","classical","country","disco","hiphop","jazz","metal","pop","reggae","rock"]

def load_model(path="models/cnn_model.pth", device=None, label_map_path="models/class_to_idx.pth"):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1,64,7,2,3,bias=False)
    model.fc = nn.Linear(model.fc.in_features, len(labels))
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()

    # try load class_to_idx if present
    class_to_idx = None
    if os.path.exists(label_map_path):
        class_to_idx = torch.load(label_map_path)
        # invert to idx->class_name
        idx_to_class = {v:k for k,v in class_to_idx.items()}
    else:
        idx_to_class = {i: labels[i] for i in range(len(labels))}

    return model, device, idx_to_class

model, device, idx_to_class = load_model()

transform = T.Compose([
    T.Resize((224,224)),
    T.ToTensor(),
    T.Normalize([0.5],[0.5])
])

def mel_to_pil_direct(mel_db):
    # mel_db: numpy (n_mels, frames) float, normalized
    # scale to 0..255 for stable image creation
    m = mel_db.copy()
    m = m - m.min()
    if m.max() > 0:
        m = m / m.max()
    m = (m * 255).astype(np.uint8)
    # convert to PIL (transpose so that width=frames, height=n_mels)
    img = Image.fromarray(m)  # mode 'L'
    return img

def audio_to_mel_np(audio_path_or_bytes, sr=22050, n_mels=128):
    if isinstance(audio_path_or_bytes, (bytes, bytearray)):
        y, _ = librosa.load(io.BytesIO(audio_path_or_bytes), sr=sr)
    else:
        y, _ = librosa.load(audio_path_or_bytes, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # normalize (zero mean, unit std) — keep this for model input
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    return mel_db

def predict(input_audio=None, input_image=None):
    if input_audio:
        mel_db = None
        if isinstance(input_audio, tuple) and len(input_audio) == 2:
            sr, arr = input_audio
            y = np.asarray(arr).astype(np.float32)
            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_db = (mel_db - mel_db.mean())/(mel_db.std()+1e-6)
        else:
            mel_db = audio_to_mel_np(input_audio)
        display_img = mel_to_pil_direct(mel_db)
    elif input_image:
        img = Image.open(input_image).convert("L")
        arr = np.array(img).astype(np.float32)
        if arr.max() > 0:
            mel_db = (arr - arr.mean())/(arr.std()+1e-6)
        else:
            mel_db = arr
        display_img = img
    else:
        return "No input", None, None

    x = transform(display_img).unsqueeze(0).to(device)  # ensure on same device
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    top_idx = int(probs.argmax())
    top_label = idx_to_class.get(top_idx, labels[top_idx])
    prob_dict = {idx_to_class.get(i, labels[i]): float(probs[i]) for i in range(len(probs))}
    return top_label, prob_dict, display_img

iface = gr.Interface(
    fn=predict,
    inputs=[gr.Audio(sources=["microphone","upload"], type="filepath", label="Record or Upload Audio (preferred)"),
            gr.Image(type="filepath", label="Or Upload Mel-Spectrogram Image")],
    outputs=[gr.Textbox(label="Predicted Genre"),
             gr.Label(num_top_classes=5, label="Probabilities"),
             gr.Image(type="pil", label="Spectrogram / input image")],
    title="Music Genre Classification — Audio or Mel Image",
    description="Upload/record audio (recommended), or upload mel-spectrogram image. The app will convert audio->mel on the fly."
)

if __name__ == "__main__":
    iface.launch()
