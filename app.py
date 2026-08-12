from flask import Flask, render_template, request
import os
import subprocess
import tempfile

import torch
import torchaudio
import librosa
import soundfile as sf
import noisereduce as nr
from huggingface_hub import hf_hub_download
from pyctcdecode import build_ctcdecoder

app = Flask(__name__)

# ---- Load model + decoder once at startup ----
checkpoint_path = hf_hub_download(
    repo_id="bidya003/wav2vec2-noisy-asr",
    filename="w2v2_best.pt"
)

bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model = bundle.get_model()
model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
model.eval()

labels = bundle.get_labels()
decoder_labels = list(labels)
decoder_labels[0] = ""

lm_path = "datasets/5gram.bin"

decoder = build_ctcdecoder(decoder_labels, kenlm_model_path=lm_path)


def convert_to_wav_if_needed(input_path: str) -> str:
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".wav":
        return input_path

    wav_path = input_path + ".wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", wav_path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return wav_path


def transcribe(audio_path: str) -> str:
    wav_path = convert_to_wav_if_needed(audio_path)

    y, sr = librosa.load(wav_path, sr=16000, mono=True)
    y = nr.reduce_noise(y=y, sr=sr, prop_decrease=1.0)

    wav = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
    wav_lens = torch.tensor([wav.shape[1]])

    with torch.no_grad():
        out, out_lens = model(wav, wav_lens)
        out = out.log_softmax(dim=-1)
        probs = out.exp().numpy()

    decoded = decoder.decode(probs[0][: int(out_lens[0])])
    return decoded.lower().strip()


@app.route("/", methods=["GET", "POST"])
def index():
    output = ""

    if request.method == "POST":
        if "audio" not in request.files:
            return render_template("index.html", output="No audio file received.")

        file = request.files["audio"]

        if file.filename == "":
            return render_template("index.html", output="No file selected.")

        suffix = os.path.splitext(file.filename)[1]
        if suffix == "":
            suffix = ".wav"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
            temp_path = temp_audio.name
            file.save(temp_path)

        try:
            output = transcribe(temp_path)
        except Exception as e:
            output = f"Error during transcription: {str(e)}"
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return render_template("index.html", output=output)


if __name__ == "__main__":
    app.run(debug=True)