import librosa
import soundfile as sf
import numpy as np
import os

def add_noise(clean_path, noise_path, out_path):
    clean, sr = librosa.load(clean_path, sr=16000)
    noise, _ = librosa.load(noise_path, sr=16000)

    if len(noise) < len(clean):
        noise = np.tile(noise, int(len(clean)/len(noise)) + 1)

    noise = noise[:len(clean)]

    # Better noise level
    noisy = clean + 0.1 * noise

    # Safe normalization
    max_val = np.max(np.abs(noisy)) + 1e-6
    noisy = noisy / max_val

    sf.write(out_path, noisy, sr)


clean_meta = "datasets/meta_train_fullpath.txt"
noise_file = "./noise.wav"
output_meta = "datasets/meta_train_noisy.txt"

os.makedirs("datasets/noisy_audio", exist_ok=True)

with open(clean_meta, "r") as f, open(output_meta, "w") as out:
    for line in f:
        parts = line.strip().split("|", 1)
        if len(parts) != 2:
            continue

        path, text = parts

        out_path = os.path.join(
            "datasets/noisy_audio",
            os.path.basename(path)
        )

        add_noise(path, noise_file, out_path)

        out.write(f"{out_path}|{text}\n")

print("Noisy dataset created!")