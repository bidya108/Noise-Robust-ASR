from gtts import gTTS

texts = [
    "this system helps visually impaired students take exams without a scribe",
    "the streets were narrow and unpaved but very fairly clean",
    "speech recognition models convert spoken language into text efficiently",
    "machine learning enables intelligent systems to understand human speech"
]

for i, text in enumerate(texts):
    tts = gTTS(text=text, lang="en")
    tts.save(f"demo_{i+1}.wav")

print("Done! Audio files created.")