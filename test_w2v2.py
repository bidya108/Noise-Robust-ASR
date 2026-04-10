import torch
import torchaudio
from pyctcdecode import build_ctcdecoder
from torch.utils.data import DataLoader

from src.data.dataset_wave import ASRWaveDataset
from src.utils.metrics import wer, norm_text


def collate_fn(batch):
    wavs, texts = zip(*batch)

    wav_lens = torch.tensor([w.numel() for w in wavs], dtype=torch.long)
    max_len = int(wav_lens.max().item())

    padded = torch.zeros(len(wavs), max_len, dtype=torch.float32)
    for i, w in enumerate(wavs):
        padded[i, : w.numel()] = w

    return padded, wav_lens, list(texts)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(device)

    ckpt_path = "artifacts/checkpoints/w2v2_best.pt"
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print("Loaded checkpoint:", ckpt_path)

    labels = bundle.get_labels()
    decoder_labels = list(labels)
    decoder_labels[0] = ""

    decoder = build_ctcdecoder(
        decoder_labels,
        kenlm_model_path="datasets/5gram.bin",
        alpha=0.5,
        beta=1.0,
    )

    test_meta = "datasets/meta_dev_fullpath.txt"
    test_ds = ASRWaveDataset(test_meta, max_items=100)
    loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    total_wer = 0.0
    n = 0
    shown = 0

    with torch.no_grad():
        for wav, wav_lens, texts in loader:
            wav = wav.to(device)
            wav_lens = wav_lens.to(device)

            out, out_lens = model(wav, wav_lens)
            probs = out.exp().cpu().numpy()
            out_lens = out_lens.cpu().tolist()

            for i in range(len(texts)):
                print(f"Decoding sample {n + 1}...")
                hyp = decoder.decode(probs[i][: out_lens[i]]).lower().strip()
                ref = texts[i]

                ref_norm = norm_text(ref)
                hyp_norm = norm_text(hyp)

                if shown < 8:
                    print("REF:", ref_norm)
                    print("HYP:", hyp_norm)
                    print("---")
                    shown += 1

                total_wer += wer(ref_norm, hyp_norm)
                n += 1

    final_wer = total_wer / max(1, n)
    print(f"\nFINAL WER: {final_wer:.6f}")


if __name__ == "__main__":
    main()