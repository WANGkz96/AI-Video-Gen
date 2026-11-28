"""Use the CPU spectrogram on Packet instances that run cinematic A2V."""

import sys
from pathlib import Path


def patch_comfy_audio(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    original = (
        'spec = torch.stft(waveform.reshape(-1, shape[-1]), self.n_fft, '
        'self.hop_length, self.win_length, self.window, center=True, pad_mode="reflect", '
        'normalized=False, onesided=True, return_complex=True)'
    )
    patched = (
        'spec = torch.stft(waveform.reshape(-1, shape[-1]).cpu(), self.n_fft, '
        'self.hop_length, self.win_length, self.window.cpu(), center=True, pad_mode="reflect", '
        'normalized=False, onesided=True, return_complex=True).to(waveform.device)'
        '  # Packet cuFFT workaround'
    )
    if patched in source:
        return
    if source.count(original) != 1:
        raise ValueError("Expected one spectrogram implementation in the pinned ComfyUI audio.py.")
    path.write_text(source.replace(original, patched), encoding="utf-8")


if __name__ == "__main__":
    patch_comfy_audio(Path(sys.argv[1]))
