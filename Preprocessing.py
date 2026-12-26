"""
preprocessing.py

Two completely separate preprocessing paths for two completely separate models:

  1. STFT  -> feeds the Source Separation U-Net (Stage 1)
             linear frequency spacing, needed because we must reconstruct
             audio (ISTFT) accurately -- not concerned with musical pitch.

  2. CQT   -> feeds the Chord/Note/Time-Signature transformer (Stage 2)
             log frequency spacing aligned to musical semitones, run ONLY
             on the instrumental stems produced by Stage 1 (vocals excluded).

  (Mel-spectrogram for the lyrics/ASR branch is not included here --
   that path uses the vocals stem from Stage 1 and standard ASR preprocessing,
   separate from this file.)
"""

import numpy as np
import torch
import librosa


# ======================================================================
# STAGE 1 PREPROCESSING -- STFT (for source separation U-Net)
# ======================================================================

def compute_stft(audio_path, sr=44100, n_fft=2048, hop_length=512):
    """
    Load a raw audio file and compute its complex STFT.

    Returns:
        S  : complex spectrogram, shape (channels, freq_bins, time_frames)
        sr : sample rate actually used (after resampling)
    """
    y, sr = librosa.load(audio_path, sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])  # duplicate mono -> fake stereo, keep shape consistent

    stfts = []
    for channel in y:
        S_channel = librosa.stft(channel, n_fft=n_fft, hop_length=hop_length)
        stfts.append(S_channel)
    S = np.stack(stfts)  # (channels, freq_bins, time_frames), complex64

    return S, sr


def complex_to_model_input(S):
    """
    Split a complex spectrogram into real/imag channels so a Conv2d network
    (which only accepts real-valued floats) can use it as input.

    Input:  S shape (channels, freq_bins, time_frames), complex
    Output: shape (channels*2, freq_bins, time_frames), float
            [real_ch0, real_ch1, imag_ch0, imag_ch1] stacked on channel dim
    """
    real = S.real
    imag = S.imag
    model_input = np.concatenate([real, imag], axis=0)
    return model_input


def numpy_stft_to_torch_complex(S):
    """
    Convert a numpy complex STFT array into a torch complex tensor,
    ready for apply_complex_mask() during training/inference.
    """
    return torch.tensor(S, dtype=torch.complex64)


def reconstruct_waveform(stem_complex, hop_length=512):
    """
    Inverse STFT -- turns a complex spectrogram (magnitude + phase) back
    into a playable waveform.

    stem_complex: numpy array, shape (channels, freq_bins, time_frames), complex
    Returns: waveform, shape (channels, samples)
    """
    waveform = []
    for channel in stem_complex:
        wav = librosa.istft(channel, hop_length=hop_length)
        waveform.append(wav)
    return np.stack(waveform)


# ======================================================================
# STAGE 2 PREPROCESSING -- CQT (for chord/note/time-sig transformer)
# Run ONLY on instrumental stems (vocals removed by Stage 1 separation)
# ======================================================================

def compute_cqt(audio_path, sr=22050, hop_length=512, bins_per_octave=12, n_octaves=7):
    """
    Convert an instrumental stem into a CQT representation -- log-spaced
    frequency bins aligned to musical semitones (unlike STFT's linear spacing).

    Note: uses a different, lower sample rate (22050) than Stage 1's STFT
    (44100) -- CQT doesn't need the full bandwidth STFT/separation does,
    and the lower rate keeps the transform lighter for the transformer stage.

    Returns:
        cqt_norm : normalized magnitude, shape (n_bins, n_frames), float in [0,1]
    """
    y, sr = librosa.load(audio_path, sr=sr)  # mono for CQT -- pitch content doesn't need stereo

    n_bins = bins_per_octave * n_octaves  # 12 x 7 = 84 bins

    cqt = librosa.cqt(
        y,
        sr=sr,
        hop_length=hop_length,
        fmin=librosa.note_to_hz('C2'),
        n_bins=n_bins,
        bins_per_octave=bins_per_octave
    )

    cqt_mag = np.abs(cqt)  # CQT is also complex -- but we only need magnitude here,
                            # since Stage 2 only reads pitch content, never
                            # reconstructs audio back from this representation
    cqt_db = librosa.amplitude_to_db(cqt_mag, ref=np.max)

    cqt_norm = (cqt_db - cqt_db.min()) / (cqt_db.max() - cqt_db.min() + 1e-8)

    return cqt_norm  # (84, n_frames)


def chunk_cqt(cqt, chunk_frames=512, hop_frames=256):
    """
    Split a long CQT into overlapping fixed-length chunks for training.

    cqt: (n_bins, T)
    Returns: (num_chunks, n_bins, chunk_frames)
    """
    n_bins, T = cqt.shape
    chunks = []
    for start in range(0, T - chunk_frames + 1, hop_frames):
        chunk = cqt[:, start:start + chunk_frames]
        chunks.append(chunk)
    return np.stack(chunks) if chunks else np.empty((0, n_bins, chunk_frames))


# ======================================================================
# Quick self-test
# ======================================================================

if __name__ == "__main__":
    print("preprocessing.py loaded OK")
    print("Stage 1 (separation): compute_stft, complex_to_model_input, reconstruct_waveform")
    print("Stage 2 (transcription): compute_cqt, chunk_cqt")