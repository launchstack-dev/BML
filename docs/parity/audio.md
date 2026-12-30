# `bml.audio` scorecard

- Upstream reference: `torchaudio` (`torchaudio.functional`, `torchaudio.transforms`, `torchaudio.models`, and `torch.stft`/`torch.istft`).
- Pinned oracle version: `torchaudio==2.11.1+cpu` (paired with `torch==2.16.0+cpu` in `reference/.venv-vision-audio`).
- Blood package state: built with **15 passing unit tests** and **7 passing torchaudio 2.11.1+cpu cassettes** (`audio/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

`Waveform` stores multi-channel planar samples `(channels, num_frames)` with explicit `sample_rate: u64`. Pure-Blood RIFF/WAVE PCM16 encode and decode handle mono and stereo streams and skip word-aligned non-audio RIFF metadata chunks cleanly. Spectral transforms (`stft`, `spectrogram`, `mel_filterbank`, `mel_spectrogram`, `amplitude_to_db`, orthonormal DCT-II `mfcc`, and windowed-sinc `resample_sinc`) match `torchaudio` frame counts, reflect center-padding, HTK and Slaney mel scales, and decibel clamping.

`speech_models.blood` adds pure-Blood speech recognition architectures and sequence losses over `bml.torch` (`caps: []`, zero FFI). `ConformerBlock` and `ConformerEncoder` implement macaron half-step feed-forward layers, multi-head self-attention, depthwise-separable 1D convolution modules with GLU, LayerNorm, and SiLU, and a final LayerNorm with full reverse-mode autograd. `ctc_loss` and `rnnt_loss` run exact log-space forward-backward dynamic programming with blank handling and exact analytical gradients wired into `bml.torch.Session.backward` via `ctc_loss_node`, `ctc_loss_logits`, and `rnnt_loss_logits`. `RnntModel` combines an LSTM acoustic encoder, an embedding plus LSTM prediction network, an additive tanh joint network, and streaming greedy decoding. `ConformerBlock`, `ConformerEncoder`, and `RnntModel` all expose `parameters`, `param_names`, `param_map`, and CRC-32 sealed `BMT2` checkpoint save and load codecs.

## API families

| API family | Status | Implementation | Oracle evidence (7 cassettes + 15 unit tests) |
| --- | --- | --- | --- |
| `Waveform` and pure-Blood RIFF/WAVE PCM16 I/O (`encode_wav_pcm16`, `decode_wav_pcm16`) | adapted | built (mono/stereo, metadata chunk skipping, corruption/truncation rejection) | `audio_tests.blood` stereo/corruption tests + `bml.examples` WAV round-trip |
| Windowing, STFT, ISTFT, and spectrogram (`hann_window`, `stft`, `stft_windowed`, `istft`, `istft_windowed`, `spectrogram`) | parity | built (reflect padding when `center=true`, exact overlap-add `istft`) | 2 cassettes pass (`stft_center_true_and_false`, `spectrogram_power_and_magnitude`) |
| Mel filterbanks, mel spectrogram, dB scaling, and MFCC (`mel_filterbank`, `mel_filterbank_ex` `Htk`/`Slaney` + Slaney area norm, `mel_spectrogram`, `amplitude_to_db`, `dct_matrix`, `mfcc`) | parity | built | 4 cassettes pass (`mel_filterbank_htk_and_slaney`, `mel_spectrogram_htk`, `amplitude_to_db_power_and_mag`, `mfcc_and_dct_ortho`) |
| Resampling (`resample`, `resample_sinc`, `resample_linear`) | adapted | built (bandlimited windowed-sinc polyphase resampling + fast linear option) | `resample_sinc_down_and_up` passes |
| Audio augmentation (`time_masking`, `freq_masking`, `add_noise` + deterministic range/injected helpers) | adapted | built (`SplitMix64` seeded wrappers over deterministic kernels) | `audio_tests.blood` unit tests |
| Local dataset batching and classifier (`bml.audio.FeatureConfig`, `extract_mfcc_summary`, `bml.audio.Dataset`, `bml.audio.Batch`, `bml.audio.Classifier` MLP with sealed `BMA1` persistence) | adapted | built | `audio_tests.blood` training and bit-exact `BMA1` reload test |
| Official RFC 9639 FLAC codec (`probe_flac`, `encode_flac`, `decode_flac`) | adapted | built (`source: .Blood` official `flac@v0.0.25`: 16-bit encode, 16/24-bit mono/stereo decode, zero FFI) | `flac_codec_tests.blood` mono/stereo bit-exact lossless and corruption tests pass |
| Speech architectures and sequence losses (`ConformerConvModule`, `ConformerBlock`, `ConformerEncoder`, `ctc_loss`, `ctc_loss_node`, `ctc_loss_logits`, `ctc_greedy_decode`, `ctc_greedy_decode_batch`, `rnnt_loss`, `rnnt_loss_logits`, `RnntModel` with `BMT2` persistence) | adapted | built (pure-Blood autograd forward/backward, exact log-space CTC and RNN-T DP, greedy decoders, CRC-32 `BMT2` codecs) | `speech_models_tests.blood` (5 tests: CTC/RNN-T central finite-difference gradient checks, greedy collapse/blank rules, Conformer and RNN-T training convergence, bit-exact `BMT2` reload and corruption checks) |
| MP3/Opus codecs, optional FFmpeg FFI | pending | not started | none yet |

## Explicit exclusions

- Python SoX/FFmpeg bindings and `torchaudio` runtime backend dispatch.
- Network dataset/model downloads, pickle checkpoints, notebook audio widgets, and plotting.
