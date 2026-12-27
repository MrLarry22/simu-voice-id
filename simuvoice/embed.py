"""Speaker embeddings from a pretrained ResNet34 (WeSpeaker, trained on VoxCeleb)."""
import numpy as np
import sherpa_onnx

from . import SR


class Embedder:
    def __init__(self, path, threads=1):
        self.m = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=threads))

    def __call__(self, x):
        s = self.m.create_stream()
        s.accept_waveform(SR, np.asarray(x, np.float32))
        s.input_finished()
        v = np.asarray(self.m.compute(s), np.float32)
        return v / np.linalg.norm(v)
