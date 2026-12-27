import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
os.chdir(ROOT_DIR)

os.makedirs('models', exist_ok=True)

print("=" * 50)
print("Экспорт CRNN в ONNX")
print("=" * 50)

from inference import NUM_CLASSES

class CRNN(nn.Module):
    def __init__(self, num_classes, img_height=32):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, 2), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        with torch.no_grad():
            self.cnn_output_height = self.cnn(torch.zeros(1, 1, img_height, 256)).shape[2]
        self.rnn = nn.LSTM(512 * self.cnn_output_height, 256, 2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.view(b, c * h, w).permute(0, 2, 1)
        out = self.fc(self.rnn(conv)[0])
        return out, torch.full((b,), out.size(1), dtype=torch.long, device=out.device)

model_crnn = CRNN(NUM_CLASSES, img_height=32)
ckpt = torch.load("best_crnn_model.pth", map_location="cpu", weights_only=False)
model_crnn.load_state_dict(ckpt["model_state_dict"])
model_crnn.eval()

dummy = torch.randn(1, 1, 32, 256)
torch.onnx.export(
    model_crnn, dummy, "models/crnn.onnx",
    input_names=["input"], output_names=["output", "input_lengths"],
    dynamic_axes={"input": {0: "batch", 3: "width"},
                  "output": {0: "batch", 1: "sequence"},
                  "input_lengths": {0: "batch"}},
    opset_version=17, do_constant_folding=True,
)
print("CRNN экспортирован")

sess = ort.InferenceSession("models/crnn.onnx", providers=["CPUExecutionProvider"])
with torch.no_grad():
    t_out, _ = model_crnn(dummy)
o_out, o_len = sess.run(None, {"input": dummy.numpy()})
diff = np.abs(t_out.numpy() - o_out).max()
print(f"Max diff CRNN: {diff:.2e}")
assert diff < 1e-4

for bs in (1, 4, 8):
    x = np.random.randn(bs, 1, 32, 256).astype(np.float32)
    y = sess.run(None, {"input": x})[0]
    print(f"  batch={bs} -> output {y.shape}")

warmup, runs = 10, 100
for _ in range(warmup):
    sess.run(None, {"input": dummy.numpy()})
times = []
for _ in range(runs):
    t = time.perf_counter()
    sess.run(None, {"input": dummy.numpy()})
    times.append((time.perf_counter() - t) * 1000)
arr = np.array(times)
print(f"CRNN latency: p50={np.percentile(arr,50):.2f} p95={np.percentile(arr,95):.2f} p99={np.percentile(arr,99):.2f} мс")
print(f"CRNN size: {os.path.getsize('models/crnn.onnx')/1024/1024:.2f} МБ")

print("\n" + "=" * 50)
print("Экспорт TrOCR encoder (ViT) в ONNX")
print("=" * 50)
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from peft import PeftModel

base = VisionEncoderDecoderModel.from_pretrained("raxtemur/trocr-base-ru")
trocr = PeftModel.from_pretrained(base, "./my_trocr_lora").merge_and_unload()
trocr.eval()
enc = trocr.encoder
dummy_pv = torch.randn(1, 3, 384, 384)

torch.onnx.export(
    enc, dummy_pv, "models/trocr_encoder.onnx",
    input_names=["pixel_values"], output_names=["last_hidden_state"],
    dynamic_axes={"pixel_values": {0: "batch"}, "last_hidden_state": {0: "batch"}},
    opset_version=17, do_constant_folding=True,
)
print("TrOCR encoder экспортирован")

sess2 = ort.InferenceSession("models/trocr_encoder.onnx", providers=["CPUExecutionProvider"])
with torch.no_grad():
    t_enc = enc(dummy_pv).last_hidden_state.numpy()
o_enc = sess2.run(None, {"pixel_values": dummy_pv.numpy()})[0]
diff2 = np.abs(t_enc - o_enc).max()
print(f"Max diff TrOCR encoder: {diff2:.2e}")
assert diff2 < 1e-3

for bs in (1, 2):
    x = np.random.randn(bs, 3, 384, 384).astype(np.float32)
    y = sess2.run(None, {"pixel_values": x})[0]
    print(f"  batch={bs} -> {y.shape}")

for _ in range(warmup):
    sess2.run(None, {"pixel_values": dummy_pv.numpy()})
times = []
for _ in range(runs):
    t = time.perf_counter()
    sess2.run(None, {"pixel_values": dummy_pv.numpy()})
    times.append((time.perf_counter() - t) * 1000)
arr = np.array(times)
print(f"TrOCR enc latency: p50={np.percentile(arr,50):.2f} p95={np.percentile(arr,95):.2f} p99={np.percentile(arr,99):.2f} мс")
print(f"TrOCR enc size: {os.path.getsize('models/trocr_encoder.onnx')/1024/1024:.2f} МБ")

print("\n" + "=" * 50)
print("Итог:")
print("  CRNN: ONNX (полный) + проверка эквивалентности + latency")
print("  TrOCR: ONNX encoder + PyTorch decoder (генеративная часть, п.3.5)")
print("=" * 50)