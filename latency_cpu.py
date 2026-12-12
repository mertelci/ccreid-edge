"""CPU gecikme ölçümü: PyTorch modeli -> ONNX -> ONNX Runtime (CPU)."""
import csv, os, platform, statistics, time
import numpy as np
import onnxruntime as ort
import torch

from configs.default_img import _C
from models.img_resnet import ResNet50
from models.img_osnet import OSNetReID

MODELS = {            # ad: (sınıf, özellik boyutu)
    'resnet50':   (ResNet50, 4096),
    'osnet_x1_0': (OSNetReID, 1024),
    'osnet_x0_5': (OSNetReID, 512),
}
SIZES = [(384, 192), (256, 128)]
THREADS = [1, 6]
WARMUP, RUNS = 50, 500


def build(name):
    cfg = _C.clone()
    cfg.defrost()
    cfg.MODEL.NAME = name
    cls, dim = MODELS[name]
    cfg.MODEL.FEATURE_DIM = dim
    return cls(cfg).eval()


def export(model, path, h, w):
    x = torch.randn(1, 3, h, w)
    torch.onnx.export(model, x, path, input_names=['input'], output_names=['feat'],
                      opset_version=17, dynamo=False)
    # Doğrulama: PyTorch ve ONNX aynı çıktıyı veriyor mu?
    with torch.no_grad():
        ref = model(x).numpy()
    out = ort.InferenceSession(path, providers=['CPUExecutionProvider']).run(None, {'input': x.numpy()})[0]
    cos = float((ref * out).sum() / (np.linalg.norm(ref) * np.linalg.norm(out)))
    return cos


def bench(path, h, w, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])
    x = np.random.randn(1, 3, h, w).astype(np.float32)
    for _ in range(WARMUP):
        sess.run(None, {'input': x})
    ts = []
    for _ in range(RUNS):
        t = time.perf_counter()
        sess.run(None, {'input': x})
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return statistics.median(ts), ts[int(0.9 * len(ts))]


if __name__ == '__main__':
    os.makedirs('onnx', exist_ok=True)
    print('CPU:', platform.processor())
    rows = []
    for name in MODELS:
        model = build(name)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        for h, w in SIZES:
            path = f'onnx/{name}_{h}x{w}.onnx'
            cos = export(model, path, h, w)
            for th in THREADS:
                med, p90 = bench(path, h, w, th)
                row = dict(model=name, params_M=round(params, 2), input=f'{h}x{w}',
                           threads=th, median_ms=round(med, 2), p90_ms=round(p90, 2),
                           fps=round(1000 / med, 1), onnx_cos=round(cos, 5))
                rows.append(row)
                print(row)
    with open('latency_cpu.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    print('\nKaydedildi: latency_cpu.csv')
