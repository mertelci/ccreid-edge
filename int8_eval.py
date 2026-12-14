"""
INT8 deneyi: eğitilmiş bir modeli FP32 ve INT8 (ONNX Runtime, CPU) olarak PRCC testinde değerlendirir.

Ne yapar:
  1. Ayar dosyasından modeli kurar, kayıtlı ağırlıkları (checkpoint) yükler.
  2. Modeli ONNX'e çevirir (FP32).
  3. Eğitim kümesinden 256 görüntüyle kalibrasyon yapıp INT8 modele dönüştürür.
  4. FP32 ve INT8 modelleri PRCC testinde tek geçişle (aynasız) değerlendirir:
     aynı kıyafet (SC) ve kıyafet değişimli (CC) Rank-1 / mAP.
  5. Sonuçları <out>/int8_results.csv dosyasına ekler.

Doğrulama: FP32 satırı, aynı modelin aynasız test sonucuyla (Excel'deki "aynasız" sütunları)
en fazla ~0,1 puan farkla aynı çıkmalı. Çıkmıyorsa boru hattında hata vardır.

Örnek:
  python int8_eval.py --cfg configs/osnet05_cal_256.yaml \
      --ckpt /kaggle/input/.../osnet05_cal_256_s1/checkpoint_ep60.pth.tar \
      --tag osnet05_cal_256_s1 --root /kaggle/working/data --out /kaggle/working/int8
"""
import argparse, csv, os, time
import numpy as np
import torch
import onnxruntime as ort
from torch.utils.data import DataLoader
from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantFormat,
                                      QuantType, CalibrationMethod)

from configs.default_img import _C
from data.datasets.prcc import PRCC
from data.dataset_loader import ImageDataset
import data.img_transforms as T
from models.img_resnet import ResNet50
from models.img_osnet import OSNetReID
from tools.eval_metrics import evaluate

MODEL_CLASSES = {'resnet50': ResNet50, 'osnet_x1_0': OSNetReID, 'osnet_x0_5': OSNetReID}


def build_model(cfg, ckpt_path):
    model = MODEL_CLASSES[cfg.MODEL.NAME](cfg)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    return model.eval()


def export_onnx(model, path, h, w):
    x = torch.randn(1, 3, h, w)
    torch.onnx.export(model, x, path, input_names=['input'], output_names=['feat'],
                      dynamic_axes={'input': {0: 'b'}, 'feat': {0: 'b'}},
                      opset_version=17, dynamo=False)


class CalibReader(CalibrationDataReader):
    def __init__(self, batches):
        self.it = iter([{'input': b} for b in batches])

    def get_next(self):
        return next(self.it, None)


def calib_batches(dataset, transform, n=256, bs=32, seed=0):
    rs = np.random.RandomState(seed)
    idx = rs.choice(len(dataset.train), size=n, replace=False)
    subset = [dataset.train[i] for i in idx]
    loader = DataLoader(ImageDataset(subset, transform), batch_size=bs, shuffle=False, num_workers=4)
    return [imgs.numpy() for imgs, _, _, _ in loader]


def extract(sess, items, transform, bs=64):
    loader = DataLoader(ImageDataset(items, transform), batch_size=bs, shuffle=False, num_workers=4)
    feats, pids, camids = [], [], []
    for imgs, p, c, _ in loader:
        f = sess.run(None, {'input': imgs.numpy()})[0]
        feats.append(f / np.linalg.norm(f, axis=1, keepdims=True))
        pids.append(p.numpy()); camids.append(c.numpy())
    return np.concatenate(feats), np.concatenate(pids), np.concatenate(camids)


def run_eval(onnx_path, dataset, transform, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(onnx_path, so, providers=['CPUExecutionProvider'])
    qsf, qsp, qsc = extract(sess, dataset.query_same, transform)
    qdf, qdp, qdc = extract(sess, dataset.query_diff, transform)
    gf, gp, gc = extract(sess, dataset.gallery, transform)
    cmc_s, map_s = evaluate(-qsf @ gf.T, qsp, gp, qsc, gc)
    cmc_d, map_d = evaluate(-qdf @ gf.T, qdp, gp, qdc, gc)
    return dict(SC_R1=100 * cmc_s[0], SC_mAP=100 * map_s, CC_R1=100 * cmc_d[0], CC_mAP=100 * map_d), gf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--root', default='/kaggle/working/data')
    ap.add_argument('--out', default='/kaggle/working/int8')
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = _C.clone()
    cfg.defrost()
    cfg.merge_from_file(args.cfg)
    cfg.DATA.ROOT = args.root
    h, w = cfg.DATA.HEIGHT, cfg.DATA.WIDTH
    transform = T.Compose([T.Resize((h, w)), T.ToTensor(),
                           T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    dataset = PRCC(root=cfg.DATA.ROOT)

    t0 = time.time()
    model = build_model(cfg, args.ckpt)
    fp32 = os.path.join(args.out, f'{args.tag}_fp32.onnx')
    pre = os.path.join(args.out, f'{args.tag}_pre.onnx')
    int8 = os.path.join(args.out, f'{args.tag}_int8.onnx')
    export_onnx(model, fp32, h, w)

    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(fp32, pre)
        src = pre
    except Exception as e:
        print('quant_pre_process atlandı:', e)
        src = fp32
    quantize_static(src, int8, CalibReader(calib_batches(dataset, transform)),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    print(f'[{args.tag}] ONNX FP32 ve INT8 hazır ({time.time() - t0:.0f} sn)', flush=True)

    rows, gfeats = [], {}
    for prec, path in (('FP32', fp32), ('INT8', int8)):
        t1 = time.time()
        res, gfeats[prec] = run_eval(path, dataset, transform, args.threads)
        row = dict(tag=args.tag, precision=prec, **{k: round(v, 2) for k, v in res.items()},
                   onnx_MB=round(os.path.getsize(path) / 2**20, 2), eval_sn=round(time.time() - t1))
        rows.append(row)
        print(row, flush=True)
    cos = float(np.mean(np.sum(gfeats['FP32'] * gfeats['INT8'], axis=1)))
    for r in rows:
        r['cos_fp32_int8'] = round(cos, 4)
    print(f'[{args.tag}] FP32-INT8 ortalama kosinüs benzerliği (galeri): {cos:.4f}')

    out_csv = os.path.join(args.out, 'int8_results.csv')
    new = not os.path.exists(out_csv)
    with open(out_csv, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            wr.writeheader()
        wr.writerows(rows)
    print('Kaydedildi:', out_csv)


if __name__ == '__main__':
    main()
