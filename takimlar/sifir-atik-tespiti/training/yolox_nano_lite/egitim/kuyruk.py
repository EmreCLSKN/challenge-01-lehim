"""Ham YOLOX basliklarina (cikis8/16/32) kutu cozme + NMS kuyrugu ekler ve TIDL prototxt'sini yazar."""
import re, numpy as np, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
def kuyruk_ekle(o, ad, nc, tip, cik, N=416):
    g = o.graph
    def sab(n, a): g.initializer.append(nh.from_array(np.asarray(a), n)); return n
    def dg(op, i, c, **k): g.node.append(h.make_node(op, i, [c], name='son_' + c, **k)); return c
    P = []; sab('sh', np.array([1, -1, 5 + nc], np.int64)); iz = []; st = []
    for n, s in zip(ad, (8, 16, 32)):
        k = N // s; y, z = np.meshgrid(np.arange(k), np.arange(k), indexing='ij'); iz.append(np.stack([z, y], -1).reshape(-1, 2) * s); st.append(np.full((k * k, 1), s))
        P.append(dg('Reshape', [dg('Transpose', [n], n + '_t', perm=[0, 2, 3, 1]), 'sh'], n + '_r'))
    izg = np.concatenate(iz).astype(np.float32)[None]; adm = np.concatenate(st).astype(np.float32)[None]; A = izg.shape[1]
    H = dg('Concat', P, 'hepsi', axis=1); sab('izgara', izg); sab('adim', adm); sab('yari', np.array(.5, np.float32))
    dg('Split', [H], 'bos'); g.node[-1].output[:] = ['xy', 'wh', 'nesne', 'sinif']; g.node[-1].attribute.extend([h.make_attribute('axis', 2), h.make_attribute('split', [2, 2, 1, nc])])
    mr = dg('Add', [dg('Mul', ['xy', 'adim'], 'xy1'), 'izgara'], 'merkez'); yr = dg('Mul', [dg('Mul', [dg('Exp', ['wh'], 'wh1'), 'adim'], 'wh2'), 'yari'], 'yarim')
    K = dg('Concat', [dg('Sub', [mr, yr], 'ust'), dg('Add', [mr, yr], 'alt')], 'kutular', axis=2)
    SK = dg('Mul', [dg('Sigmoid', ['nesne'], 'n1'), dg('Sigmoid', ['sinif'], 's1')], 'skorlar'); ST = dg('Transpose', [SK], 'skor_t', perm=[0, 2, 1])
    sab('mk', np.array([200], np.int64)); sab('iou', np.array([.45], np.float32)); sab('esik', np.array([.05], np.float32)); dg('NonMaxSuppression', [K, ST, 'mk', 'iou', 'esik'], 'sec')
    sab('i1', np.array(1, np.int64)); sab('i2', np.array(2, np.int64)); sab('i0', np.array(0, np.int64)); sab('b12', np.array([1, 2], np.int64)); sab('eksi', np.array([-1, 1], np.int64))
    dg('Gather', ['sec', 'i1'], 'labels', axis=1); dg('Gather', ['sec', 'i2'], 'kid', axis=1); dg('Gather', [dg('Gather', [K, 'i0'], 'k0', axis=0), 'kid'], 'dk', axis=0)
    dg('GatherND', [dg('Gather', [ST, 'i0'], 'st0', axis=0), dg('Gather', ['sec', 'b12'], 'ci', axis=1)], 'ds'); dg('Concat', ['dk', dg('Reshape', ['ds', 'eksi'], 'ds1')], 'dets', axis=1)
    del g.output[:]; g.output.extend([h.make_tensor_value_info('dets', T.FLOAT, [None, 5]), h.make_tensor_value_info('labels', T.INT64, [None])])
    o = onnx.shape_inference.infer_shapes(o); onnx.checker.check_model(o); onnx.save(o, cik)
    t = open(tip).read(); t = re.sub(r'num_classes: \d+', f'num_classes: {nc}', t); t = re.sub(r'confidence_threshold: [\d.]+', 'confidence_threshold: 0.05', t)
    for e, y in zip(re.findall(r'  yolo_param \{\s+input: "(\w+)"', t), ad): t = t.replace(f'input: "{e}"', f'input: "{y}"')
    open(cik[:-5] + '.prototxt', 'w').write(t)
    return o, A
