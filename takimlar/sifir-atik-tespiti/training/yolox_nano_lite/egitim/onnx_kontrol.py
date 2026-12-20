import sys,numpy as np,onnx,onnxruntime as rt
m=sys.argv[1];o=onnx.load(m);R=np.load(m[:-5]+'.ref.npz');A=['cikis8','cikis16','cikis32']
for a in A: o.graph.output.append(onnx.helper.make_tensor_value_info(a,1,None))
s=rt.InferenceSession(o.SerializeToString(),providers=['CPUExecutionProvider']);e=[0]*3
for i in range(len(R['x'])):
    for k,v in enumerate(s.run(A,{'input':R['x'][i:i+1]})): e[k]=max(e[k],float(np.abs(v-R[A[k]][i:i+1]).max()))
print('SONUC ONNX-PyTorch en buyuk fark',['%.1e'%v for v in e],len(R['x']),'gorsel')
