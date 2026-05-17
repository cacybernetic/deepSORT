import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("./runs/reid_osnet_x1_0/checkpoints/best.onnx",
                            providers=["CPUExecutionProvider"])

# Test single batch
x = np.random.randn(1, 3, 256, 128).astype(np.float32)
out = sess.run(None, {"input": x})[0]
print(f"Single: {out.shape}, norm: {np.linalg.norm(out):.4f}")  # should be ~1.0

# Test variable batch (verifies dynamic_batch worked)
x = np.random.randn(8, 3, 256, 128).astype(np.float32)
out = sess.run(None, {"input": x})[0]
print(f"Batch=8: {out.shape}, norms: {np.linalg.norm(out, axis=1)}")  # should all be ~1.0
