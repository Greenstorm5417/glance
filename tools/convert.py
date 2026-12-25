#!/usr/bin/env python3
"""Convert the YuNet and SFace ONNX files to the .flm layout read by src/nn.rs.

- BatchNorm is folded into the preceding convolution.
- Pointwise and dense weights become int8, one scale per output channel, packed in
  panels of 16 outputs so the kernel can read them in order straight from the file.
- Both networks see grey input, so the first convolution is summed over R, G and B.
- YuNet's four heads (cls, obj, box, landmarks: 1+1+4+10) become one 16-channel head.
"""

import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper

CONV1, DW, PW, POOL = range(4)
NONE, RELU, PRELU = range(3)


def pad16(a, axis=0):
    n = -a.shape[axis] % 16
    return np.pad(a, [(0, n if i == axis else 0) for i in range(a.ndim)])


class Net:
    def __init__(self, path):
        g = onnx.load(path).graph
        self.nodes = list(g.node)
        self.w = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        self.uses = {}
        for n in self.nodes:
            for i in n.input:
                self.uses.setdefault(i, []).append(n)

    def conv(self, n):
        """Return (weight, bias, stride, post, prelu) with BN and activation folded in."""
        a = {x.name: x for x in n.attribute}
        w = self.w[n.input[1]].astype(np.float64)
        b = self.w[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(w.shape[0])
        k = w.shape[2]
        assert list(a["pads"].ints) == [k // 2] * 4 and set(a["dilations"].ints) == {1}
        post, slope = NONE, None
        out = n.output[0]
        nxt = self.uses.get(out, [])
        if len(nxt) == 1 and nxt[0].op_type == "BatchNormalization":
            w, b = self.fold(nxt[0], w, b)
            nxt = self.uses.get(nxt[0].output[0], [])
        if len(nxt) == 1 and nxt[0].op_type == "Relu":
            post = RELU
        elif len(nxt) == 1 and nxt[0].op_type == "PRelu":
            post, slope = PRELU, self.w[nxt[0].input[1]].reshape(-1)
        return w, b, a["strides"].ints[0], post, slope

    def bn(self, n):
        eps = next(x.f for x in n.attribute if x.name == "epsilon")
        s, o, m, v = (self.w[i].astype(np.float64) for i in n.input[1:5])
        g = s / np.sqrt(v + eps)
        return g, o - m * g

    def fold(self, n, w, b):
        g, o = self.bn(n)
        return w * g.reshape((-1,) + (1,) * (w.ndim - 1)), b * g + o


class Writer:
    def __init__(self):
        self.recs, self.blob = [], bytearray()

    def put(self, a, align=64):
        self.blob += bytes(-len(self.blob) % align)
        off = len(self.blob)
        self.blob += a.tobytes()
        return off

    def layer(self, kind, cin, cout, stride=1, post=NONE, w=None, b=None, slope=None):
        ow = ob = os_ = op = 0
        if kind == PW:  # w: [cout, cin]
            scale = np.abs(w).max(1) / 127
            scale[scale == 0] = 1
            q = pad16(np.rint(w / scale[:, None]).astype(np.int8))
            q = pad16(q, 1)
            q = q.reshape(-1, 16, q.shape[1]).transpose(0, 2, 1)  # [panel, cin, 16]
            ow = self.put(np.ascontiguousarray(q), 4096)
            os_ = self.put(pad16(scale).astype("<f4"))
        elif kind in (DW, CONV1):  # w: [cout, 9]
            ow = self.put(np.ascontiguousarray(pad16(w).T).astype("<f4"))
        if b is not None:
            ob = self.put(pad16(b).astype("<f4"))
        if slope is not None:
            op = self.put(pad16(slope).astype("<f4"))
        self.recs.append((kind, cin, cout, stride, post, ow, os_, ob, op))

    def add(self, net, n, first=False):
        w, b, s, post, slope = net.conv(n)
        if first:
            self.layer(CONV1, 1, w.shape[0], s, post, w.sum(1).reshape(-1, 9), b, slope)
        elif w.shape[2] == 1:
            self.layer(PW, w.shape[1], w.shape[0], s, post, w[:, :, 0, 0], b, slope)
        else:
            assert w.shape[1] == 1
            self.layer(DW, w.shape[0], w.shape[0], s, post, w.reshape(-1, 9), b, slope)

    def save(self, path):
        head = b"FLM1" + struct.pack("<I", len(self.recs))
        head += b"".join(struct.pack("<9I", *r) for r in self.recs)
        head += bytes(4096 - len(head))
        with open(path, "wb") as f:
            f.write(head + self.blob)
        print(path, len(self.recs), "layers", len(head) + len(self.blob), "bytes")


def yunet(src, dst):
    net, out = Net(src), Writer()
    convs = [n for n in net.nodes if n.op_type in ("Conv", "MaxPool")]
    trunk = convs[: len(convs) - 24]
    for i, n in enumerate(trunk):
        if n.op_type == "MaxPool":
            c = out.recs[-1][2]
            out.layer(POOL, c, c, 2)
        else:
            out.add(net, n, first=i == 0)
    # Follow each output name back to its (pointwise, depthwise) pair.
    made = {o: n for n in net.nodes for o in n.output}
    for lvl in (8, 16, 32):
        pws, dws = [], []
        for name in ("cls", "obj", "bbox", "kps"):
            n = made[f"{name}_{lvl}"]
            while n.op_type != "Conv":
                n = made[n.input[0]]
            dws.append(net.conv(n))
            pws.append(net.conv(made[n.input[0]]))

        def cat(xs, j):
            return np.concatenate([x[j] for x in xs])

        out.layer(PW, 64, 16, 1, NONE, cat(pws, 0)[:, :, 0, 0], cat(pws, 1))
        out.layer(DW, 16, 16, 1, NONE, cat(dws, 0).reshape(-1, 9), cat(dws, 1))
    out.save(dst)


def sface(src, dst):
    net, out = Net(src), Writer()
    convs = [n for n in net.nodes if n.op_type == "Conv"]
    # Fold (x - 127.5) / 128 into the first convolution.
    w, b, s, post, slope = net.conv(convs[0])
    # The subtraction also applies at the zero-padded border, which the bias cannot
    # express, so the engine feeds normalised pixels and pads with zeros instead.
    out.layer(CONV1, 1, w.shape[0], s, post, w.sum(1).reshape(-1, 9), b, slope)
    for n in convs[1:]:
        out.add(net, n)
    gemm = next(n for n in net.nodes if n.op_type == "Gemm")
    bns = [n for n in net.nodes if n.op_type == "BatchNormalization"]
    g1, o1 = net.bn(bns[-2])  # bn1, over the 1024 channels before the dense layer
    w = net.w[gemm.input[1]].astype(np.float64).reshape(128, 1024, 49)
    b = net.w[gemm.input[2]].astype(np.float64) + (w.sum(2) * o1).sum(1)
    w = (w * g1[None, :, None]).transpose(0, 2, 1).reshape(128, -1)  # CHW -> HWC
    w, b = net.fold(bns[-1], w, b)
    out.layer(PW, w.shape[1], 128, 1, NONE, w, b)
    out.save(dst)


if __name__ == "__main__":
    {"yunet": yunet, "sface": sface}[sys.argv[1]](sys.argv[2], sys.argv[3])
