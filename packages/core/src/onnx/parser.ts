/**
 * Zero-dependency ONNX Protobuf wire-format parser.
 * Supports ONNX ModelProto / GraphProto / NodeProto / AttributeProto / TensorProto.
 */

export const ONNX_DTYPE = {
  UNDEFINED: 0,
  FLOAT: 1,
  UINT8: 2,
  INT8: 3,
  UINT16: 4,
  INT16: 5,
  INT32: 6,
  INT64: 7,
  STRING: 8,
  BOOL: 9,
  FLOAT16: 10,
  DOUBLE: 11,
  UINT32: 12,
  UINT64: 13,
} as const;

export type OnnxDtype = (typeof ONNX_DTYPE)[keyof typeof ONNX_DTYPE];

export interface OnnxTensor {
  readonly name: string;
  readonly dataType: number;
  readonly dims: readonly number[];
  readonly data: Float32Array | Int32Array;
}

export type OnnxAttrValue = number | string | readonly number[] | readonly string[] | OnnxTensor;

export interface OnnxNode {
  readonly name: string;
  readonly opType: string;
  readonly inputs: readonly string[];
  readonly outputs: readonly string[];
  readonly attrs: Readonly<Record<string, OnnxAttrValue>>;
}

export interface OnnxValueInfo {
  readonly name: string;
  readonly dims: readonly (number | string)[];
}

export interface OnnxGraph {
  readonly name: string;
  readonly nodes: readonly OnnxNode[];
  readonly initializers: ReadonlyMap<string, OnnxTensor>;
  readonly inputs: readonly OnnxValueInfo[];
  readonly outputs: readonly OnnxValueInfo[];
}

export interface OnnxModel {
  readonly irVersion: number;
  readonly opsetVersions: readonly { readonly domain: string; readonly version: number }[];
  readonly graph: OnnxGraph;
}

const textDecoder = new TextDecoder('utf-8');

class ProtoReader {
  readonly bytes: Uint8Array;
  readonly view: DataView;
  pos: number;
  readonly end: number;

  constructor(bytes: Uint8Array, start = 0, end = bytes.byteLength) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.pos = start;
    this.end = end;
  }

  eof(): boolean {
    return this.pos >= this.end;
  }

  readVarint(): number {
    let result = 0;
    let shift = 0;
    while (this.pos < this.end) {
      const b = this.bytes[this.pos++]!;
      if (shift < 28) {
        result |= (b & 0x7f) << shift;
      } else {
        result += (b & 0x7f) * 2 ** shift;
      }
      if ((b & 0x80) === 0) return result;
      shift += 7;
    }
    throw new Error('Unexpected EOF reading varint');
  }

  readSignedVarint64(): number {
    let low = 0;
    let high = 0;
    let shift = 0;
    while (this.pos < this.end) {
      const b = this.bytes[this.pos++]!;
      if (shift < 28) {
        low |= (b & 0x7f) << shift;
      } else if (shift === 28) {
        low |= (b & 0x0f) << 28;
        high |= (b & 0x70) >> 4;
      } else {
        high |= (b & 0x7f) << (shift - 32);
      }
      if ((b & 0x80) === 0) {
        // Reinterpret 64-bit two's complement as JS number (safe for dims/axes/indices)
        const signedHigh = high | 0;
        const unsignedLow = low >>> 0;
        return signedHigh * 0x100000000 + unsignedLow;
      }
      shift += 7;
    }
    throw new Error('Unexpected EOF reading int64 varint');
  }

  readFloat32(): number {
    const v = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return v;
  }

  readFloat64(): number {
    const v = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return v;
  }

  readBytes(): Uint8Array {
    const len = this.readVarint();
    const start = this.pos;
    const end = start + len;
    if (end > this.end) throw new Error('Unexpected EOF reading length-delimited field');
    this.pos = end;
    return this.bytes.subarray(start, end);
  }

  readString(): string {
    return textDecoder.decode(this.readBytes());
  }

  subReader(): ProtoReader {
    const len = this.readVarint();
    const start = this.pos;
    const end = start + len;
    if (end > this.end) throw new Error('Unexpected EOF reading submessage');
    this.pos = end;
    return new ProtoReader(this.bytes, start, end);
  }

  skip(wireType: number): void {
    switch (wireType) {
      case 0:
        this.readVarint();
        break;
      case 1:
        this.pos += 8;
        break;
      case 2: {
        const len = this.readVarint();
        this.pos += len;
        break;
      }
      case 5:
        this.pos += 4;
        break;
      default:
        throw new Error(`Unsupported protobuf wire type: ${String(wireType)}`);
    }
  }
}

function decodeTensorData(
  dataType: number,
  rawData: Uint8Array | null,
  floatData: number[],
  int32Data: number[],
  int64Data: number[],
): Float32Array | Int32Array {
  if (dataType === ONNX_DTYPE.FLOAT) {
    if (rawData) {
      const copy = new Uint8Array(rawData.byteLength);
      copy.set(rawData);
      return new Float32Array(copy.buffer);
    }
    return new Float32Array(floatData);
  }
  if (dataType === ONNX_DTYPE.INT64) {
    if (rawData) {
      const view = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
      const count = rawData.byteLength / 8;
      const out = new Int32Array(count);
      for (let i = 0; i < count; i += 1) {
        const lo = view.getUint32(i * 8, true);
        const hi = view.getInt32(i * 8 + 4, true);
        out[i] = hi * 0x100000000 + lo;
      }
      return out;
    }
    return Int32Array.from(int64Data);
  }
  if (dataType === ONNX_DTYPE.INT32 || dataType === ONNX_DTYPE.BOOL) {
    if (rawData) {
      if (dataType === ONNX_DTYPE.BOOL) {
        const out = new Int32Array(rawData.byteLength);
        for (let i = 0; i < rawData.byteLength; i += 1) out[i] = rawData[i]!;
        return out;
      }
      const copy = new Uint8Array(rawData.byteLength);
      copy.set(rawData);
      return new Int32Array(copy.buffer);
    }
    return Int32Array.from(int32Data);
  }
  if (dataType === ONNX_DTYPE.DOUBLE && rawData) {
    const view = new DataView(rawData.buffer, rawData.byteOffset, rawData.byteLength);
    const count = rawData.byteLength / 8;
    const out = new Float32Array(count);
    for (let i = 0; i < count; i += 1) out[i] = view.getFloat64(i * 8, true);
    return out;
  }
  return new Float32Array(0);
}

function parseTensor(r: ProtoReader): OnnxTensor {
  const dims: number[] = [];
  let dataType = 0;
  let name = '';
  let rawData: Uint8Array | null = null;
  const floatData: number[] = [];
  const int32Data: number[] = [];
  const int64Data: number[] = [];

  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    switch (field) {
      case 1: // dims (repeated int64)
        if (wire === 2) {
          const sub = r.subReader();
          while (!sub.eof()) dims.push(sub.readSignedVarint64());
        } else {
          dims.push(r.readSignedVarint64());
        }
        break;
      case 2: // data_type
        dataType = r.readVarint();
        break;
      case 4: // float_data (repeated float)
        if (wire === 2) {
          const sub = r.subReader();
          while (!sub.eof()) floatData.push(sub.readFloat32());
        } else {
          floatData.push(r.readFloat32());
        }
        break;
      case 5: // int32_data
        if (wire === 2) {
          const sub = r.subReader();
          while (!sub.eof()) int32Data.push(sub.readSignedVarint64());
        } else {
          int32Data.push(r.readSignedVarint64());
        }
        break;
      case 7: // int64_data
        if (wire === 2) {
          const sub = r.subReader();
          while (!sub.eof()) int64Data.push(sub.readSignedVarint64());
        } else {
          int64Data.push(r.readSignedVarint64());
        }
        break;
      case 8: // name
        name = r.readString();
        break;
      case 9: // raw_data
        rawData = r.readBytes();
        break;
      default:
        r.skip(wire);
    }
  }

  return {
    name,
    dataType,
    dims,
    data: decodeTensorData(dataType, rawData, floatData, int32Data, int64Data),
  };
}

function parseAttribute(r: ProtoReader): { name: string; value: OnnxAttrValue } {
  let name = '';
  let attrType = 0;
  let f = 0;
  let i = 0;
  let s = '';
  let t: OnnxTensor | null = null;
  const floats: number[] = [];
  const ints: number[] = [];
  const strings: string[] = [];

  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    switch (field) {
      case 1:
        name = r.readString();
        break;
      case 2:
        f = r.readFloat32();
        break;
      case 3:
        i = r.readSignedVarint64();
        break;
      case 4:
        s = r.readString();
        break;
      case 5:
        t = parseTensor(r.subReader());
        break;
      case 7:
        if (wire === 2) {
          const sub = r.subReader();
          while (!sub.eof()) floats.push(sub.readFloat32());
        } else {
          floats.push(r.readFloat32());
        }
        break;
      case 8:
        if (wire === 2) {
          const sub = r.subReader();
          while (!sub.eof()) ints.push(sub.readSignedVarint64());
        } else {
          ints.push(r.readSignedVarint64());
        }
        break;
      case 9:
        strings.push(r.readString());
        break;
      case 20:
        attrType = r.readVarint();
        break;
      default:
        r.skip(wire);
    }
  }

  switch (attrType) {
    case 1:
      return { name, value: f };
    case 2:
      return { name, value: i };
    case 3:
      return { name, value: s };
    case 4:
      return { name, value: t ?? { name: '', dataType: 0, dims: [], data: new Float32Array(0) } };
    case 6:
      return { name, value: floats };
    case 7:
      return { name, value: ints };
    case 8:
      return { name, value: strings };
    default:
      if (ints.length > 0) return { name, value: ints };
      if (floats.length > 0) return { name, value: floats };
      if (strings.length > 0) return { name, value: strings };
      if (t) return { name, value: t };
      return { name, value: s || i || f };
  }
}

function parseNode(r: ProtoReader): OnnxNode {
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = '';
  let opType = '';
  const attrs: Record<string, OnnxAttrValue> = {};

  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    switch (field) {
      case 1:
        inputs.push(r.readString());
        break;
      case 2:
        outputs.push(r.readString());
        break;
      case 3:
        name = r.readString();
        break;
      case 4:
        opType = r.readString();
        break;
      case 5: {
        const attr = parseAttribute(r.subReader());
        attrs[attr.name] = attr.value;
        break;
      }
      default:
        r.skip(wire);
    }
  }

  return { name, opType, inputs, outputs, attrs };
}

function parseTensorShape(r: ProtoReader): (number | string)[] {
  const dims: (number | string)[] = [];
  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1 && wire === 2) {
      const dimR = r.subReader();
      let dimVal: number | string = '?';
      while (!dimR.eof()) {
        const dt = dimR.readVarint();
        const df = dt >>> 3;
        const dw = dt & 7;
        if (df === 1) dimVal = dimR.readSignedVarint64();
        else if (df === 2) dimVal = dimR.readString();
        else dimR.skip(dw);
      }
      dims.push(dimVal);
    } else {
      r.skip(wire);
    }
  }
  return dims;
}

function parseValueInfo(r: ProtoReader): OnnxValueInfo {
  let name = '';
  let dims: (number | string)[] = [];
  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    if (field === 1) {
      name = r.readString();
    } else if (field === 2 && wire === 2) {
      const typeR = r.subReader();
      while (!typeR.eof()) {
        const tt = typeR.readVarint();
        const tf = tt >>> 3;
        const tw = tt & 7;
        if (tf === 1 && tw === 2) {
          const tensorTypeR = typeR.subReader();
          while (!tensorTypeR.eof()) {
            const st = tensorTypeR.readVarint();
            const sf = st >>> 3;
            const sw = st & 7;
            if (sf === 2 && sw === 2) dims = parseTensorShape(tensorTypeR.subReader());
            else tensorTypeR.skip(sw);
          }
        } else {
          typeR.skip(tw);
        }
      }
    } else {
      r.skip(wire);
    }
  }
  return { name, dims };
}

function parseGraph(r: ProtoReader): OnnxGraph {
  const nodes: OnnxNode[] = [];
  let name = '';
  const initializers = new Map<string, OnnxTensor>();
  const inputs: OnnxValueInfo[] = [];
  const outputs: OnnxValueInfo[] = [];

  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    switch (field) {
      case 1:
        nodes.push(parseNode(r.subReader()));
        break;
      case 2:
        name = r.readString();
        break;
      case 5: {
        const tensor = parseTensor(r.subReader());
        initializers.set(tensor.name, tensor);
        break;
      }
      case 11:
        inputs.push(parseValueInfo(r.subReader()));
        break;
      case 12:
        outputs.push(parseValueInfo(r.subReader()));
        break;
      default:
        r.skip(wire);
    }
  }

  return { name, nodes, initializers, inputs, outputs };
}

export function parseOnnxModel(buffer: ArrayBuffer | Uint8Array): OnnxModel {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const r = new ProtoReader(bytes);
  let irVersion = 0;
  const opsetVersions: { domain: string; version: number }[] = [];
  let graph: OnnxGraph | null = null;

  while (!r.eof()) {
    const tag = r.readVarint();
    const field = tag >>> 3;
    const wire = tag & 7;
    switch (field) {
      case 1:
        irVersion = r.readVarint();
        break;
      case 7:
        graph = parseGraph(r.subReader());
        break;
      case 8: {
        const sub = r.subReader();
        let domain = '';
        let version = 0;
        while (!sub.eof()) {
          const st = sub.readVarint();
          const sf = st >>> 3;
          const sw = st & 7;
          if (sf === 1) domain = sub.readString();
          else if (sf === 2) version = sub.readVarint();
          else sub.skip(sw);
        }
        opsetVersions.push({ domain, version });
        break;
      }
      default:
        r.skip(wire);
    }
  }

  if (!graph) throw new Error('ONNX model does not contain a GraphProto');
  return { irVersion, opsetVersions, graph };
}
