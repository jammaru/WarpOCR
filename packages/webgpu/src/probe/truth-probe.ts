export interface WebGpuProbeResult {
  readonly ok: boolean;
  readonly fp32Verified: boolean;
  readonly fp16Available: boolean;
  readonly subgroupsAvailable: boolean;
  readonly vendor: string;
  readonly architecture: string;
  readonly maxStorageBufferBindingSize: number;
  readonly probeMs: number;
  readonly reason?: string;
}

const PROBE_FP32_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> smem: array<f32, 16>;

@compute @workgroup_size(16, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let r = tid / 4u;
  let c = tid % 4u;
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    acc = fma(a[r * 4u + k], b[k * 4u + c], acc);
  }
  out[tid] = acc;
  smem[tid] = acc;
  workgroupBarrier();
  var s: u32 = 8u;
  while (s > 0u) {
    if (tid < s) { smem[tid] = smem[tid] + smem[tid + s]; }
    workgroupBarrier();
    s = s >> 1u;
  }
  if (tid == 0u) {
    out[16] = smem[0];
  }
}
`;

/**
 * <10ms known-answer WebGPU hardware truth probe.
 * Verifies real FP32 FMA matmul + workgroup barrier reduction on the actual GPU driver
 * so broken/corrupted drivers are caught immediately before any OCR runs.
 */
export async function probeWebGpuHardware(
  adapter: GPUAdapter,
  device: GPUDevice,
): Promise<WebGpuProbeResult> {
  const t0 = performance.now();
  const info = adapter.info;
  const vendor = info.vendor ?? 'unknown';
  const architecture = info.architecture ?? 'unknown';
  const fp16Available = adapter.features.has('shader-f16');
  const subgroupsAvailable = adapter.features.has('subgroups');
  const maxStorageBufferBindingSize = device.limits.maxStorageBufferBindingSize;

  // Known 4x4 matrices A * B
  const aData = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
  const bData = new Float32Array([1, 0, 2, -1, 0, 1, -1, 2, 2, -1, 1, 0, -1, 2, 0, 1]);
  // Expected C = A * B and sum(C)
  const expected = new Float32Array(17);
  let totalSum = 0;
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      let s = 0;
      for (let k = 0; k < 4; k += 1) s += aData[r * 4 + k]! * bData[k * 4 + c]!;
      expected[r * 4 + c] = s;
      totalSum += s;
    }
  }
  expected[16] = totalSum;

  const aBuf = device.createBuffer({
    size: aData.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const bBuf = device.createBuffer({
    size: bData.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const outBuf = device.createBuffer({
    size: expected.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readBuf = device.createBuffer({
    size: expected.byteLength,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });

  try {
    device.queue.writeBuffer(aBuf, 0, aData);
    device.queue.writeBuffer(bBuf, 0, bData);

    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({ code: PROBE_FP32_WGSL }),
        entryPoint: 'main',
      },
    });
    const bg = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: aBuf } },
        { binding: 1, resource: { buffer: bBuf } },
        { binding: 2, resource: { buffer: outBuf } },
      ],
    });

    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1, 1, 1);
    pass.end();
    enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, expected.byteLength);
    device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    let maxErr = 0;
    for (let i = 0; i < expected.length; i += 1) {
      const err = Math.abs(actual[i]! - expected[i]!);
      if (!Number.isFinite(err) || err > maxErr) maxErr = err;
    }

    const fp32Verified = Number.isFinite(maxErr) && maxErr < 1e-4;
    const probeMs = Number((performance.now() - t0).toFixed(2));
    return {
      ok: fp32Verified,
      fp32Verified,
      fp16Available,
      subgroupsAvailable,
      vendor,
      architecture,
      maxStorageBufferBindingSize,
      probeMs,
      ...(fp32Verified ? {} : { reason: `FP32 probe error ${String(maxErr)} exceeded 1e-4` }),
    };
  } catch (err) {
    return {
      ok: false,
      fp32Verified: false,
      fp16Available,
      subgroupsAvailable,
      vendor,
      architecture,
      maxStorageBufferBindingSize,
      probeMs: Number((performance.now() - t0).toFixed(2)),
      reason: err instanceof Error ? err.message : String(err),
    };
  } finally {
    aBuf.destroy();
    bBuf.destroy();
    outBuf.destroy();
    readBuf.destroy();
  }
}
