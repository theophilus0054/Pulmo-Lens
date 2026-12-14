import type * as OrtTypes from "onnxruntime-web/wasm";
import type { Detection, ModelStatus, PredictionResponse } from "./types";

export const DEFAULT_MODEL_URL = "/models/best.onnx";
const DEFAULT_INPUT_SIZE = 640;

interface Candidate {
  classId: number;
  confidence: number;
  boxOrig: [number, number, number, number];
  boxLetterbox: [number, number, number, number];
  maskCoeffs: Float32Array;
}

interface LetterboxResult {
  tensor: Float32Array;
  luminance: Float32Array;
  scale: number;
  padX: number;
  padY: number;
  newW: number;
  newH: number;
}

let ortModule: typeof OrtTypes | null = null;
let activeSession: OrtTypes.InferenceSession | null = null;
let activeStatus: ModelStatus = {
  loaded: false,
  source: null,
  modelName: "best.onnx",
  sizeMb: null,
  provider: "WASM",
  inputSize: DEFAULT_INPUT_SIZE,
  error: null,
};

async function getOrt(): Promise<typeof OrtTypes> {
  if (!ortModule) {
    ortModule = await import("onnxruntime-web/wasm");
    ortModule.env.wasm.wasmPaths = "/ort/";
    ortModule.env.wasm.numThreads = 1;
  }
  return ortModule;
}

export function getModelStatus(): ModelStatus {
  return { ...activeStatus };
}

export async function loadModelFromBuffer(
  buffer: ArrayBuffer,
  meta: { name: string; source: "bundled" | "uploaded" }
): Promise<ModelStatus> {
  try {
    const ort = await getOrt();
    if (activeSession) {
      await activeSession.release();
      activeSession = null;
    }

    const bytes = new Uint8Array(buffer);
    const session = await ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });

    activeSession = session;
    activeStatus = {
      loaded: true,
      source: meta.source,
      modelName: meta.name,
      sizeMb: Number((bytes.byteLength / (1024 * 1024)).toFixed(2)),
      provider: "WASM",
      inputSize: DEFAULT_INPUT_SIZE,
      error: null,
    };
    return getModelStatus();
  } catch (err) {
    activeSession = null;
    activeStatus = {
      loaded: false,
      source: null,
      modelName: meta.name,
      sizeMb: null,
      provider: "WASM",
      inputSize: DEFAULT_INPUT_SIZE,
      error: err instanceof Error ? err.message : "Failed to initialize ONNX session.",
    };
    throw new Error(activeStatus.error ?? "Failed to initialize ONNX session.");
  }
}

export async function loadBundledModel(url = DEFAULT_MODEL_URL): Promise<ModelStatus> {
  try {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) {
      activeStatus = {
        loaded: false,
        source: null,
        modelName: "best.onnx",
        sizeMb: null,
        provider: "WASM",
        inputSize: DEFAULT_INPUT_SIZE,
        error: "No model found at public/models/best.onnx.",
      };
      return getModelStatus();
    }

    const buffer = await response.arrayBuffer();
    if (buffer.byteLength < 1024) {
      activeStatus = {
        loaded: false,
        source: null,
        modelName: "best.onnx",
        sizeMb: null,
        provider: "WASM",
        inputSize: DEFAULT_INPUT_SIZE,
        error: "File at public/models/best.onnx is not a valid ONNX model.",
      };
      return getModelStatus();
    }

    return await loadModelFromBuffer(buffer, {
      name: url.split("/").pop() || "best.onnx",
      source: "bundled",
    });
  } catch (err) {
    activeStatus = {
      loaded: false,
      source: null,
      modelName: "best.onnx",
      sizeMb: null,
      provider: "WASM",
      inputSize: DEFAULT_INPUT_SIZE,
      error: err instanceof Error ? err.message : "Unable to load bundled ONNX model.",
    };
    return getModelStatus();
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function classifyAnatomicalZone(cxNorm: number, cyNorm: number): string {
  const side =
    cxNorm < 0.44
      ? "Right lung field"
      : cxNorm > 0.56
        ? "Left lung field"
        : "Central / mediastinal region";
  const level =
    cyNorm < 0.36 ? "upper zone" : cyNorm < 0.66 ? "mid zone" : "lower zone";
  return `${side} (${level})`;
}

function preprocessImage(img: HTMLImageElement, imgSize: number): LetterboxResult {
  const origW = img.naturalWidth;
  const origH = img.naturalHeight;
  const scale = Math.min(imgSize / origW, imgSize / origH);
  const newW = Math.round(origW * scale);
  const newH = Math.round(origH * scale);
  const padX = Math.floor((imgSize - newW) / 2);
  const padY = Math.floor((imgSize - newH) / 2);

  const canvas = document.createElement("canvas");
  canvas.width = imgSize;
  canvas.height = imgSize;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas 2D context is unavailable.");
  }

  ctx.fillStyle = "rgb(114, 114, 114)";
  ctx.fillRect(0, 0, imgSize, imgSize);
  ctx.drawImage(img, padX, padY, newW, newH);

  const pixels = ctx.getImageData(0, 0, imgSize, imgSize).data;
  const planeSize = imgSize * imgSize;
  const tensor = new Float32Array(3 * planeSize);
  const luminance = new Float32Array(planeSize);

  for (let i = 0; i < planeSize; i++) {
    const p = i * 4;
    const r = pixels[p];
    const g = pixels[p + 1];
    const b = pixels[p + 2];
    tensor[i] = r / 255;
    tensor[planeSize + i] = g / 255;
    tensor[2 * planeSize + i] = b / 255;
    luminance[i] = 0.299 * r + 0.587 * g + 0.114 * b;
  }

  return { tensor, luminance, scale, padX, padY, newW, newH };
}

function downsampleLuminance(
  luminance: Float32Array,
  imgSize: number,
  mw: number,
  mh: number
): Float32Array {
  const out = new Float32Array(mw * mh);
  const scaleX = imgSize / mw;
  const scaleY = imgSize / mh;

  for (let y = 0; y < mh; y++) {
    const sy = Math.min(imgSize - 1, Math.floor((y + 0.5) * scaleY));
    for (let x = 0; x < mw; x++) {
      const sx = Math.min(imgSize - 1, Math.floor((x + 0.5) * scaleX));
      out[y * mw + x] = luminance[sy * imgSize + sx];
    }
  }

  return out;
}

function computeIoU(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;

  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function nonMaxSuppression(candidates: Candidate[], iouThreshold: number): Candidate[] {
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence);
  const kept: Candidate[] = [];

  for (const cand of sorted) {
    let suppressed = false;
    for (const prev of kept) {
      if (prev.classId === cand.classId && computeIoU(prev.boxOrig, cand.boxOrig) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(cand);
    }
  }

  return kept;
}

function renderMaskPng(
  binaryMask: Uint8Array,
  mh: number,
  mw: number,
  cropX: number,
  cropY: number,
  cropW: number,
  cropH: number,
  rgb: [number, number, number]
): string {
  const canvas = document.createElement("canvas");
  canvas.width = cropW;
  canvas.height = cropH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  const imgData = ctx.createImageData(cropW, cropH);
  const out = imgData.data;

  for (let dy = 0; dy < cropH; dy++) {
    const sy = cropY + dy;
    if (sy < 0 || sy >= mh) continue;
    for (let dx = 0; dx < cropW; dx++) {
      const sx = cropX + dx;
      if (sx < 0 || sx >= mw) continue;
      const idx = sy * mw + sx;
      if (binaryMask[idx] === 0) continue;

      const isEdge =
        sx === 0 ||
        sy === 0 ||
        sx === mw - 1 ||
        sy === mh - 1 ||
        binaryMask[idx - 1] === 0 ||
        binaryMask[idx + 1] === 0 ||
        binaryMask[idx - mw] === 0 ||
        binaryMask[idx + mw] === 0;

      const p = (dy * cropW + dx) * 4;
      out[p] = rgb[0];
      out[p + 1] = rgb[1];
      out[p + 2] = rgb[2];
      out[p + 3] = isEdge ? 245 : 175;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL("image/png");
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode radiograph image."));
    img.src = src;
  });
}

export async function runOnnxPrediction(params: {
  imageUrl: string;
  filename: string;
  conf: number;
  iou: number;
  imgsz?: number;
}): Promise<PredictionResponse> {
  if (!activeSession) {
    throw new Error("ONNX model is not loaded. Load best.onnx first.");
  }

  const ort = await getOrt();
  const imgSize = params.imgsz ?? activeStatus.inputSize;
  const img = await loadImageElement(params.imageUrl);
  const origW = img.naturalWidth;
  const origH = img.naturalHeight;

  const started = performance.now();
  const { tensor, luminance, scale, padX, padY, newW, newH } = preprocessImage(
    img,
    imgSize
  );
  const inputName = activeSession.inputNames[0];
  const inputTensor = new ort.Tensor("float32", tensor, [1, 3, imgSize, imgSize]);
  const outputs = await activeSession.run({ [inputName]: inputTensor });
  const elapsedMs = Number((performance.now() - started).toFixed(1));

  const outputNames = activeSession.outputNames;
  const detTensor = outputs[outputNames[0]];
  const protoTensor = outputNames.length > 1 ? outputs[outputNames[1]] : null;

  const detData = detTensor.data as Float32Array;
  const detDims = detTensor.dims;
  const protoData = protoTensor ? (protoTensor.data as Float32Array) : null;
  const protoDims = protoTensor ? protoTensor.dims : null;

  const numMasks = protoDims ? Number(protoDims[1]) : 0;
  const mh = protoDims ? Number(protoDims[2]) : 0;
  const mw = protoDims ? Number(protoDims[3]) : 0;

  const dim1 = Number(detDims[1]);
  const dim2 = Number(detDims[2]);
  const transposed = dim1 > dim2;
  const numChannels = transposed ? dim2 : dim1;
  const numAnchors = transposed ? dim1 : dim2;
  const numClasses = Math.max(1, numChannels - 4 - numMasks);

  const readDet = (channel: number, anchor: number): number =>
    transposed
      ? detData[anchor * numChannels + channel]
      : detData[channel * numAnchors + anchor];

  const candidates: Candidate[] = [];
  let maxRawScore = 0;

  for (let i = 0; i < numAnchors; i++) {
    let bestClass = 0;
    let bestScore = -Infinity;

    for (let c = 0; c < numClasses; c++) {
      const score = readDet(4 + c, i);
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    if (bestScore > maxRawScore) {
      maxRawScore = bestScore;
    }

    if (bestScore < params.conf) continue;

    const cx = readDet(0, i);
    const cy = readDet(1, i);
    const bw = readDet(2, i);
    const bh = readDet(3, i);

    const lx1 = clamp(cx - bw / 2, 0, imgSize);
    const ly1 = clamp(cy - bh / 2, 0, imgSize);
    const lx2 = clamp(cx + bw / 2, 0, imgSize);
    const ly2 = clamp(cy + bh / 2, 0, imgSize);

    const ox1 = clamp((lx1 - padX) / scale, 0, origW);
    const oy1 = clamp((ly1 - padY) / scale, 0, origH);
    const ox2 = clamp((lx2 - padX) / scale, 0, origW);
    const oy2 = clamp((ly2 - padY) / scale, 0, origH);

    if (ox2 - ox1 < 1 || oy2 - oy1 < 1) continue;

    const coeffs = new Float32Array(numMasks);
    for (let m = 0; m < numMasks; m++) {
      coeffs[m] = readDet(4 + numClasses + m, i);
    }

    candidates.push({
      classId: bestClass,
      confidence: bestScore,
      boxOrig: [ox1, oy1, ox2, oy2],
      boxLetterbox: [lx1, ly1, lx2, ly2],
      maskCoeffs: coeffs,
    });
  }

  const kept = nonMaxSuppression(candidates, params.iou);
  const suppressedByNms = Math.max(0, candidates.length - kept.length);

  const cropX = Math.floor((padX / imgSize) * mw);
  const cropY = Math.floor((padY / imgSize) * mh);
  const cropW = Math.max(1, Math.round((newW / imgSize) * mw));
  const cropH = Math.max(1, Math.round((newH / imgSize) * mh));
  const totalValidPixels = cropW * cropH;
  const unionMask = protoData && mh > 0 && mw > 0 ? new Uint8Array(mh * mw) : null;
  const lumSmall =
    mh > 0 && mw > 0 ? downsampleLuminance(luminance, imgSize, mw, mh) : null;

  let validLumSum = 0;
  if (lumSmall) {
    for (let y = cropY; y < cropY + cropH; y++) {
      if (y < 0 || y >= mh) continue;
      for (let x = cropX; x < cropX + cropW; x++) {
        if (x < 0 || x >= mw) continue;
        validLumSum += lumSmall[y * mw + x];
      }
    }
  }

  const detections: Detection[] = kept.map((cand, index) => {
    const [ox1, oy1, ox2, oy2] = cand.boxOrig;
    const bboxNorm: [number, number, number, number] = [
      Number((ox1 / origW).toFixed(4)),
      Number((oy1 / origH).toFixed(4)),
      Number((ox2 / origW).toFixed(4)),
      Number((oy2 / origH).toFixed(4)),
    ];
    const cxNorm = Number(((bboxNorm[0] + bboxNorm[2]) / 2).toFixed(4));
    const cyNorm = Number(((bboxNorm[1] + bboxNorm[3]) / 2).toFixed(4));

    let areaRatioPct = Number(
      ((bboxNorm[2] - bboxNorm[0]) * (bboxNorm[3] - bboxNorm[1]) * 100).toFixed(2)
    );
    let maskFillRatioPct = 100;
    let maskMeanIntensity = 0;
    let backgroundMeanIntensity = 0;
    let maskDataUrl: string | null = null;
    let selectedMaskDataUrl: string | null = null;

    if (protoData && mh > 0 && mw > 0 && numMasks > 0) {
      const [lx1, ly1, lx2, ly2] = cand.boxLetterbox;
      const bx1 = clamp(Math.floor((lx1 / imgSize) * mw), 0, mw);
      const by1 = clamp(Math.floor((ly1 / imgSize) * mh), 0, mh);
      const bx2 = clamp(Math.ceil((lx2 / imgSize) * mw), 0, mw);
      const by2 = clamp(Math.ceil((ly2 / imgSize) * mh), 0, mh);

      const binaryMask = new Uint8Array(mh * mw);
      const protoPlane = mh * mw;
      const boxAreaPixels = Math.max(1, (bx2 - bx1) * (by2 - by1));
      let activeBoxPixels = 0;
      let activeValidPixels = 0;
      let maskLumSum = 0;

      for (let y = by1; y < by2; y++) {
        for (let x = bx1; x < bx2; x++) {
          const offset = y * mw + x;
          let sum = 0;
          for (let k = 0; k < numMasks; k++) {
            sum += cand.maskCoeffs[k] * protoData[k * protoPlane + offset];
          }
          if (sigmoid(sum) > 0.5) {
            binaryMask[offset] = 1;
            activeBoxPixels++;
            if (unionMask) unionMask[offset] = 1;
            if (
              x >= cropX &&
              x < cropX + cropW &&
              y >= cropY &&
              y < cropY + cropH
            ) {
              activeValidPixels++;
              if (lumSmall) {
                maskLumSum += lumSmall[offset];
              }
            }
          }
        }
      }

      areaRatioPct = Number(((activeValidPixels / totalValidPixels) * 100).toFixed(2));
      maskFillRatioPct = Number(
        Math.min(100, (activeBoxPixels / boxAreaPixels) * 100).toFixed(1)
      );

      if (lumSmall && activeValidPixels > 0) {
        maskMeanIntensity = Number((maskLumSum / activeValidPixels).toFixed(1));
        const bgPixels = Math.max(1, totalValidPixels - activeValidPixels);
        backgroundMeanIntensity = Number(
          ((validLumSum - maskLumSum) / bgPixels).toFixed(1)
        );
      }

      maskDataUrl = renderMaskPng(
        binaryMask,
        mh,
        mw,
        cropX,
        cropY,
        cropW,
        cropH,
        [245, 158, 11]
      );
      selectedMaskDataUrl = renderMaskPng(
        binaryMask,
        mh,
        mw,
        cropX,
        cropY,
        cropW,
        cropH,
        [239, 68, 68]
      );
    }

    return {
      id: index + 1,
      class_id: cand.classId,
      label: cand.classId === 0 ? "Pneumonia Opacity" : `Class ${cand.classId}`,
      confidence: Number(cand.confidence.toFixed(4)),
      bbox_xyxy: [
        Number(ox1.toFixed(1)),
        Number(oy1.toFixed(1)),
        Number(ox2.toFixed(1)),
        Number(oy2.toFixed(1)),
      ],
      bbox_norm: bboxNorm,
      centroid_norm: [cxNorm, cyNorm],
      anatomical_zone: classifyAnatomicalZone(cxNorm, cyNorm),
      area_ratio_pct: areaRatioPct,
      mask_fill_ratio_pct: maskFillRatioPct,
      mask_mean_intensity: maskMeanIntensity,
      background_mean_intensity: backgroundMeanIntensity,
      intensity_delta: Number((maskMeanIntensity - backgroundMeanIntensity).toFixed(1)),
      mask_data_url: maskDataUrl,
      selected_mask_data_url: selectedMaskDataUrl,
    };
  });

  let totalCoveragePct = 0;
  if (unionMask && totalValidPixels > 0) {
    let unionPixels = 0;
    for (let y = cropY; y < cropY + cropH; y++) {
      if (y < 0 || y >= mh) continue;
      for (let x = cropX; x < cropX + cropW; x++) {
        if (x < 0 || x >= mw) continue;
        if (unionMask[y * mw + x] === 1) unionPixels++;
      }
    }
    totalCoveragePct = Number(((unionPixels / totalValidPixels) * 100).toFixed(2));
  } else {
    totalCoveragePct = Number(
      Math.min(
        100,
        detections.reduce((sum, d) => sum + d.area_ratio_pct, 0)
      ).toFixed(2)
    );
  }

  const confidences = detections.map((d) => d.confidence);

  return {
    filename: params.filename,
    image_width: origW,
    image_height: origH,
    inference_ms: elapsedMs,
    parameters: { conf: params.conf, iou: params.iou, imgsz: imgSize },
    pipeline: {
      letterbox_size: imgSize,
      scale: Number(scale.toFixed(4)),
      pad_x: padX,
      pad_y: padY,
      total_anchors: numAnchors,
      candidates_before_nms: candidates.length,
      suppressed_by_nms: suppressedByNms,
      max_raw_score: Number(maxRawScore.toFixed(4)),
      mask_prototypes: numMasks,
    },
    summary: {
      detection_count: detections.length,
      total_coverage_pct: Math.min(100, totalCoveragePct),
      max_confidence: confidences.length ? Number(Math.max(...confidences).toFixed(4)) : 0,
      mean_confidence: confidences.length
        ? Number(
            (confidences.reduce((a, b) => a + b, 0) / confidences.length).toFixed(4)
          )
        : 0,
    },
    detections,
  };
}
