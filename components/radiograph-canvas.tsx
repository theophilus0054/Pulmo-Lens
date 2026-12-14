"use client";

import type { Detection } from "@/lib/types";

interface RadiographCanvasProps {
  imageUrl: string;
  imageAlt: string;
  naturalWidth: number;
  naturalHeight: number;
  detections: Detection[];
  showMasks: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  hideAllOverlays: boolean;
  maskOpacity: number;
  selectedId: number | null;
  onSelectId: (id: number | null) => void;
}

export function RadiographCanvas({
  imageUrl,
  imageAlt,
  naturalWidth,
  naturalHeight,
  detections,
  showMasks,
  showBoxes,
  showLabels,
  hideAllOverlays,
  maskOpacity,
  selectedId,
  onSelectId,
}: RadiographCanvasProps) {
  const vw = naturalWidth || 640;
  const vh = naturalHeight || 640;
  const strokeScale = Math.max(1.5, Math.min(vw, vh) / 280);
  const fontSize = Math.max(11, Math.min(vw, vh) / 42);

  return (
    <div
      className="relative flex min-h-[420px] max-h-[640px] w-full items-center justify-center overflow-hidden rounded-lg border bg-neutral-950 p-2"
      onClick={() => onSelectId(null)}
    >
      <div className="relative inline-flex max-h-[620px] max-w-full items-center justify-center">
        <img
          src={imageUrl}
          alt={imageAlt}
          className="block max-h-[620px] max-w-full rounded object-contain select-none"
          draggable={false}
        />

        {!hideAllOverlays && detections.length > 0 && (
          <svg
            viewBox={`0 0 ${vw} ${vh}`}
            preserveAspectRatio="xMidYMid meet"
            className="pointer-events-none absolute inset-0 h-full w-full"
            aria-label="Segmentation overlay"
          >
            {detections.map((det) => {
              const isSelected = selectedId === det.id;
              const isDimmed = selectedId !== null && !isSelected;
              const strokeColor = isSelected ? "#ef4444" : "#f59e0b";
              const effectiveOpacity = isDimmed ? maskOpacity * 0.25 : maskOpacity;
              const effectiveStrokeOpacity = isDimmed ? 0.35 : 0.95;

              const [x1n, y1n, x2n, y2n] = det.bbox_norm;
              const bx = x1n * vw;
              const by = y1n * vh;
              const bw = Math.max(0, (x2n - x1n) * vw);
              const bh = Math.max(0, (y2n - y1n) * vh);

              const maskHref = isSelected
                ? det.selected_mask_data_url ?? det.mask_data_url
                : det.mask_data_url;

              const labelText = `#${det.id} · ${(det.confidence * 100).toFixed(0)}%`;
              const labelPaddingX = fontSize * 0.5;
              const labelWidth =
                labelText.length * fontSize * 0.62 + labelPaddingX * 2;
              const labelHeight = fontSize * 1.45;
              const labelY = Math.max(0, by - labelHeight - strokeScale);

              return (
                <g
                  key={det.id}
                  className="pointer-events-auto cursor-pointer"
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectId(isSelected ? null : det.id);
                  }}
                >
                  {showMasks && maskHref && (
                    <image
                      href={maskHref}
                      x={0}
                      y={0}
                      width={vw}
                      height={vh}
                      preserveAspectRatio="none"
                      opacity={Math.min(1, effectiveOpacity * 1.6)}
                    />
                  )}

                  {showBoxes && (
                    <rect
                      x={bx}
                      y={by}
                      width={bw}
                      height={bh}
                      fill="transparent"
                      stroke={strokeColor}
                      strokeOpacity={effectiveStrokeOpacity}
                      strokeWidth={isSelected ? strokeScale * 1.4 : strokeScale}
                      strokeDasharray={
                        showMasks ? `${strokeScale * 3} ${strokeScale * 2}` : undefined
                      }
                    />
                  )}

                  {showLabels && (
                    <g opacity={isDimmed ? 0.45 : 1}>
                      <rect
                        x={bx}
                        y={labelY}
                        width={labelWidth}
                        height={labelHeight}
                        rx={strokeScale * 1.5}
                        fill="#171717"
                        fillOpacity={0.88}
                        stroke={strokeColor}
                        strokeWidth={strokeScale * 0.65}
                      />
                      <text
                        x={bx + labelPaddingX}
                        y={labelY + fontSize * 1.05}
                        fill="#fafafa"
                        fontSize={fontSize}
                        fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                        fontWeight={600}
                      >
                        {labelText}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </svg>
        )}
      </div>
    </div>
  );
}

function loadBitmap(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not load image for export."));
    img.src = src;
  });
}

export async function exportAnnotatedPng(params: {
  imageUrl: string;
  filename: string;
  detections: Detection[];
  showMasks: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  maskOpacity: number;
}): Promise<void> {
  const img = await loadBitmap(params.imageUrl);
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.drawImage(img, 0, 0);

  const vw = canvas.width;
  const vh = canvas.height;
  const strokeWidth = Math.max(2, Math.min(vw, vh) / 260);
  const fontSize = Math.max(12, Math.round(Math.min(vw, vh) / 40));

  for (const det of params.detections) {
    const [x1n, y1n, x2n, y2n] = det.bbox_norm;
    const bx = x1n * vw;
    const by = y1n * vh;
    const bw = (x2n - x1n) * vw;
    const bh = (y2n - y1n) * vh;

    if (params.showMasks && det.mask_data_url) {
      const maskImg = await loadBitmap(det.mask_data_url);
      ctx.save();
      ctx.globalAlpha = Math.min(1, params.maskOpacity * 1.6);
      ctx.drawImage(maskImg, 0, 0, vw, vh);
      ctx.restore();
    }

    if (params.showBoxes) {
      ctx.save();
      ctx.lineWidth = strokeWidth;
      ctx.strokeStyle = "#f59e0b";
      if (params.showMasks) ctx.setLineDash([strokeWidth * 3, strokeWidth * 2]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.restore();
    }

    if (params.showLabels) {
      const text = `#${det.id} ${(det.confidence * 100).toFixed(0)}%`;
      ctx.font = `600 ${fontSize}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      const padX = Math.round(fontSize * 0.45);
      const metrics = ctx.measureText(text);
      const boxW = metrics.width + padX * 2;
      const boxH = Math.round(fontSize * 1.45);
      const boxY = Math.max(0, by - boxH - strokeWidth);

      ctx.fillStyle = "rgba(23, 23, 23, 0.88)";
      ctx.fillRect(bx, boxY, boxW, boxH);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = Math.max(1, strokeWidth * 0.6);
      ctx.strokeRect(bx, boxY, boxW, boxH);
      ctx.fillStyle = "#fafafa";
      ctx.fillText(text, bx + padX, boxY + Math.round(fontSize * 1.05));
    }
  }

  const baseName = params.filename.replace(/\.[^.]+$/, "");
  const link = document.createElement("a");
  link.download = `${baseName}_segmented.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
}
