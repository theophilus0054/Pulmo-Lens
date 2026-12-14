"use client";

import { Info, Layers, SlidersHorizontal, Target } from "lucide-react";

import type { Detection, PredictionResponse } from "@/lib/types";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

interface AnalysisCardProps {
  prediction: PredictionResponse | null;
  selectedId: number | null;
  onSelectId: (id: number | null) => void;
  showMasks: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  maskOpacity: number;
  conf: number;
  iou: number;
}

function getConfidenceBand(score: number): {
  label: string;
  variant: "default" | "secondary" | "outline";
  summary: string;
} {
  if (score >= 0.7) {
    return {
      label: "High Confidence",
      variant: "default",
      summary:
        "Strong class activation closely matching consolidated pneumonia opacity patterns learned during training.",
    };
  }
  if (score >= 0.45) {
    return {
      label: "Moderate Confidence",
      variant: "secondary",
      summary:
        "Clear localized opacity activation, though overlapping structures such as ribs or vascular markings should be checked visually.",
    };
  }
  return {
    label: "Low / Borderline",
    variant: "outline",
    summary:
      "Weak activation just above the active confidence threshold; subtle haziness or thoracic border density may have triggered the mask.",
  };
}

function describeIntensityContrast(det: Detection): string {
  if (det.intensity_delta >= 12) {
    return `mean luminance is ${det.mask_mean_intensity.toFixed(1)}/255 vs ${det.background_mean_intensity.toFixed(1)}/255 outside the mask (+${det.intensity_delta.toFixed(1)}), indicating brighter radiodensity consistent with lung consolidation or infiltrate`;
  }
  if (det.intensity_delta >= 0) {
    return `mean luminance is ${det.mask_mean_intensity.toFixed(1)}/255 vs ${det.background_mean_intensity.toFixed(1)}/255 outside the mask (+${det.intensity_delta.toFixed(1)}), reflecting a mild local density increase combined with convolutional texture cues`;
  }
  return `mean luminance is ${det.mask_mean_intensity.toFixed(1)}/255 vs ${det.background_mean_intensity.toFixed(1)}/255 outside the mask (${det.intensity_delta.toFixed(1)}), meaning detection was driven primarily by local texture and structural context rather than raw brightness alone`;
}

export function AnalysisCard({
  prediction,
  selectedId,
  onSelectId,
  showMasks,
  showBoxes,
  showLabels,
  maskOpacity,
  conf,
  iou,
}: AnalysisCardProps) {
  const activeDisplayLayers = [
    showMasks ? `Masks (${Math.round(maskOpacity * 100)}%)` : null,
    showBoxes ? "Boxes" : null,
    showLabels ? "Labels" : null,
  ].filter(Boolean) as string[];

  const focusedDetection =
    prediction && selectedId !== null
      ? prediction.detections.find((d) => d.id === selectedId) ?? null
      : prediction?.detections[0] ?? null;

  return (
    <Card>
      <CardHeader className="border-b">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Segmentation Explanation &amp; Feature Trace</CardTitle>
            <CardDescription>
              How the active parameters, preprocessing, and radiographic features
              produced the current output.
            </CardDescription>
          </div>
          {prediction && (
            <Badge variant="outline" className="font-mono">
              {prediction.summary.detection_count === 0
                ? "0 Regions"
                : `${prediction.summary.detection_count} Region${prediction.summary.detection_count > 1 ? "s" : ""} Analyzed`}
            </Badge>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-5">
        <div className="space-y-2.5">
          <div className="flex items-center gap-2 text-xs font-medium">
            <SlidersHorizontal className="size-3.5 text-muted-foreground" />
            <span>1. Selected Features &amp; Thresholds</span>
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-lg border bg-muted/25 p-3 text-xs">
              <p className="text-muted-foreground">Active Overlay Layers</p>
              <p className="mt-1 font-medium">
                {activeDisplayLayers.length > 0
                  ? activeDisplayLayers.join(" · ")
                  : "All overlays hidden"}
              </p>
            </div>
            <div className="rounded-lg border bg-muted/25 p-3 text-xs">
              <p className="text-muted-foreground">Detection Filter</p>
              <p className="mt-1 font-mono tabular-nums">
                Conf ≥ {(prediction?.parameters.conf ?? conf).toFixed(2)} · NMS IoU{" "}
                {(prediction?.parameters.iou ?? iou).toFixed(2)}
              </p>
            </div>
            <div className="rounded-lg border bg-muted/25 p-3 text-xs">
              <p className="text-muted-foreground">Input Letterbox</p>
              <p className="mt-1 font-mono tabular-nums">
                {prediction
                  ? `${prediction.image_width}×${prediction.image_height} → ${prediction.pipeline.letterbox_size}×${prediction.pipeline.letterbox_size} (pad ${prediction.pipeline.pad_x}, ${prediction.pipeline.pad_y})`
                  : "640×640 RGB (aspect-preserving pad)"}
              </p>
            </div>
          </div>
        </div>

        {!prediction ? (
          <Alert>
            <Info />
            <AlertTitle>Waiting for segmentation run</AlertTitle>
            <AlertDescription>
              Upload a chest radiograph and click Run Segmentation. This section will
              break down anchor filtering, NMS suppression, anatomical location, and
              pixel radiodensity for each detected region.
            </AlertDescription>
          </Alert>
        ) : (
          <>
            <Separator />

            <div className="space-y-2.5">
              <div className="flex items-center gap-2 text-xs font-medium">
                <Layers className="size-3.5 text-muted-foreground" />
                <span>2. YOLOv8n-seg Inference Pipeline</span>
              </div>

              <p className="text-sm leading-relaxed text-muted-foreground">
                The radiograph was rescaled by{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {(prediction.pipeline.scale * 100).toFixed(1)}%
                </span>{" "}
                and padded into a{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.pipeline.letterbox_size}×{prediction.pipeline.letterbox_size}
                </span>{" "}
                FP32 tensor so thoracic geometry is preserved without stretching. Across{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.pipeline.total_anchors.toLocaleString()}
                </span>{" "}
                spatial anchors,{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.pipeline.candidates_before_nms}
                </span>{" "}
                exceeded the{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.parameters.conf.toFixed(2)}
                </span>{" "}
                confidence threshold. Non-Maximum Suppression (IoU{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.parameters.iou.toFixed(2)}
                </span>
                ) merged{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.pipeline.suppressed_by_nms}
                </span>{" "}
                overlapping candidate
                {prediction.pipeline.suppressed_by_nms === 1 ? "" : "s"}, leaving{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.summary.detection_count}
                </span>{" "}
                final instance
                {prediction.summary.detection_count === 1 ? "" : "s"} whose pixel mask
                was reconstructed by combining{" "}
                <span className="font-mono text-foreground tabular-nums">
                  {prediction.pipeline.mask_prototypes}
                </span>{" "}
                learned prototype maps (
                <code className="font-mono text-xs text-foreground">
                  sigmoid &gt; 0.5
                </code>
                ).
              </p>
            </div>

            <Separator />

            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs font-medium">
                  <Target className="size-3.5 text-muted-foreground" />
                  <span>
                    3. Why This Result Occurred
                    {focusedDetection
                      ? ` — Region #${focusedDetection.id}`
                      : ""}
                  </span>
                </div>
                {focusedDetection && (
                  <Badge variant={getConfidenceBand(focusedDetection.confidence).variant}>
                    {getConfidenceBand(focusedDetection.confidence).label}
                  </Badge>
                )}
              </div>

              {prediction.detections.length === 0 ? (
                <p className="text-sm leading-relaxed text-muted-foreground">
                  No opacity region was segmented because the highest raw activation
                  across all{" "}
                  <span className="font-mono text-foreground tabular-nums">
                    {prediction.pipeline.total_anchors.toLocaleString()}
                  </span>{" "}
                  anchors was{" "}
                  <span className="font-mono text-foreground tabular-nums">
                    {(prediction.pipeline.max_raw_score * 100).toFixed(1)}%
                  </span>
                  , which falls below the active{" "}
                  <span className="font-mono text-foreground tabular-nums">
                    {(prediction.parameters.conf * 100).toFixed(0)}%
                  </span>{" "}
                  confidence threshold. Lowering the confidence slider below{" "}
                  <span className="font-mono text-foreground tabular-nums">
                    {prediction.pipeline.max_raw_score.toFixed(2)}
                  </span>{" "}
                  would reveal sub-threshold activations if present.
                </p>
              ) : (
                focusedDetection && (
                  <div className="space-y-3">
                    <p className="text-sm leading-relaxed text-muted-foreground">
                      Region{" "}
                      <span className="font-mono text-foreground">
                        #{focusedDetection.id}
                      </span>{" "}
                      was localized in the{" "}
                      <span className="font-medium text-foreground">
                        {focusedDetection.anatomical_zone}
                      </span>{" "}
                      with{" "}
                      <span className="font-mono text-foreground tabular-nums">
                        {(focusedDetection.confidence * 100).toFixed(1)}%
                      </span>{" "}
                      confidence (margin{" "}
                      <span className="font-mono text-foreground tabular-nums">
                        +
                        {(
                          (focusedDetection.confidence - prediction.parameters.conf) *
                          100
                        ).toFixed(1)}
                        %
                      </span>{" "}
                      above threshold), covering{" "}
                      <span className="font-mono text-foreground tabular-nums">
                        {focusedDetection.area_ratio_pct.toFixed(2)}%
                      </span>{" "}
                      of the radiograph and filling{" "}
                      <span className="font-mono text-foreground tabular-nums">
                        {focusedDetection.mask_fill_ratio_pct.toFixed(1)}%
                      </span>{" "}
                      of its bounding box. Within the segmented mask,{" "}
                      {describeIntensityContrast(focusedDetection)}.{" "}
                      {getConfidenceBand(focusedDetection.confidence).summary}
                    </p>

                    {focusedDetection.confidence < 0.45 && (
                      <Alert>
                        <Info />
                        <AlertTitle>Threshold sensitivity note</AlertTitle>
                        <AlertDescription>
                          Because this score (
                          {(focusedDetection.confidence * 100).toFixed(1)}%) sits close
                          to the {prediction.parameters.conf.toFixed(2)} cutoff, raising
                          the Confidence Threshold above{" "}
                          {focusedDetection.confidence.toFixed(2)} will filter it out.
                          Remember the validation model achieved 0.532 mask precision
                          and 0.593 recall, so low-confidence boxes should always be
                          cross-checked against anatomical landmarks.
                        </AlertDescription>
                      </Alert>
                    )}

                    <Table>
                      <TableHeader>
                        <TableRow>
                          <TableHead className="w-10">#</TableHead>
                          <TableHead>Anatomical Zone</TableHead>
                          <TableHead className="text-right">Mask Lum.</TableHead>
                          <TableHead className="text-right">Contrast Δ</TableHead>
                          <TableHead className="text-right">Box Fill</TableHead>
                          <TableHead className="text-right">Band</TableHead>
                        </TableRow>
                      </TableHeader>
                      <TableBody>
                        {prediction.detections.map((det) => {
                          const active = selectedId === det.id;
                          const band = getConfidenceBand(det.confidence);
                          return (
                            <TableRow
                              key={det.id}
                              data-state={active ? "selected" : undefined}
                              className="cursor-pointer"
                              onClick={() => onSelectId(active ? null : det.id)}
                            >
                              <TableCell className="font-mono text-xs tabular-nums">
                                {det.id}
                              </TableCell>
                              <TableCell className="text-xs">
                                {det.anatomical_zone}
                              </TableCell>
                              <TableCell className="text-right font-mono text-xs tabular-nums">
                                {det.mask_mean_intensity.toFixed(1)}
                              </TableCell>
                              <TableCell className="text-right font-mono text-xs tabular-nums">
                                {det.intensity_delta >= 0
                                  ? `+${det.intensity_delta.toFixed(1)}`
                                  : det.intensity_delta.toFixed(1)}
                              </TableCell>
                              <TableCell className="text-right font-mono text-xs tabular-nums">
                                {det.mask_fill_ratio_pct.toFixed(1)}%
                              </TableCell>
                              <TableCell className="text-right">
                                <Badge variant={band.variant}>{band.label}</Badge>
                              </TableCell>
                            </TableRow>
                          );
                        })}
                      </TableBody>
                    </Table>
                  </div>
                )
              )}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
