"use client";

import { Info } from "lucide-react";

import type { TrainingSummary } from "@/lib/types";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const TRAINING_SUMMARY: TrainingSummary = {
  architecture: "YOLOv8n-seg",
  dataset: "Roboflow hpuos/pneumonia-segmentation (v1)",
  train_images: 4198,
  val_images: 1202,
  val_instances: 1911,
  test_images: 601,
  epochs: 25,
  image_size: 640,
  batch_size: 16,
  parameters: 3385123,
  gflops: 11.9,
  val_box_precision: 0.529,
  val_box_recall: 0.59,
  val_box_map50: 0.546,
  val_box_map50_95: 0.213,
  val_mask_precision: 0.532,
  val_mask_recall: 0.593,
  val_mask_map50: 0.554,
  val_mask_map50_95: 0.216,
};

export function MetricsView() {
  const m = TRAINING_SUMMARY;
  const totalImages = m.train_images + m.val_images + m.test_images;

  return (
    <div className="space-y-6">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card size="sm">
          <CardHeader>
            <CardDescription>Model Architecture</CardDescription>
            <CardTitle className="font-mono text-xl">{m.architecture}</CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground">
            {(m.parameters / 1_000_000).toFixed(2)}M fused parameters · {m.gflops} GFLOPs
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardDescription>Validation Mask mAP@0.5</CardDescription>
            <CardTitle className="font-mono text-xl tabular-nums">
              {m.val_mask_map50.toFixed(3)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground tabular-nums">
            P {m.val_mask_precision.toFixed(3)} · R {m.val_mask_recall.toFixed(3)}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardDescription>Validation Box mAP@0.5</CardDescription>
            <CardTitle className="font-mono text-xl tabular-nums">
              {m.val_box_map50.toFixed(3)}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground tabular-nums">
            P {m.val_box_precision.toFixed(3)} · R {m.val_box_recall.toFixed(3)}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardDescription>Dataset Split</CardDescription>
            <CardTitle className="font-mono text-xl tabular-nums">
              {totalImages.toLocaleString()}
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs text-muted-foreground tabular-nums">
            {m.train_images.toLocaleString()} train · {m.val_images.toLocaleString()} val ·{" "}
            {m.test_images.toLocaleString()} test
          </CardContent>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Validation Performance (best.pt)</CardTitle>
            <CardDescription>
              Evaluated on {m.val_images.toLocaleString()} validation radiographs (
              {m.val_instances.toLocaleString()} annotated opacity instances) in{" "}
              <code className="font-mono text-xs">notebook/pulmo_lens.ipynb</code>.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Head</TableHead>
                  <TableHead className="text-right">Precision</TableHead>
                  <TableHead className="text-right">Recall</TableHead>
                  <TableHead className="text-right">mAP@0.5</TableHead>
                  <TableHead className="text-right">mAP@0.5:0.95</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody className="font-mono tabular-nums">
                <TableRow>
                  <TableCell className="font-sans font-medium">Bounding Box</TableCell>
                  <TableCell className="text-right">
                    {m.val_box_precision.toFixed(3)}
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_box_recall.toFixed(3)}
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_box_map50.toFixed(3)}
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_box_map50_95.toFixed(3)}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="font-sans font-medium">
                    Segmentation Mask
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_mask_precision.toFixed(3)}
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_mask_recall.toFixed(3)}
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_mask_map50.toFixed(3)}
                  </TableCell>
                  <TableCell className="text-right">
                    {m.val_mask_map50_95.toFixed(3)}
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Training Configuration</CardTitle>
            <CardDescription>
              Colab T4 GPU run recorded in the source notebook.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Table>
              <TableBody>
                <TableRow>
                  <TableCell className="text-muted-foreground">Dataset</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    {m.dataset}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Base Checkpoint</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    yolov8n-seg.pt
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">
                    Epochs / Batch / Size
                  </TableCell>
                  <TableCell className="text-right font-mono text-xs tabular-nums">
                    {m.epochs} epochs · batch {m.batch_size} · {m.image_size}×{m.image_size}
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Hardware &amp; Duration</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    NVIDIA Tesla T4 · 0.652 h
                  </TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="text-muted-foreground">Browser Runtime</TableCell>
                  <TableCell className="text-right font-mono text-xs">
                    ONNX Runtime Web (FP32 WASM)
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Training &amp; Validation Curves</CardTitle>
              <CardDescription>
                Box, segmentation, classification, and DFL losses alongside Precision,
                Recall, mAP@0.5, and mAP@0.5:0.95 over 25 epochs.
              </CardDescription>
            </div>
            <Badge variant="outline">From notebook output</Badge>
          </div>
        </CardHeader>
        <CardContent>
          <img
            src="/metrics/training_results.png"
            alt="YOLOv8n-seg training and validation loss and mAP curves across 25 epochs"
            className="w-full rounded-lg border bg-white p-2"
          />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Validation Confusion Matrix</CardTitle>
              <CardDescription>
                Class <code className="font-mono text-xs">0</code> denotes annotated
                pneumonia opacity regions in Roboflow{" "}
                <code className="font-mono text-xs">pneumonia-segmentation</code> v1.
              </CardDescription>
            </div>
            <Badge variant="outline">1,202 validation images</Badge>
          </div>
        </CardHeader>
        <CardContent className="flex justify-center">
          <img
            src="/metrics/confusion_matrix.png"
            alt="Confusion matrix for class 0 versus background on validation set"
            className="max-h-[460px] w-auto rounded-lg border bg-white p-2"
          />
        </CardContent>
      </Card>

      <Alert>
        <Info />
        <AlertTitle>Academic Research Notice</AlertTitle>
        <AlertDescription>
          Pulmo-Lens is an educational machine learning project for chest radiograph
          segmentation. Model predictions are not validated for clinical diagnosis or
          treatment decisions.
        </AlertDescription>
      </Alert>
    </div>
  );
}
