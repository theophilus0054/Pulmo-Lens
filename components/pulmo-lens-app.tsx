"use client";

import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  BarChart3,
  Download,
  Eye,
  EyeOff,
  FileJson,
  HardDrive,
  ImageUp,
  Loader2,
  Moon,
  Play,
  RotateCcw,
  ScanLine,
  Sun,
  Trash2,
  Upload,
} from "lucide-react";

import {
  getModelStatus,
  loadBundledModel,
  runOnnxPrediction,
} from "@/lib/yolo-onnx";
import type { ModelStatus, PredictionResponse } from "@/lib/types";
import { AnalysisCard } from "@/components/analysis-card";
import { MetricsView } from "@/components/metrics-view";
import {
  exportAnnotatedPng,
  RadiographCanvas,
} from "@/components/radiograph-canvas";
import { WeightsDialog } from "@/components/weights-dialog";
import {
  Alert,
  AlertAction,
  AlertDescription,
  AlertTitle,
} from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

interface LoadedImage {
  file: File;
  url: string;
  width: number;
  height: number;
}

const DEFAULT_CONF = 0.25;
const DEFAULT_IOU = 0.45;

function firstSliderValue(val: number | readonly number[]): number {
  return Array.isArray(val) ? Number(val[0]) : Number(val);
}

export function PulmoLensApp() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [modelStatus, setModelStatus] = useState<ModelStatus>(() =>
    getModelStatus()
  );
  const [modelChecking, setModelChecking] = useState(true);
  const [weightsOpen, setWeightsOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(true);

  const [image, setImage] = useState<LoadedImage | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [conf, setConf] = useState(DEFAULT_CONF);
  const [iou, setIou] = useState(DEFAULT_IOU);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const [showMasks, setShowMasks] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [hideAllOverlays, setHideAllOverlays] = useState(false);
  const [maskOpacity, setMaskOpacity] = useState(0.35);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;

    loadBundledModel()
      .then((status) => {
        if (!cancelled) {
          setModelStatus(status);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setModelChecking(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (image?.url) {
        URL.revokeObjectURL(image.url);
      }
    };
  }, [image]);

  function toggleTheme() {
    const next = !darkMode;
    setDarkMode(next);
    document.documentElement.classList.toggle("dark", next);
  }

  function loadRadiographFile(file: File) {
    if (!file.type.startsWith("image/")) {
      setPredictError("Select a PNG, JPEG, or WebP chest radiograph image.");
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const probe = new Image();
    probe.onload = () => {
      setImage((prev) => {
        if (prev?.url) URL.revokeObjectURL(prev.url);
        return {
          file,
          url: objectUrl,
          width: probe.naturalWidth,
          height: probe.naturalHeight,
        };
      });
      setPrediction(null);
      setPredictError(null);
      setSelectedId(null);
      setHideAllOverlays(false);
    };
    probe.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setPredictError("Could not decode the selected image file.");
    };
    probe.src = objectUrl;
  }

  function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) {
      loadRadiographFile(file);
    }
  }

  function handleDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      loadRadiographFile(file);
    }
  }

  function handleClearStudy() {
    if (image?.url) URL.revokeObjectURL(image.url);
    setImage(null);
    setPrediction(null);
    setPredictError(null);
    setSelectedId(null);
    setHideAllOverlays(false);
  }

  function handleResetThresholds() {
    setConf(DEFAULT_CONF);
    setIou(DEFAULT_IOU);
  }

  async function handleRunInference() {
    if (!image) return;
    setPredicting(true);
    setPredictError(null);
    setSelectedId(null);

    try {
      const result = await runOnnxPrediction({
        imageUrl: image.url,
        filename: image.file.name,
        conf,
        iou,
        imgsz: 640,
      });
      setPrediction(result);
    } catch (err) {
      setPredictError(
        err instanceof Error ? err.message : "Segmentation failed."
      );
    } finally {
      setPredicting(false);
    }
  }

  function handleExportJson() {
    if (!prediction) return;
    const cleanReport = {
      ...prediction,
      detections: prediction.detections.map((d) => ({
        id: d.id,
        class_id: d.class_id,
        label: d.label,
        confidence: d.confidence,
        bbox_xyxy: d.bbox_xyxy,
        bbox_norm: d.bbox_norm,
        centroid_norm: d.centroid_norm,
        anatomical_zone: d.anatomical_zone,
        area_ratio_pct: d.area_ratio_pct,
        mask_fill_ratio_pct: d.mask_fill_ratio_pct,
        mask_mean_intensity: d.mask_mean_intensity,
        background_mean_intensity: d.background_mean_intensity,
        intensity_delta: d.intensity_delta,
      })),
    };
    const blob = new Blob([JSON.stringify(cleanReport, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const baseName = prediction.filename.replace(/\.[^.]+$/, "");
    const link = document.createElement("a");
    link.href = url;
    link.download = `${baseName}_segmentation.json`;
    link.click();
    URL.revokeObjectURL(url);
  }

  async function handleExportPng() {
    if (!image || !prediction) return;
    await exportAnnotatedPng({
      imageUrl: image.url,
      filename: image.file.name,
      detections: prediction.detections,
      showMasks,
      showBoxes,
      showLabels,
      maskOpacity,
    });
  }

  const modelReady = modelStatus.loaded;
  const thresholdsModified = conf !== DEFAULT_CONF || iou !== DEFAULT_IOU;

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      <header className="sticky top-0 z-30 border-b bg-background/95 backdrop-blur-xs">
        <div className="mx-auto flex h-14 w-full max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <ScanLine className="size-5 text-foreground" />
            <span className="text-sm font-semibold tracking-tight">Pulmo-Lens</span>
            <Separator orientation="vertical" className="h-4" />
            <span className="hidden font-mono text-xs text-muted-foreground sm:inline">
              YOLOv8n-seg · Pneumonia Opacity Segmentation
            </span>
          </div>

          <div className="flex items-center gap-2">
            {modelChecking ? (
              <Skeleton className="h-5 w-24 rounded-full" />
            ) : modelReady ? (
              <Badge variant="secondary">
                ONNX Ready · {modelStatus.provider}
              </Badge>
            ) : (
              <Badge variant="outline">Model Not Loaded</Badge>
            )}

            <Button
              type="button"
              variant="outline"
              onClick={() => setWeightsOpen(true)}
            >
              <HardDrive data-icon="inline-start" />
              ONNX Model
            </Button>

            <Button
              type="button"
              variant="outline"
              onClick={toggleTheme}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
            >
              {darkMode ? (
                <Sun data-icon="inline-start" />
              ) : (
                <Moon data-icon="inline-start" />
              )}
              <span className="hidden sm:inline">
                {darkMode ? "Light" : "Dark"}
              </span>
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        <Tabs defaultValue="workspace" className="gap-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <TabsList className="h-9 p-1">
              <TabsTrigger value="workspace" className="cursor-pointer px-3">
                <Activity />
                Segmentation Workspace
              </TabsTrigger>
              <TabsTrigger value="metrics" className="cursor-pointer px-3">
                <BarChart3 />
                Training &amp; Validation
              </TabsTrigger>
            </TabsList>

            <p className="text-xs text-muted-foreground">
              Client-side ONNX Runtime Web · Images stay in your browser
            </p>
          </div>

          <TabsContent value="workspace" className="space-y-4">
            {!modelChecking && !modelReady && (
              <Alert>
                <AlertCircle />
                <AlertTitle>ONNX model (best.onnx) not loaded</AlertTitle>
                <AlertDescription>
                  Place best.onnx in public/models/best.onnx or load a local .onnx file
                  directly in your browser.
                </AlertDescription>
                <AlertAction>
                  <Button
                    type="button"
                    size="sm"
                    onClick={() => setWeightsOpen(true)}
                  >
                    <Upload data-icon="inline-start" />
                    Load Model
                  </Button>
                </AlertAction>
              </Alert>
            )}

            <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_360px]">
              <div className="min-w-0 space-y-6">
                <Card>
                <CardHeader className="border-b">
                  <CardTitle className="truncate">
                    {image ? image.file.name : "Chest Radiograph"}
                  </CardTitle>
                  <CardDescription
                    className={
                      image ? "font-mono text-xs tabular-nums" : undefined
                    }
                  >
                    {image
                      ? `${image.width} × ${image.height} px · ${(image.file.size / 1024).toFixed(1)} KB`
                      : "Upload a frontal chest X-ray (PNG, JPEG, or WebP) to segment pneumonia opacities."}
                  </CardDescription>
                  {image && (
                    <CardAction className="flex flex-wrap items-center justify-end gap-1.5">
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={!prediction}
                        onClick={() => setHideAllOverlays((v) => !v)}
                      >
                        {hideAllOverlays ? (
                          <Eye data-icon="inline-start" />
                        ) : (
                          <EyeOff data-icon="inline-start" />
                        )}
                        {hideAllOverlays ? "Show Overlay" : "Original"}
                      </Button>

                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={!prediction}
                        onClick={() => void handleExportPng()}
                      >
                        <Download data-icon="inline-start" />
                        PNG
                      </Button>

                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={!prediction}
                        onClick={handleExportJson}
                      >
                        <FileJson data-icon="inline-start" />
                        JSON
                      </Button>

                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        onClick={() => fileInputRef.current?.click()}
                      >
                        <Upload data-icon="inline-start" />
                        Replace
                      </Button>

                      <Button
                        type="button"
                        variant="destructive"
                        size="sm"
                        onClick={handleClearStudy}
                      >
                        <Trash2 data-icon="inline-start" />
                        Clear
                      </Button>
                    </CardAction>
                  )}
                </CardHeader>

                <CardContent>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="hidden"
                    onChange={handleFileChange}
                  />

                  {!image ? (
                    <div
                      onClick={() => fileInputRef.current?.click()}
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDragging(true);
                      }}
                      onDragLeave={() => setIsDragging(false)}
                      onDrop={handleDrop}
                      className={`flex min-h-[420px] cursor-pointer flex-col items-center justify-center gap-4 rounded-lg border border-dashed p-8 text-center transition-colors ${
                        isDragging
                          ? "border-foreground bg-muted/60"
                          : "border-border bg-muted/20 hover:border-muted-foreground/60 hover:bg-muted/30"
                      }`}
                    >
                      <div className="flex size-12 items-center justify-center rounded-lg border bg-background">
                        <ImageUp className="size-5 text-muted-foreground" />
                      </div>
                      <div className="max-w-sm space-y-1">
                        <p className="text-sm font-medium">
                          Drop a chest X-ray here or click to browse
                        </p>
                        <p className="text-xs text-muted-foreground">
                          Supports PNG, JPEG, and WebP. Images are letterboxed to
                          640×640 for YOLOv8n-seg ONNX inference and rendered at
                          original aspect ratio.
                        </p>
                      </div>
                      <Button
                        type="button"
                        size="lg"
                        onClick={(e) => {
                          e.stopPropagation();
                          fileInputRef.current?.click();
                        }}
                      >
                        <Upload data-icon="inline-start" />
                        Select Radiograph
                      </Button>
                    </div>
                  ) : (
                    <RadiographCanvas
                      imageUrl={image.url}
                      imageAlt={image.file.name}
                      naturalWidth={image.width}
                      naturalHeight={image.height}
                      detections={prediction?.detections ?? []}
                      showMasks={showMasks}
                      showBoxes={showBoxes}
                      showLabels={showLabels}
                      hideAllOverlays={hideAllOverlays}
                      maskOpacity={maskOpacity}
                      selectedId={selectedId}
                      onSelectId={setSelectedId}
                    />
                  )}
                </CardContent>

                <CardFooter className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex flex-wrap items-center gap-4">
                    <div className="flex items-center gap-2">
                      <Switch
                        id="toggle-masks"
                        size="sm"
                        checked={showMasks}
                        onCheckedChange={setShowMasks}
                        disabled={!image}
                      />
                      <Label
                        htmlFor="toggle-masks"
                        className="cursor-pointer text-xs"
                      >
                        Masks
                      </Label>
                    </div>

                    <div className="flex items-center gap-2">
                      <Switch
                        id="toggle-boxes"
                        size="sm"
                        checked={showBoxes}
                        onCheckedChange={setShowBoxes}
                        disabled={!image}
                      />
                      <Label
                        htmlFor="toggle-boxes"
                        className="cursor-pointer text-xs"
                      >
                        Boxes
                      </Label>
                    </div>

                    <div className="flex items-center gap-2">
                      <Switch
                        id="toggle-labels"
                        size="sm"
                        checked={showLabels}
                        onCheckedChange={setShowLabels}
                        disabled={!image}
                      />
                      <Label
                        htmlFor="toggle-labels"
                        className="cursor-pointer text-xs"
                      >
                        Labels
                      </Label>
                    </div>
                  </div>

                  <div className="flex w-44 items-center gap-3">
                    <Label
                      htmlFor="mask-opacity"
                      className="shrink-0 text-xs text-muted-foreground"
                    >
                      Opacity
                    </Label>
                    <Slider
                      id="mask-opacity"
                      min={10}
                      max={80}
                      step={5}
                      value={[Math.round(maskOpacity * 100)]}
                      onValueChange={(val) =>
                        setMaskOpacity(firstSliderValue(val) / 100)
                      }
                      disabled={!image || !showMasks}
                    />
                    <span className="w-8 text-right font-mono text-xs text-muted-foreground tabular-nums">
                      {Math.round(maskOpacity * 100)}%
                    </span>
                  </div>
                </CardFooter>
              </Card>

              <AnalysisCard
                prediction={prediction}
                selectedId={selectedId}
                onSelectId={setSelectedId}
                showMasks={showMasks}
                showBoxes={showBoxes}
                showLabels={showLabels}
                maskOpacity={maskOpacity}
                conf={conf}
                iou={iou}
              />
              </div>

              <div className="min-w-0 space-y-4">
                <Card size="sm">
                  <CardHeader>
                    <CardTitle>Inference Parameters</CardTitle>
                    <CardDescription>
                      Thresholds applied to YOLOv8n-seg post-processing.
                    </CardDescription>
                    {thresholdsModified && (
                      <CardAction>
                        <Button
                          type="button"
                          variant="ghost"
                          size="xs"
                          onClick={handleResetThresholds}
                        >
                          <RotateCcw data-icon="inline-start" />
                          Reset
                        </Button>
                      </CardAction>
                    )}
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <Label htmlFor="conf-slider">Confidence Threshold</Label>
                        <span className="font-mono tabular-nums text-muted-foreground">
                          {conf.toFixed(2)}
                        </span>
                      </div>
                      <Slider
                        id="conf-slider"
                        min={5}
                        max={95}
                        step={5}
                        value={[Math.round(conf * 100)]}
                        onValueChange={(val) =>
                          setConf(Number((firstSliderValue(val) / 100).toFixed(2)))
                        }
                      />
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between text-xs">
                        <Label htmlFor="iou-slider">NMS IoU Threshold</Label>
                        <span className="font-mono tabular-nums text-muted-foreground">
                          {iou.toFixed(2)}
                        </span>
                      </div>
                      <Slider
                        id="iou-slider"
                        min={10}
                        max={95}
                        step={5}
                        value={[Math.round(iou * 100)]}
                        onValueChange={(val) =>
                          setIou(Number((firstSliderValue(val) / 100).toFixed(2)))
                        }
                      />
                    </div>

                    {predictError && (
                      <Alert variant="destructive">
                        <AlertCircle />
                        <AlertTitle>Inference Error</AlertTitle>
                        <AlertDescription>{predictError}</AlertDescription>
                      </Alert>
                    )}

                    <div className="space-y-2">
                      <Button
                        type="button"
                        size="lg"
                        className="h-10 w-full"
                        disabled={!image || !modelReady || predicting}
                        onClick={() => void handleRunInference()}
                      >
                        {predicting ? (
                          <Loader2 className="animate-spin" data-icon="inline-start" />
                        ) : (
                          <Play data-icon="inline-start" />
                        )}
                        {predicting ? "Running Segmentation..." : "Run Segmentation"}
                      </Button>

                      {!modelChecking && !modelReady && (
                        <Button
                          type="button"
                          variant="outline"
                          size="lg"
                          className="w-full"
                          onClick={() => setWeightsOpen(true)}
                        >
                          <HardDrive data-icon="inline-start" />
                          Load ONNX Model First
                        </Button>
                      )}
                    </div>
                  </CardContent>
                </Card>

                <Card size="sm">
                  <CardHeader>
                    <CardTitle>Segmentation Findings</CardTitle>
                    <CardDescription>
                      {prediction
                        ? `Evaluated at conf ≥ ${prediction.parameters.conf.toFixed(2)}, IoU ${prediction.parameters.iou.toFixed(2)}.`
                        : "Run segmentation to inspect mask geometry and confidence scores."}
                    </CardDescription>
                  </CardHeader>

                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-2 gap-3">
                      <div className="rounded-lg border bg-muted/30 p-2.5">
                        <p className="text-xs text-muted-foreground">Regions</p>
                        <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                          {prediction ? prediction.summary.detection_count : "—"}
                        </p>
                      </div>
                      <div className="rounded-lg border bg-muted/30 p-2.5">
                        <p className="text-xs text-muted-foreground">Mask Coverage</p>
                        <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                          {prediction
                            ? `${prediction.summary.total_coverage_pct.toFixed(1)}%`
                            : "—"}
                        </p>
                      </div>
                      <div className="rounded-lg border bg-muted/30 p-2.5">
                        <p className="text-xs text-muted-foreground">Peak Confidence</p>
                        <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                          {prediction && prediction.summary.detection_count > 0
                            ? `${(prediction.summary.max_confidence * 100).toFixed(1)}%`
                            : "—"}
                        </p>
                      </div>
                      <div className="rounded-lg border bg-muted/30 p-2.5">
                        <p className="text-xs text-muted-foreground">Inference Time</p>
                        <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                          {prediction ? `${prediction.inference_ms.toFixed(0)} ms` : "—"}
                        </p>
                      </div>
                    </div>

                    <Separator />

                    {!prediction ? (
                      <p className="py-4 text-center text-xs text-muted-foreground">
                        No inference output yet.
                      </p>
                    ) : prediction.detections.length === 0 ? (
                      <p className="py-4 text-center text-xs text-muted-foreground">
                        No opacity regions detected above{" "}
                        {prediction.parameters.conf.toFixed(2)} confidence.
                      </p>
                    ) : (
                      <ScrollArea className="max-h-64">
                        <Table>
                          <TableHeader>
                            <TableRow>
                              <TableHead className="w-10">#</TableHead>
                              <TableHead>Finding</TableHead>
                              <TableHead className="text-right">Conf.</TableHead>
                              <TableHead className="text-right">Area</TableHead>
                            </TableRow>
                          </TableHeader>
                          <TableBody>
                            {prediction.detections.map((det) => {
                              const active = selectedId === det.id;
                              return (
                                <TableRow
                                  key={det.id}
                                  data-state={active ? "selected" : undefined}
                                  className="cursor-pointer"
                                  onClick={() =>
                                    setSelectedId(active ? null : det.id)
                                  }
                                >
                                  <TableCell className="font-mono text-xs tabular-nums">
                                    {det.id}
                                  </TableCell>
                                  <TableCell className="space-y-1">
                                    <span className="block text-xs font-medium">
                                      {det.label}
                                    </span>
                                    <Progress
                                      value={Math.round(det.confidence * 100)}
                                      className="w-24 gap-0"
                                    />
                                  </TableCell>
                                  <TableCell className="text-right font-mono text-xs tabular-nums">
                                    {(det.confidence * 100).toFixed(1)}%
                                  </TableCell>
                                  <TableCell className="text-right font-mono text-xs tabular-nums">
                                    {det.area_ratio_pct.toFixed(1)}%
                                  </TableCell>
                                </TableRow>
                              );
                            })}
                          </TableBody>
                        </Table>
                      </ScrollArea>
                    )}
                  </CardContent>
                </Card>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="metrics">
            <MetricsView />
          </TabsContent>
        </Tabs>
      </main>

      <footer className="border-t">
        <div className="mx-auto flex w-full max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-muted-foreground sm:px-6">
          <span>Pulmo-Lens · Academic research tool, not for clinical diagnosis.</span>
          <span className="font-mono">MIT License</span>
        </div>
      </footer>

      <WeightsDialog
        open={weightsOpen}
        onOpenChange={setWeightsOpen}
        modelStatus={modelStatus}
        onStatusUpdate={setModelStatus}
      />
    </div>
  );
}
