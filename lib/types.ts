export interface TrainingSummary {
  architecture: string;
  dataset: string;
  train_images: number;
  val_images: number;
  val_instances: number;
  test_images: number;
  epochs: number;
  image_size: number;
  batch_size: number;
  parameters: number;
  gflops: number;
  val_box_precision: number;
  val_box_recall: number;
  val_box_map50: number;
  val_box_map50_95: number;
  val_mask_precision: number;
  val_mask_recall: number;
  val_mask_map50: number;
  val_mask_map50_95: number;
}

export interface ModelStatus {
  loaded: boolean;
  source: "bundled" | "uploaded" | null;
  modelName: string;
  sizeMb: number | null;
  provider: string;
  inputSize: number;
  error: string | null;
}

export interface Detection {
  id: number;
  class_id: number;
  label: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  bbox_norm: [number, number, number, number];
  centroid_norm: [number, number];
  anatomical_zone: string;
  area_ratio_pct: number;
  mask_fill_ratio_pct: number;
  mask_mean_intensity: number;
  background_mean_intensity: number;
  intensity_delta: number;
  mask_data_url: string | null;
  selected_mask_data_url: string | null;
}

export interface PipelineTelemetry {
  letterbox_size: number;
  scale: number;
  pad_x: number;
  pad_y: number;
  total_anchors: number;
  candidates_before_nms: number;
  suppressed_by_nms: number;
  max_raw_score: number;
  mask_prototypes: number;
}

export interface PredictionSummary {
  detection_count: number;
  total_coverage_pct: number;
  max_confidence: number;
  mean_confidence: number;
}

export interface PredictionResponse {
  filename: string;
  image_width: number;
  image_height: number;
  inference_ms: number;
  parameters: {
    conf: number;
    iou: number;
    imgsz: number;
  };
  pipeline: PipelineTelemetry;
  summary: PredictionSummary;
  detections: Detection[];
}
