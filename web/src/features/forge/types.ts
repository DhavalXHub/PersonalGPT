export interface RunRow {
  id: string;
  stage?: string;
  state?: string;
  step?: number;
  max_steps?: number;
  loss?: number;
  tokens_per_s?: number;
  eta_s?: number;
  gpu_temp_c?: number | null;
  updated?: number;
  reason?: string;
  best_val_bpb: number | null;
  alive: boolean;
  has_weights: boolean;
  gpu_hours?: number | null;
}

export interface TrainPoint {
  step: number;
  loss?: number;
  lr?: number;
  tokens_per_s?: number;
  gpu_temp_c?: number | null;
  grad_norm?: number;
}

export interface MetricPoint {
  step: number;
  tokens?: number;
  val_loss?: number;
  val_bpb?: number;
}

export interface RunDetail {
  id: string;
  status: Partial<RunRow> & { state?: string };
  alive: boolean;
  config: { stage?: string; notes?: string; max_steps?: number; batch_size?: number; lr?: number; seed?: number; model: Record<string, unknown> };
  summary: Record<string, unknown> | null;
  train: TrainPoint[];
  metrics: MetricPoint[];
  samples: { step?: number; prompt?: string; text?: string }[];
}

export interface ConfigFile {
  path: string;
  run_id: string;
  stage?: string;
  notes: string;
  max_steps?: number;
  state?: string | null;
}

export interface Inspection {
  run_id: string;
  checkpoint: string;
  tokens: string[];
  truncated: boolean;
  layers: number;
  heads: number;
  attention: number[][][][];
  lens: { token: string; p: number }[][][];
}
