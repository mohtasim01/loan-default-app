import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface ExplanationItem {
  feature: string;
  label: string;
  value: string | number;
  impact: number;
  direction: 'increases risk' | 'decreases risk';
}

export interface PredictionResponse {
  prediction: number;
  label: string;
  default_probability: number;
  threshold: number;
  risk_band: 'Low' | 'Elevated' | 'High';
  explanation: ExplanationItem[];
  ignored_inputs: string[];
  model_version: string;
  baseline: { default_probability: number; prediction: number; threshold: number; label: string; title: string };
  disclaimer?: string;
}

export interface ModelMetrics {
  accuracy: number; precision: number; recall: number; f1: number; auc: number;
  fn: number; fp: number; expected_cost: number;
}
export interface ModelInfo {
  title: string; version: string; threshold: number; training_rows: number; notes: string;
  test_metrics: ModelMetrics;
}

@Injectable({ providedIn: 'root' })
export class PredictionService {
  private http = inject(HttpClient);

  // Local dev (ng serve): '/api' -> proxy.conf.json -> Flask on 127.0.0.1:5000
  // GitHub Pages: the browser calls the Flask server running on YOUR computer directly
  readonly apiBase = ['localhost', '127.0.0.1'].includes(window.location.hostname)
    ? '/api'
    : 'http://127.0.0.1:5000';

  predict(payload: Record<string, string | number>): Observable<PredictionResponse> {
    return this.http.post<PredictionResponse>(`${this.apiBase}/predict`, payload);
  }

  modelInfo(): Observable<Record<string, ModelInfo>> {
    return this.http.get<Record<string, ModelInfo>>(`${this.apiBase}/model-info`);
  }
}
