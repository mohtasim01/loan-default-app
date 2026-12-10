import { Component, inject, signal } from '@angular/core';
import { DecimalPipe, PercentPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { FEATURES, SAMPLES } from './feature-schema';
import { ModelInfo, PredictionResponse, PredictionService } from './prediction.service';

@Component({
  selector: 'app-root',
  imports: [FormsModule, PercentPipe, DecimalPipe],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  readonly fields = FEATURES;
  readonly onPages = !['localhost', '127.0.0.1'].includes(window.location.hostname);

  values: Record<string, string | number | null> = {};
  readonly loading = signal(false);
  readonly error = signal('');
  readonly result = signal<PredictionResponse | null>(null);
  readonly activeSample = signal('');
  readonly apiOnline = signal<boolean | null>(null);
  readonly info = signal<Record<string, ModelInfo> | null>(null);

  private api = inject(PredictionService);

  constructor() {
    this.clear();
    this.api.modelInfo().subscribe({
      next: (info) => { this.info.set(info); this.apiOnline.set(true); },
      error: () => this.apiOnline.set(false),
    });
  }

  load(name: 'low_risk' | 'high_risk' | 'bureau_demo') {
    this.values = { ...SAMPLES[name] };
    this.activeSample.set(name);
    this.result.set(null);
    this.error.set('');
    this.submit();
  }

  clear() {
    this.values = {};
    for (const field of this.fields) this.values[field.name] = null;
    this.activeSample.set('');
    this.result.set(null);
    this.error.set('');
  }

  display(feature: string, value: string | number): string {
    const field = this.fields.find((f) => f.name === feature);
    if (field?.kind === 'category') {
      return field.options?.find((o) => o.value === String(value))?.label ?? String(value);
    }
    const n = Number(value);
    return Number.isFinite(n) ? (Math.round(n * 100) / 100).toLocaleString() : String(value);
  }

  maxImpact(r: PredictionResponse): number {
    return Math.max(...r.explanation.map((e) => Math.abs(e.impact)), 0.0001);
  }

  submit() {
    this.error.set('');
    this.result.set(null);
    const payload: Record<string, string | number> = {};
    for (const field of this.fields) {
      const value = this.values[field.name];
      if (value === null || value === '') {
        this.error.set(`Enter a value for ${field.label}`);
        return;
      }
      if (field.kind === 'number') {
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) {
          this.error.set(`Invalid number for ${field.label}`);
          return;
        }
        if ((field.min !== undefined && numeric < field.min) ||
            (field.max !== undefined && numeric > field.max)) {
          this.error.set(`Out-of-range value for ${field.label} (allowed ${field.min} – ${field.max})`);
          return;
        }
        payload[field.name] = numeric;
      } else {
        payload[field.name] = String(value);
      }
    }
    this.loading.set(true);
    this.api.predict(payload).subscribe({
      next: (res) => { this.result.set(res); this.loading.set(false); this.apiOnline.set(true); },
      error: (err) => {
        this.loading.set(false);
        if (err.status === 0) {
          this.apiOnline.set(false);
          this.error.set('Cannot reach the Flask API. Start it with:  python backend/app.py');
        } else {
          this.error.set(`API error ${err.status}: ` +
            (err.error?.detail?.join?.(', ') || err.error?.error || err.message));
        }
      },
    });
  }
}
