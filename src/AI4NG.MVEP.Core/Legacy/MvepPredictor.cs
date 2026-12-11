// MvepPredictor.cs
// Predicts which mVEP target was attended in each trial of a FlexEEG-style CSV.
// Plain C# (no UnityEngine dependency), a port of mvep_predict.py / mvep_predict_csv.m:
//   1. Band-pass 1-10 Hz (4th-order Butterworth, zero-phase like scipy sosfiltfilt).
//   2. Baseline-correct each flash on -200..0 ms; sample every 50 ms from 100 to 700 ms.
//   3. Average the repetitions of each stimulus in a trial -> 5 feature vectors per trial.
//   4. Shrinkage LDA (Ledoit-Wolf, as scikit-learn's shrinkage='auto'), target vs non-target.
//   5. Leave-one-trial-out: each trial is scored by a model trained on all the other trials.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;

namespace Mvep
{
    [Serializable]
    public class MvepSettings
    {
        public double SampleRate = 250;          // Hz. Damien4.csv is 125.
        public int[] EegColumns = { 3, 4, 5, 6, 7 }; // 0-based: D..H
        public int LabelColumn = 8;               // I: true target 1-5, -1 if none
        public int StimColumn = 9;                // J: stimulus codes
        public int StimBase = 10;                 // codes StimBase+1..StimBase+5 = stimuli 1..5
        public double TrialGapSeconds = 1.5;      // silence that starts a new trial
        public double LabelMarginSeconds = 1.0;   // label marker may sit this far outside a trial
        public double BandLow = 1, BandHigh = 10;
        public int FilterOrder = 4;
        public double WindowStart = 0.1, WindowEnd = 0.7, WindowStep = 0.05;
        public double BaselineSeconds = 0.2;
    }

    public class TrialResult
    {
        public int Trial;            // 1-based
        public int FirstSample;      // 1-based row of the first flash
        public double StartTime;     // seconds
        public int Flashes;
        public int TrueTarget;       // 0 = unlabelled
        public int Predicted;
        public double[] Scores;      // one per stimulus
    }

    public class MvepResult
    {
        public List<TrialResult> Trials = new List<TrialResult>();
        public int Labelled, Correct;
        public double Accuracy => Labelled > 0 ? (double)Correct / Labelled : double.NaN;
        public double PValueVsChance;

        public int[] ViewStimulusRecord => Trials.Select(t => t.Predicted).ToArray();
        public int[] Expected => Trials.Select(t => t.TrueTarget).ToArray();   // 0 = trial has no label

        public string Summary(string name) =>
            string.Format(CultureInfo.InvariantCulture,
                "{0} (improved method): {1} trials, {2} labelled, {3} correct, accuracy {4:F1}% (chance 20%, p = {5:G3})\n" +
                "ViewStimulusRecord = [{6}]\nexpected           = [{7}]",
                name, Trials.Count, Labelled, Correct, 100 * Accuracy, PValueVsChance,
                string.Join(" ", ViewStimulusRecord), string.Join(" ", Expected));

        public void WriteCsv(string path)
        {
            var sb = new StringBuilder();
            sb.AppendLine("trial,first_sample,start_time_s,n_flashes,true_target,predicted_target,correct,score_stim1,score_stim2,score_stim3,score_stim4,score_stim5");
            foreach (var t in Trials)
            {
                sb.Append(string.Format(CultureInfo.InvariantCulture, "{0},{1},{2:F2},{3},{4},{5},{6}",
                    t.Trial, t.FirstSample, t.StartTime, t.Flashes,
                    t.TrueTarget > 0 ? t.TrueTarget.ToString() : "", t.Predicted,
                    t.TrueTarget > 0 ? (t.Predicted == t.TrueTarget ? "1" : "0") : ""));
                foreach (var s in t.Scores) sb.Append(string.Format(CultureInfo.InvariantCulture, ",{0:F4}", s));
                sb.AppendLine();
            }
            File.WriteAllText(path, sb.ToString());
        }
    }

    public static class MvepPredictor
    {
        public const int NumStim = 5;

        public static MvepResult RunFile(string csvPath, MvepSettings s) => Run(LoadCsv(csvPath), s);

        public static MvepResult Run(double[][] rows, MvepSettings s)
        {
            double fs = s.SampleRate;
            int n = rows.Length, nCh = s.EegColumns.Length;

            // Signals
            var eeg = new double[nCh][];
            for (int c = 0; c < nCh; c++)
            {
                eeg[c] = new double[n];
                for (int i = 0; i < n; i++) eeg[c][i] = Cell(rows[i], s.EegColumns[c]);
            }
            var onsets = new List<int>(); var codes = new List<int>(); var marks = new List<int>();
            for (int i = 0; i < n; i++)
            {
                int code = (int)Math.Round(Cell(rows[i], s.StimColumn));
                if (code > s.StimBase && code <= s.StimBase + NumStim) { onsets.Add(i); codes.Add(code - s.StimBase); }
                if (s.LabelColumn >= 0 && Math.Round(Cell(rows[i], s.LabelColumn)) != 0) marks.Add(i);
            }
            if (onsets.Count == 0) throw new InvalidDataException("No stimulus codes found in the stimulus column.");

            // Trials: split where flashes stop for more than TrialGapSeconds
            var trials = new List<int[]>(); var trialCodes = new List<int[]>();
            int start = 0;
            for (int i = 1; i <= onsets.Count; i++)
            {
                if (i == onsets.Count || onsets[i] - onsets[i - 1] > s.TrialGapSeconds * fs)
                {
                    trials.Add(onsets.GetRange(start, i - start).ToArray());
                    trialCodes.Add(codes.GetRange(start, i - start).ToArray());
                    start = i;
                }
            }
            int nT = trials.Count;
            var truth = new int[nT];
            for (int k = 0; k < nT; k++)
            {
                double lo = trials[k][0] - s.LabelMarginSeconds * fs, hi = trials[k][trials[k].Length - 1] + s.LabelMarginSeconds * fs;
                foreach (int m in marks)
                    if (m >= lo && m <= hi) { truth[k] = (int)Math.Round(Cell(rows[m], s.LabelColumn)); break; }
            }

            // Filter
            var sos = ButterBandpass(s.FilterOrder, s.BandLow, s.BandHigh, fs);
            var filt = new double[nCh][];
            for (int c = 0; c < nCh; c++) filt[c] = SosFiltFilt(sos, eeg[c]);

            // Features: [trial][stim][feature]
            var pts = new List<int>();
            // Step computed the way numpy.arange does, so half-sample ties round the same as the Python version
            double step = (s.WindowStart + s.WindowStep) - s.WindowStart;
            for (int k = 0; ; k++)
            {
                double t = s.WindowStart + k * step;
                if (t > s.WindowEnd + 1e-9) break;
                pts.Add((int)Math.Round(t * fs, MidpointRounding.ToEven));
            }
            int nBase = (int)Math.Round(s.BaselineSeconds * fs, MidpointRounding.ToEven);
            int nFeat = pts.Count * nCh;
            var F = new double[nT][][];
            for (int k = 0; k < nT; k++)
            {
                F[k] = new double[NumStim][];
                var count = new int[NumStim];
                for (int st = 0; st < NumStim; st++) F[k][st] = new double[nFeat];
                for (int e = 0; e < trials[k].Length; e++)
                {
                    int o = trials[k][e];
                    if (o - nBase < 0 || o + pts[pts.Count - 1] >= n) continue;
                    int st = trialCodes[k][e] - 1;
                    count[st]++;
                    for (int c = 0; c < nCh; c++)
                    {
                        double b = 0;
                        for (int j = o - nBase; j < o; j++) b += filt[c][j];
                        b /= nBase;
                        for (int p = 0; p < pts.Count; p++) F[k][st][c * pts.Count + p] += filt[c][o + pts[p]] - b;
                    }
                }
                for (int st = 0; st < NumStim; st++)
                    if (count[st] > 0) for (int f = 0; f < nFeat; f++) F[k][st][f] /= count[st];
            }

            // Leave-one-trial-out
            var labelled = Enumerable.Range(0, nT).Where(k => truth[k] > 0).ToArray();
            if (labelled.Length < 2) throw new InvalidDataException("Need at least 2 labelled trials.");
            var result = new MvepResult();
            for (int k = 0; k < nT; k++)
            {
                var tgt = new List<double[]>(); var non = new List<double[]>();
                foreach (int v in labelled)
                {
                    if (v == k) continue;
                    for (int st = 0; st < NumStim; st++) (st + 1 == truth[v] ? tgt : non).Add(F[v][st]);
                }
                var w = TrainShrinkageLda(tgt, non);
                var scores = new double[NumStim];
                for (int st = 0; st < NumStim; st++) scores[st] = Dot(w, F[k][st]);
                int pred = 0;
                for (int st = 1; st < NumStim; st++) if (scores[st] > scores[pred]) pred = st;
                result.Trials.Add(new TrialResult
                {
                    Trial = k + 1, FirstSample = trials[k][0] + 1, StartTime = trials[k][0] / fs,
                    Flashes = trials[k].Length, TrueTarget = truth[k], Predicted = pred + 1, Scores = scores
                });
                if (truth[k] > 0) { result.Labelled++; if (pred + 1 == truth[k]) result.Correct++; }
            }
            result.PValueVsChance = BinomialTail(result.Correct, result.Labelled, 1.0 / NumStim);
            return result;
        }

        // ---------- Sample-rate sanity check ----------
        /// <summary>
        /// Looks for the mains-hum peak (50 or 60 Hz) in the EEG. If it shows up somewhere else, the sample
        /// rate is probably wrong (e.g. 125 Hz data run at 250 puts the hum at 100 Hz). Returns a warning
        /// message, or null if the rate looks right or the hum is too weak to tell.
        /// </summary>
        public static string CheckSampleRate(double[][] rows, int[] eegCols, double fs)
        {
            const int N = 1024;
            int n = rows.Length;
            if (n < 2 * N) return null;
            var power = new double[N / 2 + 1];
            int segs = 0;
            var win = new double[N];
            for (int i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / N);
            var re = new double[N]; var im = new double[N];
            for (int start = 0; start + N <= n && segs < 60; start += Math.Max(N, (n - N) / 60), segs++)
                foreach (int c in eegCols)
                {
                    double mean = 0;
                    for (int i = 0; i < N; i++) mean += Cell(rows[start + i], c);
                    mean /= N;
                    for (int i = 0; i < N; i++) { re[i] = (Cell(rows[start + i], c) - mean) * win[i]; im[i] = 0; }
                    Fft(re, im);
                    for (int k = 0; k <= N / 2; k++) power[k] += re[k] * re[k] + im[k] * im[k];
                }
            double bestRatio = 0, bestF = 0;
            for (int k = 16; k < N / 2 - 16; k++)
            {
                double f = k * fs / N;
                if (f < 20 || f > 0.95 * fs / 2) continue;
                var nb = new List<double>();
                for (int j = k - 15; j <= k + 15; j++) nb.Add(power[j]);
                nb.Sort();
                double ratio = power[k] / Math.Max(nb[nb.Count / 2], 1e-300);
                if (ratio > bestRatio) { bestRatio = ratio; bestF = f; }
            }
            if (bestRatio < 8) return null;                       // no clear hum: can't tell
            double tol = 2 * fs / N + 0.5;
            if (Math.Abs(bestF - 50) <= tol || Math.Abs(bestF - 60) <= tol) return null;
            double[] common = { 125, 128, 200, 250, 256, 500, 512, 1000, 1024 };
            double guess = 0, err = double.MaxValue;
            foreach (double mains in new[] { 50.0, 60.0 })
            {
                double implied = fs * mains / bestF;
                foreach (double r in common)
                    if (Math.Abs(implied - r) / r < err) { err = Math.Abs(implied - r) / r; guess = r; }
            }
            return string.Format(CultureInfo.InvariantCulture,
                "Sample rate looks wrong: with {0} Hz the mains hum appears at {1:F1} Hz instead of 50/60 Hz. " +
                "The recording is probably {2} Hz. Results below use {0} Hz anyway.", fs, bestF, guess);
        }

        static void Fft(double[] re, double[] im)
        {
            int n = re.Length;
            for (int i = 1, j = 0; i < n; i++)
            {
                int bit = n >> 1;
                for (; (j & bit) != 0; bit >>= 1) j ^= bit;
                j ^= bit;
                if (i < j) { double t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
            }
            for (int len = 2; len <= n; len <<= 1)
            {
                double ang = -2 * Math.PI / len;
                for (int i = 0; i < n; i += len)
                    for (int k = 0; k < len / 2; k++)
                    {
                        double wr = Math.Cos(ang * k), wi = Math.Sin(ang * k);
                        int a = i + k, b = i + k + len / 2;
                        double xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                        re[b] = re[a] - xr; im[b] = im[a] - xi;
                        re[a] += xr; im[a] += xi;
                    }
            }
        }

        // ---------- CSV ----------
        public static double[][] LoadCsv(string path)
        {
            var rows = new List<double[]>();
            foreach (var raw in File.ReadLines(path))
            {
                var line = raw.Trim('﻿', ' ', '\r');
                if (line.Length == 0) continue;
                var parts = line.Split(',');
                var r = new double[parts.Length];
                for (int i = 0; i < parts.Length; i++)
                    double.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out r[i]); // blank -> 0
                rows.Add(r);
            }
            return rows.ToArray();
        }

        static double Cell(double[] row, int col) => col < row.Length ? row[col] : 0;

        /// <summary>"D" -> 3, "3" -> 3 (0-based).</summary>
        public static int ColumnIndex(string c)
        {
            c = c.Trim();
            if (int.TryParse(c, out int num)) return num;
            int n = 0;
            foreach (char ch in c.ToUpperInvariant()) n = n * 26 + (ch - 'A' + 1);
            return n - 1;
        }

        // ---------- Butterworth band-pass (same design as scipy.signal.butter) ----------
        // Returns second-order sections: each row b0 b1 b2 a0 a1 a2.
        public static double[][] ButterBandpass(int order, double lowHz, double highHz, double fs)
        {
            const double fsd = 2.0; // scipy designs on a normalised fs = 2
            double wl = 2 * fsd * Math.Tan(Math.PI * (lowHz / (fs / 2)) / fsd);
            double wh = 2 * fsd * Math.Tan(Math.PI * (highHz / (fs / 2)) / fsd);
            double bw = wh - wl, wo = Math.Sqrt(wl * wh);

            var poles = new List<Complex>();
            for (int m = -order + 1; m < order; m += 2)
            {
                Complex p = -Complex.Exp(new Complex(0, Math.PI * m / (2.0 * order))) * (bw / 2);
                Complex root = Complex.Sqrt(p * p - wo * wo);
                poles.Add(p + root); poles.Add(p - root);
            }
            // Bilinear transform: analogue zeros at 0 map to +1, zeros at infinity to -1
            double fs2 = 2 * fsd;
            Complex gainDen = Complex.One;
            var zp = new List<Complex>();
            foreach (var p in poles) { zp.Add((fs2 + p) / (fs2 - p)); gainDen *= fs2 - p; }
            double k = (Math.Pow(bw, order) * Math.Pow(fs2, order) / gainDen).Real;

            var upper = zp.Where(p => p.Imaginary > 1e-12).ToList();
            if (upper.Count != order) throw new InvalidOperationException("Unexpected real poles; use an even filter order.");
            var sos = new double[order][];
            for (int i = 0; i < order; i++)
            {
                var p = upper[i];
                double g = i == 0 ? k : 1;
                sos[i] = new[] { g, 0, -g, 1, -2 * p.Real, p.Magnitude * p.Magnitude }; // zeros at +1 and -1
            }
            return sos;
        }

        // ---------- Zero-phase filtering (same as scipy.signal.sosfiltfilt, odd padding) ----------
        public static double[] SosFiltFilt(double[][] sos, double[] x)
        {
            int nSec = sos.Length;
            int padlen = 3 * (2 * nSec + 1);
            int n = x.Length;
            if (n <= padlen) throw new ArgumentException("Signal too short to filter.");
            var ext = new double[n + 2 * padlen];
            for (int i = 0; i < padlen; i++) ext[i] = 2 * x[0] - x[padlen - i];
            Array.Copy(x, 0, ext, padlen, n);
            for (int i = 0; i < padlen; i++) ext[padlen + n + i] = 2 * x[n - 1] - x[n - 2 - i];

            var zi = SosFiltZi(sos);
            var y = SosFilt(sos, ext, zi, ext[0]);
            Array.Reverse(y);
            y = SosFilt(sos, y, zi, y[0]);
            Array.Reverse(y);
            var outp = new double[n];
            Array.Copy(y, padlen, outp, 0, n);
            return outp;
        }

        static double[][] SosFiltZi(double[][] sos)
        {
            var zi = new double[sos.Length][];
            double scale = 1;
            for (int s = 0; s < sos.Length; s++)
            {
                double b0 = sos[s][0], b1 = sos[s][1], b2 = sos[s][2], a1 = sos[s][4], a2 = sos[s][5];
                // Solve [[1+a1, -1], [a2, 1]] z = [b1 - a1 b0, b2 - a2 b0]
                double r0 = b1 - a1 * b0, r1 = b2 - a2 * b0;
                double det = (1 + a1) + a2;
                double z0 = (r0 + r1) / det;
                double z1 = r1 - a2 * z0;
                zi[s] = new[] { scale * z0, scale * z1 };
                scale *= (b0 + b1 + b2) / (1 + a1 + a2);
            }
            return zi;
        }

        static double[] SosFilt(double[][] sos, double[] x, double[][] zi, double x0)
        {
            var y = (double[])x.Clone();
            for (int s = 0; s < sos.Length; s++)
            {
                double b0 = sos[s][0], b1 = sos[s][1], b2 = sos[s][2], a1 = sos[s][4], a2 = sos[s][5];
                double z0 = zi[s][0] * x0, z1 = zi[s][1] * x0;
                for (int i = 0; i < y.Length; i++)
                {
                    double xi = y[i];
                    double yi = b0 * xi + z0;
                    z0 = b1 * xi - a1 * yi + z1;
                    z1 = b2 * xi - a2 * yi;
                    y[i] = yi;
                }
            }
            return y;
        }

        // ---------- Shrinkage LDA ----------
        // Returns w such that w·x is larger for targets. Pooled covariance = prior-weighted
        // Ledoit-Wolf class covariances, as scikit-learn LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto').
        public static double[] TrainShrinkageLda(List<double[]> tgt, List<double[]> non)
        {
            int p = tgt[0].Length;
            double pri1 = (double)tgt.Count / (tgt.Count + non.Count);
            var c1 = LedoitWolfCov(tgt); var c0 = LedoitWolfCov(non);
            var S = new double[p, p];
            for (int i = 0; i < p; i++) for (int j = 0; j < p; j++) S[i, j] = pri1 * c1[i, j] + (1 - pri1) * c0[i, j];
            var m1 = Mean(tgt); var m0 = Mean(non);
            var d = new double[p];
            for (int i = 0; i < p; i++) d[i] = m1[i] - m0[i];
            return SolveSpd(S, d);
        }

        static double[] Mean(List<double[]> X)
        {
            var m = new double[X[0].Length];
            foreach (var r in X) for (int j = 0; j < m.Length; j++) m[j] += r[j];
            for (int j = 0; j < m.Length; j++) m[j] /= X.Count;
            return m;
        }

        static double[,] LedoitWolfCov(List<double[]> X)
        {
            int n = X.Count, p = X[0].Length;
            var mu = Mean(X);
            var sd = new double[p];
            foreach (var r in X) for (int j = 0; j < p; j++) sd[j] += (r[j] - mu[j]) * (r[j] - mu[j]);
            for (int j = 0; j < p; j++) { sd[j] = Math.Sqrt(sd[j] / n); if (sd[j] == 0) sd[j] = 1; }
            var Z = new double[n, p];
            for (int i = 0; i < n; i++) for (int j = 0; j < p; j++) Z[i, j] = (X[i][j] - mu[j]) / sd[j];

            var ztz = new double[p, p]; var z2tz2 = new double[p, p];
            for (int i = 0; i < n; i++)
                for (int a = 0; a < p; a++)
                {
                    double za = Z[i, a];
                    for (int b = 0; b < p; b++)
                    {
                        double zb = Z[i, b];
                        ztz[a, b] += za * zb;
                        z2tz2[a, b] += za * za * zb * zb;
                    }
                }
            double trace = 0, sumZtz2 = 0, betaRaw = 0;
            for (int a = 0; a < p; a++)
            {
                trace += ztz[a, a] / n;
                for (int b = 0; b < p; b++) { sumZtz2 += ztz[a, b] * ztz[a, b]; betaRaw += z2tz2[a, b]; }
            }
            double m = trace / p;
            double deltaRaw = sumZtz2 / ((double)n * n);
            double beta = (betaRaw / n - deltaRaw) / ((double)p * n);
            double delta = (deltaRaw - 2 * m * trace + p * m * m) / p;
            beta = Math.Min(beta, delta);
            double shrink = beta == 0 ? 0 : beta / delta;

            var C = new double[p, p];
            for (int a = 0; a < p; a++)
                for (int b = 0; b < p; b++)
                {
                    double v = (1 - shrink) * ztz[a, b] / n + (a == b ? shrink * m : 0);
                    C[a, b] = v * sd[a] * sd[b];
                }
            return C;
        }

        static double[] SolveSpd(double[,] A, double[] b)
        {
            int n = b.Length;
            var L = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= i; j++)
                {
                    double sum = A[i, j];
                    for (int k = 0; k < j; k++) sum -= L[i, k] * L[j, k];
                    if (i == j)
                    {
                        if (sum <= 0) throw new InvalidOperationException("Covariance is not positive definite.");
                        L[i, i] = Math.Sqrt(sum);
                    }
                    else L[i, j] = sum / L[j, j];
                }
            var y = new double[n];
            for (int i = 0; i < n; i++) { double s = b[i]; for (int k = 0; k < i; k++) s -= L[i, k] * y[k]; y[i] = s / L[i, i]; }
            var x = new double[n];
            for (int i = n - 1; i >= 0; i--) { double s = y[i]; for (int k = i + 1; k < n; k++) s -= L[k, i] * x[k]; x[i] = s / L[i, i]; }
            return x;
        }

        static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }

        // P(at least k correct out of n by guessing with probability p)
        static double BinomialTail(int k, int n, double p)
        {
            double total = 0;
            for (int i = k; i <= n; i++)
                total += Math.Exp(LogChoose(n, i) + i * Math.Log(p) + (n - i) * Math.Log(1 - p));
            return Math.Min(1, total);
        }

        static double LogChoose(int n, int k)
        {
            double s = 0;
            for (int i = 1; i <= k; i++) s += Math.Log(n - k + i) - Math.Log(i);
            return s;
        }
    }
}
