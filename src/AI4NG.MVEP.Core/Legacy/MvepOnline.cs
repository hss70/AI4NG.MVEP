// MvepOnline.cs
// C# port of the live mVEP system in the mVEPcode folder (onlineMVEP7_modifiedscope.m, started by
// startMVEP_RB.m / cdaqMVEP.m). No training: it uses a saved model (PM) exported to a small CSV.
//
// Two ways to use it:
//   - Live, in the game: create an MvepOnlineClassifier and call PushChunk with each block of new
//     EEG samples and the stimulus code that arrived with it. A non-zero return value is the
//     predicted target (1-5), exactly what MATLAB sent to Unity over UDP.
//   - Replay: MvepOnline.Replay runs a saved datMVEP (exported to CSV) through the same classifier
//     and compares with column 14, the predictions MATLAB actually made.
//
// Behaviour kept from the MATLAB code, because the saved models depend on it:
//   - data arrive in 13-sample chunks; the trigger code is stored on the last sample of its chunk;
//   - once 5 x numTrials triggers have arrived, it waits until 150 more samples' worth of chunks
//     have been counted down, then classifies using the first numTrials flashes of each stimulus;
//   - epoch samples beyond the newest data count as 0 (this is what reproduces MATLAB's output);
//   - the per-stimulus baseline is the mean of the first fs/5 samples over all its epochs;
//   - filter(Hd, X) on a channels x time x epochs array runs ACROSS CHANNELS, not along time;
//   - prediction = highest LDA score (lowest for ctype >= 4); triggers after it are dropped.
// Checked against Sub4Lap2.mat with Sub4Train.mat's model: 20 of 20 predictions identical.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace Mvep
{
    /// <summary>A saved PM: channels (1-based datMVEP columns), LDA weights for class 1 (bias first), ctype, fs.</summary>
    public class OnlineModel
    {
        public int[] Chan;
        public double[] Weights;
        public int CType = 1;
        public double Fs = 250;

        /// <summary>Reads the CSV written by export_pm: lines "chan,..", "ctype,..", "fs,..", "weights,..".</summary>
        public static OnlineModel Load(string path)
        {
            var m = new OnlineModel();
            foreach (var line in File.ReadAllLines(path))
            {
                var p = line.Split(',');
                if (p.Length < 2) continue;
                var v = p.Skip(1).Where(s => s.Trim().Length > 0)
                         .Select(s => double.Parse(s, CultureInfo.InvariantCulture)).ToArray();
                switch (p[0].Trim().ToLowerInvariant())
                {
                    case "chan": m.Chan = v.Select(x => (int)x).ToArray(); break;
                    case "ctype": m.CType = (int)v[0]; break;
                    case "fs": m.Fs = v[0]; break;
                    case "weights": m.Weights = v; break;
                }
            }
            if (m.Chan == null || m.Weights == null) throw new InvalidDataException("Model file needs chan and weights lines: " + path);
            if (m.Weights.Length != 1 + 9 * m.Chan.Length)
                throw new InvalidDataException($"Expected {1 + 9 * m.Chan.Length} weights for {m.Chan.Length} channels, got {m.Weights.Length}");
            return m;
        }
    }

    public class OnlineSettings
    {
        public int NumTrials = 5;                  // flashes per stimulus averaged (startMVEP_RB.m numTrials; Sub4 data used 5)
        public int ChunkSamples = 13;              // round(fs/20) samples per DAQ callback
        public bool FilterAcrossChannels = true;   // true = what MATLAB did; false = filter along time (the intended filter)
        public bool KaiserOnlyResample = false;    // false = standard resample (matches the 2016 recordings)
    }

    public class OnlinePrediction
    {
        public int Sample;          // 1-based sample (idx) at which MATLAB would send it
        public int Predicted;       // 1-5, 0 if every score was NaN
        public double[] Scores;     // one per stimulus
    }

    /// <summary>Stateful classifier, one instance per run. Feed it chunks as they arrive.</summary>
    public class MvepOnlineClassifier
    {
        readonly OnlineModel model;
        readonly OnlineSettings set;
        readonly int fs, pre, pst, totTrigs, avover, delay0;
        readonly double[][] sos;
        readonly List<double[]> eeg = new List<double[]>();   // only the model's channels
        readonly List<int> trig = new List<int>();
        int lastIdx, processDelay, dropped;
        const int Pi = 9;

        public MvepOnlineClassifier(OnlineModel model, OnlineSettings settings = null)
        {
            this.model = model;
            set = settings ?? new OnlineSettings();
            fs = (int)Math.Round(model.Fs);
            pre = (int)Math.Round(-fs * 0.2 + 1);
            pst = fs;
            totTrigs = set.NumTrials * 5;
            avover = totTrigs / 5;
            delay0 = (int)Math.Round(fs * 75 / 125.0, MidpointRounding.AwayFromZero);
            processDelay = delay0;
            sos = MvepOriginal.ButterLowpass(5, 10, fs);
        }

        public int SamplesReceived => eeg.Count + dropped;

        /// <summary>
        /// Adds one chunk. rows[i] are full datMVEP rows (model.Chan picks 1-based columns from them).
        /// code is the stimulus code (1-5, else 0) received with this chunk; it is stored on the chunk's last sample.
        /// Returns the prediction made at the end of this chunk, or null.
        /// </summary>
        public OnlinePrediction PushChunk(IList<double[]> rows, int code)
        {
            for (int i = 0; i < rows.Count; i++)
            {
                eeg.Add(model.Chan.Select(c => rows[i][c - 1]).ToArray());
                trig.Add(i == rows.Count - 1 && code >= 1 && code <= 5 ? code : 0);
            }
            return Step(rows.Count);
        }

        /// <summary>Same as PushChunk, but takes the trigger per row (used when replaying a recording).</summary>
        public OnlinePrediction PushRows(IList<double[]> rows, IList<int> codes)
        {
            for (int i = 0; i < rows.Count; i++)
            {
                eeg.Add(model.Chan.Select(c => rows[i][c - 1]).ToArray());
                trig.Add(codes[i]);
            }
            return Step(rows.Count);
        }

        OnlinePrediction Step(int chunk)
        {
            int idx = eeg.Count, n = idx - lastIdx;
            var TRIG = new int[5][];
            int overall = 0;
            for (int s = 1; s <= 5; s++)
            {
                // inline gettrigger: rising edges of the trigger masked to code s, threshold (max+min)/2
                double mx = 0, mn = 0;
                bool any = false;
                for (int i = 0; i < n; i++) if (trig[lastIdx + i] == s) { any = true; break; }
                if (any) mx = s;
                double th = (mx + mn) / 2;
                var t = new List<int>();
                for (int i = 1; i < n; i++)
                {
                    double a = trig[lastIdx + i - 1] == s ? s : 0, b = trig[lastIdx + i] == s ? s : 0;
                    if (Math.Sign(b - th) - Math.Sign(a - th) > 0) t.Add(i);   // 0-based position within the slice
                }
                TRIG[s - 1] = t.ToArray();
                overall += t.Count;
            }
            if (overall >= totTrigs) processDelay -= chunk;
            if (processDelay > 0) return null;

            var scores = new double[5];
            for (int j = 0; j < 5; j++) scores[j] = Score(TRIG[j], n);

            int best = 0;
            double bestVal = double.NaN;
            for (int j = 0; j < 5; j++)
            {
                if (double.IsNaN(scores[j])) continue;
                bool better = double.IsNaN(bestVal) || (model.CType < 4 ? scores[j] > bestVal : scores[j] < bestVal);
                if (better) { bestVal = scores[j]; best = j + 1; }
            }
            var result = new OnlinePrediction { Sample = idx + dropped, Predicted = best, Scores = scores };
            lastIdx = idx;
            processDelay = delay0;
            DropOld();
            return result;
        }

        /// <summary>
        /// Starts a new selection: forgets the triggers counted so far and restarts the countdown.
        /// Call it when the game cues a new trial, so stray flashes can't shift the count.
        /// </summary>
        public void ResetTrial()
        {
            lastIdx = eeg.Count;
            processDelay = delay0;
            DropOld();
        }

        // Samples before lastIdx are never read again (epoch samples outside the slice count as 0),
        // so dropping them keeps memory flat in a long live session without changing any result.
        void DropOld()
        {
            if (lastIdx == 0) return;
            eeg.RemoveRange(0, lastIdx);
            trig.RemoveRange(0, lastIdx);
            dropped += lastIdx;
            lastIdx = 0;
        }

        double Score(int[] trigs, int n)
        {
            int nc = model.Chan.Length, N = pst - pre + 1, ne = trigs.Length;
            if (ne == 0) return double.NaN;
            // X[epoch][chan][t]; samples outside the slice count as 0
            var X = new double[ne][][];
            for (int e = 0; e < ne; e++)
            {
                X[e] = new double[nc][];
                for (int c = 0; c < nc; c++)
                {
                    var v = new double[N];
                    for (int t = 0; t < N; t++)
                    {
                        int r = trigs[e] + pre + t;
                        v[t] = r >= 0 && r < n ? eeg[lastIdx + r][c] : 0;
                    }
                    X[e][c] = v;
                }
            }
            // baseline: one constant per channel, mean of the first fs/5 samples of all epochs
            int nb = (int)Math.Round(fs / 5.0, MidpointRounding.AwayFromZero);
            for (int c = 0; c < nc; c++)
            {
                double sum = 0;
                for (int e = 0; e < ne; e++) for (int t = 0; t < nb; t++) sum += X[e][c][t];
                double mch = sum / (ne * nb);
                for (int e = 0; e < ne; e++) for (int t = 0; t < N; t++) X[e][c][t] -= mch;
            }
            // filterone
            for (int e = 0; e < ne; e++)
            {
                if (set.FilterAcrossChannels)
                {
                    var col = new double[nc];
                    for (int t = 0; t < N; t++)
                    {
                        for (int c = 0; c < nc; c++) col[c] = X[e][c][t];
                        var y = MvepOriginal.LFilter(sos, col);
                        for (int c = 0; c < nc; c++) X[e][c][t] = y[c];
                    }
                }
                else for (int c = 0; c < nc; c++) X[e][c] = MvepOriginal.LFilter(sos, X[e][c]);
            }
            // first avover epochs: resample to 20 Hz, points 9..17 per channel, average
            var f = new double[Pi * nc];
            for (int k = 0; k < avover; k++)
            {
                if (k >= ne) return double.NaN;   // MATLAB would stop with an index error here
                for (int c = 0; c < nc; c++)
                {
                    var tw = MvepOriginal.Resample(X[k][c], 20, fs, set.KaiserOnlyResample);
                    for (int q = 0; q < Pi; q++) f[c * Pi + q] += tw[Pi - 1 + q] / avover;
                }
            }
            double s = model.Weights[0];
            for (int i = 0; i < f.Length; i++) s += model.Weights[i + 1] * f[i];
            return s;
        }
    }

    public class OnlineReplayResult
    {
        public List<OnlinePrediction> Predictions = new List<OnlinePrediction>();
        public List<int> MatlabPredictions = new List<int>();   // column 14 at the same samples, 0 if none
        public List<int> TrueTargets = new List<int>();         // from the label column, 0 if none
        public int Agree => Predictions.Zip(MatlabPredictions, (a, b) => a.Predicted == b ? 1 : 0).Sum();
        public int MatlabCount;
        public int Labelled => TrueTargets.Count(t => t > 0);
        public int Correct => Predictions.Zip(TrueTargets, (a, t) => t > 0 && a.Predicted == t ? 1 : 0).Sum();
        public bool MatchesMatlab => MatlabCount == 0 || Agree == Predictions.Count;

        public string Summary(string name)
        {
            var sb = new System.Text.StringBuilder();
            sb.Append($"{name}: {Predictions.Count} predictions");
            if (MatlabCount > 0) sb.Append($" (MATLAB made {MatlabCount}), {Agree} identical to MATLAB's predictions");
            if (Labelled > 0) sb.Append($". Correct vs target column: {Correct}/{Labelled} = {100.0 * Correct / Labelled:0.#}% (chance 20%)");
            sb.Append($"\nUnity  = [{string.Join(" ", Predictions.Select(p => p.Predicted))}]");
            if (MatlabCount > 0) sb.Append($"\nMATLAB = [{string.Join(" ", MatlabPredictions)}]");
            if (Labelled > 0) sb.Append($"\nTarget = [{string.Join(" ", TrueTargets)}]");
            return sb.ToString();
        }

        public void WriteCsv(string path)
        {
            using (var w = new StreamWriter(path))
            {
                w.WriteLine("n,sample,predicted,matlab,target,score1,score2,score3,score4,score5");
                for (int i = 0; i < Predictions.Count; i++)
                {
                    var p = Predictions[i];
                    w.WriteLine(string.Join(",", new[] { (i + 1).ToString(), p.Sample.ToString(), p.Predicted.ToString(), MatlabPredictions[i].ToString(), TrueTargets[i].ToString() }
                        .Concat(p.Scores.Select(x => x.ToString("R", CultureInfo.InvariantCulture)))));
                }
            }
        }
    }

    public static class MvepOnline
    {
        static int LastTrigger(double[][] rows, int from, int trigCol, int stimBase)
        {
            for (int i = from; i >= 0; i--) if (MvepTrainer.StimCode(rows[i][trigCol], stimBase) != 0) return i;
            return 0;
        }

        /// <summary>
        /// Replays a saved datMVEP (CSV, one row per sample) through the live classifier.
        /// trigCol / predCol are 0-based: with 12 EEG channels they are 12 (column 13) and 13 (column 14).
        /// predCol = -1: no MATLAB predictions. stimBase: codes stimBase+1..+5 are stimuli 1-5 (FlexEEG CSV: 10).
        /// labelCol: column with the true target once per trial (-1 = none); trials are split at gaps longer than trialGapSeconds.
        /// cueBase >= 0: targets come from cue codes cueBase+1..+5 in the trigger column, each cueing the next trial.
        /// </summary>
        public static OnlineReplayResult Replay(double[][] rows, OnlineModel model, OnlineSettings set = null,
                                                int trigCol = 12, int predCol = 13, int stimBase = 0,
                                                int labelCol = -1, double trialGapSeconds = 1.5, int cueBase = -1)
        {
            set = set ?? new OnlineSettings();
            var clf = new MvepOnlineClassifier(model, set);
            var res = new OnlineReplayResult();
            res.MatlabCount = predCol >= 0 && predCol < rows[0].Length ? rows.Count(r => r[predCol] != 0) : 0;
            var trials = labelCol >= 0 || cueBase >= 0
                ? MvepTrainer.FindTrials(rows, rows.Length, trigCol, stimBase, labelCol, trialGapSeconds * model.Fs, cueBase) : null;
            int chunk = set.ChunkSamples;
            for (int start = 0; start + chunk <= rows.Length; start += chunk)
            {
                var block = new ArraySegment<double[]>(rows, start, chunk);
                var codes = block.Select(r => MvepTrainer.StimCode(r[trigCol], stimBase)).ToArray();
                var p = clf.PushRows(block, codes);
                if (p == null) continue;
                res.Predictions.Add(p);
                res.MatlabPredictions.Add(predCol >= 0 && predCol < rows[p.Sample - 1].Length ? (int)rows[p.Sample - 1][predCol] : 0);
                res.TrueTargets.Add(trials != null ? trials.LabelAt(LastTrigger(rows, p.Sample - 1, trigCol, stimBase)) : 0);
            }
            return res;
        }
    }
}
