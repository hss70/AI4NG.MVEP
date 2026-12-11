// MvepTrainer.cs
// Trains a model (PM) for the live mVEP system from a training recording, the way Sub4Train's model was made,
// and saves it as a model CSV for MvepOnlineClassifier / MvepOnlineRunner.
//
// Recipe (reverse-engineered from Sub4Train.mat; reproduces its saved weights to 1e-10, channels [12 6 5], LOO 83.54%):
//   - training session = selections of FlashesPerStimulus x 5 flashes; the cued target cycles 1,2,3,4,5,1,... per selection
//     (pass TargetOrder to use a different cue list);
//   - per stimulus: epochs -0.2 s..+1.0 s around every flash, NO baseline correction;
//     target epochs = the flashes of that stimulus in selections where it was the target, repeated x4 (repmat);
//     non-target epochs = the first (4 x number of targets) of its other flashes;
//   - features (mvepfeaturesone): 10 Hz Butterworth, resample to 20 Hz, points 9..17 of each channel,
//     average consecutive groups of AvOver epochs. With several channels filter() runs across channels, as in MATLAB;
//   - channel selection: each channel alone, leave-one-out of target-vs-non-target (BioSig LD2), keep the best NumBestChannels;
//   - FlexEEG-style CSVs: set EegColumns, StimBase (codes base+1..base+5) and LabelColumn (true target once per trial);
//     trials are then found from gaps between flashes and the targets come from the label column;
//   - BioSig LD2 weights for the target class: w = C \ (m_target - M0), w0 = -M0.w,
//     where M0 is the midpoint of the class means and C the covariance of all feature vectors (divided by N).

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace Mvep
{
    public class TrainerSettings
    {
        public double Fs = 250;
        public int NumEegChannels = 12;            // EEG = columns 0..NumEegChannels-1 (datMVEP layout), unless EegColumns is set
        public int[] EegColumns = null;            // 0-based EEG columns; overrides NumEegChannels
        public int TrigColumn = 12;                // 0-based trigger column
        public int StimBase = 0;                   // codes StimBase+1..StimBase+5 are stimuli 1..5 (FlexEEG CSV: 10)
        public int LabelColumn = -1;               // 0-based column with the true target once per trial; -1 = cue order below
        public int CueBase = -1;                   // codes CueBase+1..+5 in the trigger column cue the next trial's target (game: 50); -1 = off
        public double TrialGapSeconds = 1.5;       // silence between flashes that starts a new trial (label column only)
        public int FlashesPerStimulus = 5;         // flashes of each stimulus per selection (numEachStimperRun)
        public int AvOver = 5;                     // epochs averaged per feature vector
        public int NumBestChannels = 3;
        public bool FilterAcrossChannels = true;   // true = MATLAB's behaviour (needed to reproduce saved models)
        public bool KaiserOnlyResample = false;    // false = standard resample (matches the 2016 models)
        public int[] TargetOrder = null;           // cued target per selection; null = 1,2,3,4,5 repeating
    }

    public class TrainResult
    {
        public OnlineModel Model;
        public double[] LooPerChannel;   // trainLOOACC per single channel (LOOmeanac)
        public double LooAccuracy;       // trainLOOACC2Class with the chosen channels (allACC(1)/100)
        public int Selections;
        public int[] TargetsUsed;

        public string Summary(string name) => string.Format(CultureInfo.InvariantCulture,
            "{0}: trained on {1} selections. Channels [{2}], leave-one-out target vs non-target {3:0.####}%\n" +
            "Per channel LOO: [{4}]",
            name, Selections, string.Join(" ", Model.Chan), 100 * LooAccuracy,
            string.Join(" ", LooPerChannel.Select(a => (100 * a).ToString("0.##", CultureInfo.InvariantCulture))));
    }

    public static class MvepTrainer
    {
        const int Pi = 9;

        public static TrainResult TrainFile(string csvPath, TrainerSettings s = null) =>
            Train(MvepPredictor.LoadCsv(csvPath), s);

        public static TrainResult Train(double[][] rows, TrainerSettings set = null)
        {
            set = set ?? new TrainerSettings();
            int fs = (int)Math.Round(set.Fs);
            int pre = (int)Math.Round(-fs * 0.2 + 1), pst = fs, N = pst - pre + 1;
            var eegCols = set.EegColumns ?? Enumerable.Range(0, set.NumEegChannels).ToArray();
            int nch = eegCols.Length, fl = set.FlashesPerStimulus;
            int n = rows.Length;
            while (n > 0 && rows[n - 1].All(v => v == 0)) n--;   // drop the unused tail of datMVEP
            var sos = MvepOriginal.ButterLowpass(5, 10, fs);

            // epochs per stimulus, split into target (x4) and non-target
            var targ = new List<double[][]>[5];     // [stim] list of epochs [chan][t]
            var non = new List<double[][]>[5];
            int selections = int.MaxValue;
            TrialInfo trials = set.LabelColumn >= 0 || set.CueBase >= 0
                ? FindTrials(rows, n, set.TrigColumn, set.StimBase, set.LabelColumn, set.TrialGapSeconds * fs, set.CueBase) : null;
            for (int j = 1; j <= 5; j++)
            {
                var trig = Triggers(rows, n, set.TrigColumn, set.StimBase, j);
                var isT = new bool[trig.Count];
                var use = new bool[trig.Count];
                if (trials == null)
                {
                    selections = Math.Min(selections, trig.Count / fl);
                    for (int e = 0; e < trig.Count; e++) { isT[e] = TargetOf(e / fl, set.TargetOrder) == j; use[e] = true; }
                }
                else
                {
                    selections = trials.Labels.Count(l => l > 0);
                    for (int e = 0; e < trig.Count; e++)
                    {
                        int lab = trials.LabelAt(trig[e]);
                        use[e] = lab > 0;              // flashes in unlabelled trials are left out
                        isT[e] = lab == j;
                    }
                }
                var X = trig.Select(t => Epoch(rows, n, t + pre, N, eegCols)).ToList();
                var t1 = X.Where((x, e) => isT[e]).ToList();
                var rep = Enumerable.Range(0, 4).SelectMany(_ => t1).ToList();
                targ[j - 1] = rep;
                non[j - 1] = X.Where((x, e) => use[e] && !isT[e]).Take(rep.Count).ToList();
            }

            if (targ.All(t => t.Count == 0))
                throw new InvalidDataException("No target flashes found: check the trigger column, stimulus code base and target labels.");

            // channel selection: each channel alone (filter along time)
            var looPer = new double[nch];
            for (int c = 0; c < nch; c++)
            {
                var (T, NT) = AvTrials(targ, non, new[] { c }, set, sos, fs);
                looPer[c] = Loo(T, NT);
            }
            var chan = Enumerable.Range(0, nch).OrderByDescending(c => looPer[c]).ThenBy(c => c)   // stable, as MATLAB sort
                                 .Take(set.NumBestChannels).ToArray();
            var (Tf, Nf) = AvTrials(targ, non, chan, set, sos, fs);
            var w = Ld2(Tf, Nf, -1);

            return new TrainResult
            {
                Model = new OnlineModel { Chan = chan.Select(c => eegCols[c] + 1).ToArray(), Weights = w, CType = 1, Fs = fs },
                LooPerChannel = looPer,
                LooAccuracy = Loo(Tf, Nf),
                Selections = selections,
                TargetsUsed = trials != null ? trials.Labels.Where(l => l > 0).ToArray()
                            : Enumerable.Range(0, selections).Select(k => TargetOf(k, set.TargetOrder)).ToArray(),
            };
        }

        static int TargetOf(int selection, int[] order) =>
            order != null ? (selection < order.Length ? order[selection] : 0) : selection % 5 + 1;

        /// <summary>Stimulus 1-5 coded in a cell, or 0.</summary>
        public static int StimCode(double v, int stimBase)
        {
            if (double.IsNaN(v)) return 0;
            int c = (int)Math.Round(v) - stimBase;
            return c >= 1 && c <= 5 && Math.Abs(v - Math.Round(v)) < 1e-9 ? c : 0;
        }

        // BioSig gettrigger: first sample (0-based) of each pulse of this code
        static List<int> Triggers(double[][] rows, int n, int col, int stimBase, int code)
        {
            var t = new List<int>();
            for (int i = 1; i < n; i++)
                if (StimCode(rows[i][col], stimBase) == code && StimCode(rows[i - 1][col], stimBase) != code) t.Add(i);
            return t;
        }

        /// <summary>Trials found from gaps between flashes, each with the label marker nearest to it (0 = none).</summary>
        public class TrialInfo
        {
            public List<int> Start = new List<int>(), End = new List<int>(), Labels = new List<int>();
            /// <summary>Label of the trial holding (or last started before) this sample.</summary>
            public int LabelAt(int sample)
            {
                int k = -1;
                for (int i = 0; i < Start.Count && Start[i] <= sample; i++) k = i;
                return k >= 0 ? Labels[k] : 0;
            }
        }

        /// <summary>
        /// labelCol: column with the true target once per trial (assigned to the nearest trial).
        /// cueBase >= 0: instead, codes cueBase+1..+5 in the trigger column cue the target of the next trial.
        /// </summary>
        public static TrialInfo FindTrials(double[][] rows, int n, int trigCol, int stimBase, int labelCol, double gapSamples,
                                           int cueBase = -1)
        {
            var info = new TrialInfo();
            int last = -1;
            for (int i = 0; i < n; i++)
            {
                if (StimCode(rows[i][trigCol], stimBase) == 0) continue;
                if (last < 0 || i - last > gapSamples) { info.Start.Add(i); info.End.Add(i); info.Labels.Add(0); }
                info.End[info.End.Count - 1] = i;
                last = i;
            }
            if (cueBase >= 0)
            {
                for (int i = 0; i < n; i++)
                {
                    int cue = StimCode(rows[i][trigCol], cueBase);
                    if (cue == 0) continue;
                    int k = info.Start.FindIndex(s => s > i);
                    if (k >= 0 && info.Labels[k] == 0) info.Labels[k] = cue;
                }
                return info;
            }
            if (labelCol < 0) return info;
            for (int i = 0; i < n; i++)
            {
                int lab = labelCol < rows[i].Length ? StimCode(rows[i][labelCol], 0) : 0;
                if (lab == 0 || info.Start.Count == 0) continue;
                int best = 0; double bd = double.MaxValue;
                for (int k = 0; k < info.Start.Count; k++)
                {
                    double d = i < info.Start[k] ? info.Start[k] - i : i > info.End[k] ? i - info.End[k] : 0;
                    if (d < bd) { bd = d; best = k; }
                }
                if (info.Labels[best] == 0) info.Labels[best] = lab;
            }
            return info;
        }

        static double[][] Epoch(double[][] rows, int n, int start, int N, int[] cols)
        {
            var e = new double[cols.Length][];
            for (int c = 0; c < cols.Length; c++)
            {
                e[c] = new double[N];
                for (int k = 0; k < N; k++) { int r = start + k; e[c][k] = r >= 0 && r < n ? rows[r][cols[c]] : 0; }
            }
            return e;
        }

        // mvepfeaturesone: features of every epoch, then averages of consecutive groups; targets of all stimuli, then non-targets
        static (List<double[]>, List<double[]>) AvTrials(List<double[][]>[] targ, List<double[][]>[] non, int[] chan,
                                                         TrainerSettings set, double[][] sos, int fs)
        {
            var T = new List<double[]>(); var NT = new List<double[]>();
            for (int j = 0; j < 5; j++)
            {
                T.AddRange(Average(targ[j].Select(e => Features(e, chan, set, sos, fs)).ToList(), set.AvOver));
                NT.AddRange(Average(non[j].Select(e => Features(e, chan, set, sos, fs)).ToList(), set.AvOver));
            }
            return (T, NT);
        }


        static double[] Features(double[][] epoch, int[] chan, TrainerSettings set, double[][] sos, int fs)
        {
            int nc = chan.Length, N = epoch[0].Length;
            var x = chan.Select(c => (double[])epoch[c].Clone()).ToArray();
            if (nc > 1 && set.FilterAcrossChannels)
            {
                var col = new double[nc];
                for (int t = 0; t < N; t++)
                {
                    for (int c = 0; c < nc; c++) col[c] = x[c][t];
                    var y = MvepOriginal.LFilter(sos, col);
                    for (int c = 0; c < nc; c++) x[c][t] = y[c];
                }
            }
            else for (int c = 0; c < nc; c++) x[c] = MvepOriginal.LFilter(sos, x[c]);
            var f = new double[Pi * nc];
            for (int c = 0; c < nc; c++)
            {
                var tw = MvepOriginal.Resample(x[c], 20, fs, set.KaiserOnlyResample);
                Array.Copy(tw, Pi - 1, f, c * Pi, Pi);
            }
            return f;
        }

        static List<double[]> Average(List<double[]> F, int av)
        {
            var o = new List<double[]>();
            for (int i = 0; i + av <= F.Count; i += av)
            {
                var m = new double[F[i].Length];
                for (int k = 0; k < av; k++) for (int d = 0; d < m.Length; d++) m[d] += F[i + k][d];
                for (int d = 0; d < m.Length; d++) m[d] /= av;
                o.Add(m);
            }
            return o;
        }

        // BioSig train_sc 'LD2' (two classes), weights of class 1; skip = index left out of both classes (-1 = none)
        static double[] Ld2(List<double[]> T, List<double[]> NT, int skip)
        {
            int d = T[0].Length;
            var m1 = new double[d]; var m2 = new double[d]; int n1 = 0, n2 = 0;
            for (int i = 0; i < T.Count; i++) if (i != skip) { Add(m1, T[i]); n1++; }
            for (int i = 0; i < NT.Count; i++) if (i != skip) { Add(m2, NT[i]); n2++; }
            for (int k = 0; k < d; k++) { m1[k] /= n1; m2[k] /= n2; }
            var M0 = new double[d]; var all = new double[d];
            for (int k = 0; k < d; k++) { M0[k] = (m1[k] + m2[k]) / 2; all[k] = (m1[k] * n1 + m2[k] * n2) / (n1 + n2); }
            var C = new double[d, d];
            for (int i = 0; i < T.Count; i++) if (i != skip) AddOuter(C, T[i], all);
            for (int i = 0; i < NT.Count; i++) if (i != skip) AddOuter(C, NT[i], all);
            for (int a = 0; a < d; a++) for (int b = 0; b < d; b++) C[a, b] /= n1 + n2;
            var diff = new double[d];
            for (int k = 0; k < d; k++) diff[k] = m1[k] - M0[k];
            var w = MvepOriginal.Solve(C, diff);
            double w0 = 0;
            for (int k = 0; k < d; k++) w0 -= M0[k] * w[k];
            return new[] { w0 }.Concat(w).ToArray();
        }

        static void AddOuter(double[,] C, double[] v, double[] mean)
        {
            int d = v.Length;
            for (int a = 0; a < d; a++) { double va = v[a] - mean[a]; for (int b = 0; b < d; b++) C[a, b] += va * (v[b] - mean[b]); }
        }

        static void Add(double[] a, double[] b) { for (int k = 0; k < a.Length; k++) a[k] += b[k]; }

        static double Score(double[] w, double[] x) { double s = w[0]; for (int k = 0; k < x.Length; k++) s += w[k + 1] * x[k]; return s; }

        // leave-one-out as the script: fold k holds out target k and non-target k
        static double Loo(List<double[]> T, List<double[]> NT)
        {
            int n = Math.Min(T.Count, NT.Count), ok = 0;
            for (int k = 0; k < n; k++)
            {
                var w = Ld2(T, NT, k);
                if (Score(w, T[k]) > 0) ok++;
                if (Score(w, NT[k]) <= 0) ok++;
            }
            return ok / (2.0 * n);
        }
    }

    public static class OnlineModelIO
    {
        /// <summary>Writes a model CSV in the format OnlineModel.Load reads.</summary>
        public static void Save(this OnlineModel m, string path, double? looAccuracy = null)
        {
            var ci = CultureInfo.InvariantCulture;
            using (var w = new StreamWriter(path))
            {
                w.WriteLine("chan," + string.Join(",", m.Chan));
                w.WriteLine("ctype," + m.CType);
                w.WriteLine("fs," + m.Fs.ToString(ci));
                w.WriteLine("weights," + string.Join(",", m.Weights.Select(x => x.ToString("R", ci))));
                if (looAccuracy.HasValue) w.WriteLine("looacc," + (100 * looAccuracy.Value).ToString("R", ci));
            }
        }
    }
}
