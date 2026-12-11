// MvepOriginal.cs
// Step-by-step C# port of mVEP_optimise_nosplit_flexEEG_2026v_basic.m + mvepfeaturesone.m
// (BioSig gettrigger / trigg / train_sc+test_sc 'LD2'), so Unity reproduces the MATLAB
// numbers, including allACC = [trainLOOACC2Class, trainACC5classNosplit] * 100.
//
// It deliberately keeps the original script's behaviour, including its quirks:
//   - only the first 5 flashes of each stimulus are labelled as targets, repeated x4;
//   - the best single channel is picked by leave-one-out on that training data;
//   - the "online" 5-class test re-runs over the same recording, with fss = 125 hard-coded;
//   - without a label column, the expected targets are assumed to be 1,2,3,4,5,1,2,... (onlineclass).
// Two changes so it also runs on files the script would choke on: when the CSV has a target column,
// target examples come from the first trial labelled j (not "trial j") and scoring uses that column;
// and a stimulus with fewer than 5 flashes in an online trial is averaged over the flashes it has.
//
// KaiserOnlyResample: on the MATLAB install this was matched against, resample()'s
// anti-alias filter came out as a plain Kaiser window (its sinc term was flat, most likely
// because another toolbox shadows firls or sinc). true reproduces that machine's output
// ([77.5 33.33] on Damien4). false uses MathWorks' documented filter, which gives [95 93.33].

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;

namespace Mvep
{
    public class OriginalResult
    {
        public double TrainLooAcc2Class;          // allACC(1) / 100
        public double TrainAcc5ClassNosplit;      // allACC(2) / 100
        public double[] AllAcc => new[] { 100 * TrainLooAcc2Class, 100 * TrainAcc5ClassNosplit };
        public double[] LooMeanAccPerChannel;     // LOOmeanac
        public int BestChannel;                   // PM.chan (1-based, like MATLAB)
        public List<int> ViewStimulusRecord = new List<int>();
        public List<int> Expected = new List<int>();   // onlineclass(1:numel(ViewStimulusRecord))
        public List<double[]> Scores = new List<double[]>();
        public List<int> TrialEndSample = new List<int>();
        public bool UsedLabelColumn;              // expected targets came from the label column

        public string Summary(string name) => string.Format(CultureInfo.InvariantCulture,
            "{0} (original MATLAB method): allACC = [{1:0.####} {2:0.####}], LOOmeanac = [{3}], best channel {4}\n" +
            "ViewStimulusRecord = [{5}]\nexpected           = [{6}]",
            name, AllAcc[0], AllAcc[1],
            string.Join(" ", LooMeanAccPerChannel.Select(v => v.ToString("0.####", CultureInfo.InvariantCulture))),
            BestChannel, string.Join(" ", ViewStimulusRecord), string.Join(" ", Expected));

        public void WriteCsv(string path)
        {
            var sb = new StringBuilder("trial,end_sample,expected_target,predicted_target,correct,score_stim1,score_stim2,score_stim3,score_stim4,score_stim5\n");
            for (int k = 0; k < ViewStimulusRecord.Count; k++)
            {
                sb.Append(string.Format(CultureInfo.InvariantCulture, "{0},{1},{2},{3},{4}", k + 1, TrialEndSample[k],
                    Expected[k], ViewStimulusRecord[k], ViewStimulusRecord[k] == Expected[k] ? 1 : 0));
                foreach (var s in Scores[k]) sb.Append(string.Format(CultureInfo.InvariantCulture, ",{0:G6}", s));
                sb.Append('\n');
            }
            File.WriteAllText(path, sb.ToString());
        }
    }

    public static class MvepOriginal
    {
        const int NumStim = 5, NumChannels = 5, AvOver = 5, NumTargsPerRun = 150, Pi = 9, Pe = 8, TwentyP = 20, Fss = 125;

        public static OriginalResult RunFile(string csvPath, MvepSettings s, bool kaiserOnlyResample = true) =>
            Run(MvepPredictor.LoadCsv(csvPath), s, kaiserOnlyResample);

        public static OriginalResult Run(double[][] rows, MvepSettings set, bool kaiserOnly = true)
        {
            int fs = (int)Math.Round(set.SampleRate);
            int n = rows.Length;
            // datMVEP: 5 EEG channels + trigger channel holding 1..5 on flash samples
            var dat = new double[n][];
            for (int i = 0; i < n; i++)
            {
                var r = new double[NumChannels + 1];
                for (int c = 0; c < NumChannels; c++) r[c] = Cell(rows[i], set.EegColumns[c]);
                int code = (int)Math.Round(Cell(rows[i], set.StimColumn)) - set.StimBase;
                r[NumChannels] = code >= 1 && code <= NumStim ? code : 0;
                dat[i] = r;
            }
            int trigCh = NumChannels;

            // Trials (bursts of flashes) and their target from the label column, when the file has one.
            // With labels, target epochs come from the first trial labelled j and scoring uses the labels;
            // without, the script's assumption (trial k has target ((k-1) mod 5)+1) is used.
            var trialSpans = new List<(int start, int end, int label)>();
            int labelMargin = 0;
            {
                var flashes = new List<int>();
                for (int i = 0; i < n; i++)
                    if (dat[i][NumChannels] > 0 && (i == 0 || dat[i - 1][NumChannels] != dat[i][NumChannels])) flashes.Add(i);
                // Trial breaks = the largest gaps between flashes, one fewer than (flashes / 25) trials.
                // Counting samples rather than seconds keeps this right even when the sample rate is set wrong
                // (the unmodified script runs Damien4, really 125 Hz, at fs = 250).
                var gaps = flashes.Skip(1).Select((f, i) => f - flashes[i]).OrderByDescending(g => g).ToList();
                int nTrials = Math.Max(1, (int)Math.Round(flashes.Count / (double)(NumStim * AvOver)));
                double gapThreshold = nTrials > 1 && gaps.Count >= nTrials ? (gaps[nTrials - 2] + gaps[nTrials - 1]) / 2.0 : double.MaxValue;
                labelMargin = (int)Math.Min(set.LabelMarginSeconds * fs, gapThreshold / 2);
                int a = 0;
                for (int i = 1; i <= flashes.Count; i++)
                    if (i == flashes.Count || flashes[i] - flashes[i - 1] > gapThreshold)
                    {
                        int st0 = flashes[a], en0 = flashes[i - 1], lab = 0;
                        if (set.LabelColumn >= 0)
                            for (int r = Math.Max(0, st0 - labelMargin); r <= Math.Min(n - 1, en0 + labelMargin); r++)
                            {
                                int v = (int)Math.Round(Cell(rows[r], set.LabelColumn));
                                if (v >= 1 && v <= NumStim) { lab = v; break; }
                            }
                        trialSpans.Add((st0, en0, lab));
                        a = i;
                    }
            }
            bool useLabels = trialSpans.Any(t => t.label > 0);
            int margin = labelMargin;
            Func<int, int> LabelAt = sample =>
            {
                foreach (var t in trialSpans) if (sample >= t.start - margin && sample <= t.end + margin) return t.label;
                return 0;
            };
            int PRE = (int)Math.Round(-fs * 0.2 + 1), PST = fs;
            var res = new OriginalResult();
            var sos = ButterLowpass(5, 10, fs);

            // ---- Offline: epochs per stimulus, targets = first 5 epochs of stimulus j in block j ----
            var trainTargRep = new double[NumStim][][][]; // [j][epoch][chan][t]
            var trainNonTarg = new double[NumStim][][][];
            for (int j = 1; j <= NumStim; j++)
            {
                var trig = GetTrigger(dat, n, trigCh, j);
                var X3D = Trigg(dat, n, trig, PRE, PST); // [epoch][chan][t]
                int numStimNonStim = X3D.Length;
                int[] S;
                if (useLabels)
                {
                    var first = trialSpans.FirstOrDefault(t => t.label == j);
                    if (first.label != j) throw new InvalidDataException($"No trial is labelled with target {j}, so the original method has no target examples for it.");
                    S = Enumerable.Range(0, trig.Length).Where(m => trig[m] >= first.start && trig[m] <= first.end).ToArray();
                }
                else
                {
                    int st = 1 + (j - 1) * NumStim, ed = 5 + (j - 1) * 5;  // ed = 5:150:numStimNonStim, first element
                    if (ed > numStimNonStim) throw new InvalidDataException($"Stimulus {j} has only {numStimNonStim} flashes; the original method needs at least {ed}.");
                    S = Enumerable.Range(st, ed - st + 1).Select(v => v - 1).ToArray();
                }
                var notS = Enumerable.Range(0, numStimNonStim).Where(v => !S.Contains(v)).ToArray();

                // Baseline correction: one constant per channel (mean of first fs/5 samples over all epochs)
                int nb = (int)Math.Round(fs / 5.0, MidpointRounding.AwayFromZero);
                for (int u = 0; u < NumChannels; u++)
                {
                    double sum = 0;
                    foreach (var ep in X3D) for (int t = 0; t < nb; t++) sum += ep[u][t];
                    double m = sum / (nb * X3D.Length);
                    foreach (var ep in X3D) for (int t = 0; t < ep[u].Length; t++) ep[u][t] -= m;
                }
                var targ = S.Select(v => X3D[v]).ToArray();
                var rep = Enumerable.Range(0, 4).SelectMany(_ => targ).ToArray();   // repmat(...,[1,1,4])
                int nonTargTrialsPerClass = rep.Length;
                if (notS.Length < nonTargTrialsPerClass) throw new InvalidDataException("Not enough non-target flashes.");
                trainTargRep[j - 1] = rep;
                trainNonTarg[j - 1] = notS.Take(nonTargTrialsPerClass).Select(v => X3D[v]).ToArray();
            }

            // ---- Pick the best channel by LDA leave-one-out ----
            res.LooMeanAccPerChannel = new double[NumChannels];
            for (int ch = 0; ch < NumChannels; ch++)
                res.LooMeanAccPerChannel[ch] = LooAccuracy(Features(trainTargRep, trainNonTarg, ch, fs, sos, kaiserOnly));
            int best = Enumerable.Range(0, NumChannels).OrderByDescending(c => res.LooMeanAccPerChannel[c]).ThenBy(c => c).First();
            res.BestChannel = best + 1;
            var av = Features(trainTargRep, trainNonTarg, best, fs, sos, kaiserOnly);
            res.TrainLooAcc2Class = LooAccuracy(av);
            int half = av.Count / 2;
            var lda = Ld2.Train(av.Take(half).ToList(), av.Skip(half).ToList());

            // ---- "Online" simulation, as in the script (fss = 125 samples per step) ----
            var sa = new List<double[]>(n);
            for (int i = 0; i < n; i++) sa.Add(new double[NumChannels + 1]);
            int idx = 1, featureStart = Pi - 1;
            int saBase = 500 - Fss - 1;   // recording sample held in sa[0]
            for (int times = 500; times <= n; times += Fss)
            {
                for (int k = 0; k <= Fss; k++)
                {
                    int row = idx + k - 1;
                    while (sa.Count <= row) sa.Add(new double[NumChannels + 1]);
                    sa[row] = (double[])dat[times - Fss + k - 1].Clone();
                }
                idx += Fss;
                var TRIG = new int[NumStim][];
                int overall = 0;
                for (int i = 1; i <= NumStim; i++) { TRIG[i - 1] = GetTrigger(sa, idx, trigCh, i); overall += TRIG[i - 1].Length; }
                if (overall < NumStim * AvOver) continue;

                int len = Math.Min(idx + fs + 1000, sa.Count);
                var cl = new double[NumStim];
                var used = new List<int>();
                for (int j = 0; j < NumStim; j++)
                {
                    var X3D = Trigg(sa, len, TRIG[j], PRE, PST);
                    // MATLAB would stop with an index error when a stimulus has fewer than 5 flashes
                    // (e.g. a dropped marker); average the ones there are instead.
                    int nUse = Math.Min(AvOver, X3D.Length);
                    if (nUse == 0) { cl[j] = double.NegativeInfinity; continue; }
                    var avg = new double[Pe + 1];
                    for (int k = 0; k < nUse; k++)
                    {
                        var tw = Resample(LFilter(sos, X3D[k][best]), TwentyP, fs, kaiserOnly);
                        for (int f = 0; f <= Pe; f++) avg[f] += tw[featureStart + f] / nUse;
                        used.Add(TRIG[j][k] + saBase);
                    }
                    cl[j] = lda.Score(avg);
                }
                int pick = 0;
                for (int j = 1; j < NumStim; j++) if (cl[j] > cl[pick]) pick = j;
                res.ViewStimulusRecord.Add(pick + 1);
                res.Scores.Add(cl);
                res.TrialEndSample.Add(times);
                if (useLabels) { used.Sort(); res.Expected.Add(used.Count > 0 ? LabelAt(used[used.Count / 2]) : 0); }
                else res.Expected.Add((res.ViewStimulusRecord.Count - 1) % NumStim + 1);   // onlineclass = repmat(1:5,1,18)
                sa.RemoveRange(0, Math.Min(idx, sa.Count));
                saBase = times - 1;
                idx = 1;
            }

            // ---- Accuracy checks ----
            int L = res.ViewStimulusRecord.Count;
            res.UsedLabelColumn = useLabels;
            if (useLabels)
            {
                var lab = Enumerable.Range(0, L).Where(k => res.Expected[k] > 0).ToList();
                res.TrainAcc5ClassNosplit = lab.Count == 0 ? double.NaN : lab.Count(k => res.ViewStimulusRecord[k] == res.Expected[k]) / (double)lab.Count;
            }
            else if (L > 0)   // first and second halves scored separately, then averaged, as in the script
            {
                int h1 = L / 2;
                double a1 = Enumerable.Range(0, h1).Count(k => res.ViewStimulusRecord[k] == res.Expected[k]) / (L / 2.0);
                double a2 = Enumerable.Range(h1, L - h1).Count(k => res.ViewStimulusRecord[k] == res.Expected[k]) / (L / 2.0);
                res.TrainAcc5ClassNosplit = (a1 + a2) / 2;
            }
            return res;
        }

        static double Cell(double[] row, int col) => col < row.Length ? row[col] : 0;

        // mvepfeaturesone: filter, resample to 20 Hz, points pi..pi+8, average in blocks of 5.
        // Returns 40 vectors: 20 target averages (4 per stimulus) then 20 non-target averages.
        static List<double[]> Features(double[][][][] stim, double[][][][] nonstim, int ch, int fs, double[][] sos, bool kaiserOnly)
        {
            var targ = new List<double[]>(); var non = new List<double[]>();
            for (int j = 0; j < NumStim; j++)
            {
                int noTr = stim[j].Length;
                var T = new double[noTr][]; var N = new double[noTr][];
                for (int s = 0; s < noTr; s++)
                {
                    T[s] = Resample(LFilter(sos, stim[j][s][ch]), TwentyP, fs, kaiserOnly).Skip(Pi - 1).Take(Pe + 1).ToArray();
                    N[s] = Resample(LFilter(sos, nonstim[j][s][ch]), TwentyP, fs, kaiserOnly).Skip(Pi - 1).Take(Pe + 1).ToArray();
                }
                for (int i = 0; i + AvOver <= noTr; i += AvOver)
                {
                    targ.Add(Mean(T, i, AvOver));
                    non.Add(Mean(N, i, AvOver));
                }
            }
            return targ.Concat(non).ToList();
        }

        static double[] Mean(double[][] v, int start, int count)
        {
            var m = new double[v[start].Length];
            for (int i = start; i < start + count; i++) for (int f = 0; f < m.Length; f++) m[f] += v[i][f] / count;
            return m;
        }

        // Leave-one-out exactly as the script: fold k tests target k and non-target k.
        static double LooAccuracy(List<double[]> av)
        {
            int tpc = av.Count / 2;
            double acc = 0;
            for (int loo = 0; loo < tpc; loo++)
            {
                var t = av.Take(tpc).Where((_, i) => i != loo).ToList();
                var nt = av.Skip(tpc).Where((_, i) => i != loo).ToList();
                var m = Ld2.Train(t, nt);
                int ok = 0;
                if (m.Score(av[loo]) >= 0) ok++;            // class 1 wins ties, as max() does
                if (m.Score(av[tpc + loo]) < 0) ok++;
                acc += ok / 2.0;
            }
            return acc / tpc;
        }

        // BioSig 'LD2' for two classes: w = (C1+C2)\(m1-m2)*2, offset at the class-mean midpoint.
        class Ld2
        {
            double[] w, m0;
            public static Ld2 Train(List<double[]> c1, List<double[]> c2)
            {
                int p = c1[0].Length;
                var m1 = MeanOf(c1); var m2 = MeanOf(c2);
                var S = new double[p, p];
                AddCov(S, c1, m1); AddCov(S, c2, m2);
                var d = new double[p];
                for (int i = 0; i < p; i++) d[i] = 2 * (m1[i] - m2[i]);
                return new Ld2 { w = Solve(S, d), m0 = m1.Zip(m2, (a, b) => (a + b) / 2).ToArray() };
            }
            public double Score(double[] x) { double s = 0; for (int i = 0; i < w.Length; i++) s += (x[i] - m0[i]) * w[i]; return s; }

            static double[] MeanOf(List<double[]> X)
            {
                var m = new double[X[0].Length];
                foreach (var r in X) for (int i = 0; i < m.Length; i++) m[i] += r[i] / X.Count;
                return m;
            }
            static void AddCov(double[,] S, List<double[]> X, double[] m)   // population covariance (divide by N)
            {
                int p = m.Length;
                foreach (var r in X) for (int a = 0; a < p; a++) for (int b = 0; b < p; b++) S[a, b] += (r[a] - m[a]) * (r[b] - m[b]) / X.Count;
            }
        }

        internal static double[] Solve(double[,] A0, double[] b0)   // Gaussian elimination, partial pivoting
        {
            int n = b0.Length; var A = (double[,])A0.Clone(); var b = (double[])b0.Clone();
            for (int c = 0; c < n; c++)
            {
                int piv = c;
                for (int r = c + 1; r < n; r++) if (Math.Abs(A[r, c]) > Math.Abs(A[piv, c])) piv = r;
                if (piv != c) { for (int k = 0; k < n; k++) { var t = A[c, k]; A[c, k] = A[piv, k]; A[piv, k] = t; } var tb = b[c]; b[c] = b[piv]; b[piv] = tb; }
                for (int r = c + 1; r < n; r++)
                {
                    double f = A[r, c] / A[c, c];
                    for (int k = c; k < n; k++) A[r, k] -= f * A[c, k];
                    b[r] -= f * b[c];
                }
            }
            var x = new double[n];
            for (int r = n - 1; r >= 0; r--) { double s = b[r]; for (int k = r + 1; k < n; k++) s -= A[r, k] * x[k]; x[r] = s / A[r, r]; }
            return x;
        }

        // BioSig gettrigger on the trigger channel masked to one code: rising edges above (max+min)/2
        static int[] GetTrigger(IList<double[]> data, int length, int ch, int code)
        {
            double mx = double.MinValue, mn = double.MaxValue;
            for (int i = 0; i < length; i++) { double v = data[i][ch] == code ? code : 0; if (v > mx) mx = v; if (v < mn) mn = v; }
            double th = (mx + mn) / 2;
            var trig = new List<int>();
            for (int i = 1; i < length; i++)
            {
                double a = data[i - 1][ch] == code ? code : 0, b = data[i][ch] == code ? code : 0;
                if (Math.Sign(b - th) - Math.Sign(a - th) > 0) trig.Add(i);   // 0-based index of the first sample of the pulse
            }
            return trig.ToArray();
        }

        // BioSig trigg: epochs [t+pre, t+post] of every channel; samples outside the data are NaN
        static double[][][] Trigg(IList<double[]> data, int length, int[] trig, int pre, int post)
        {
            int N = post - pre + 1, nc = data[0].Length;
            var X = new double[trig.Length][][];
            for (int m = 0; m < trig.Length; m++)
            {
                X[m] = new double[nc][];
                for (int c = 0; c < nc; c++)
                {
                    var e = new double[N];
                    for (int t = 0; t < N; t++) { int r = trig[m] + pre + t; e[t] = r >= 0 && r < length ? data[r][c] : double.NaN; }
                    X[m][c] = e;
                }
            }
            return X;
        }

        // ---- filterone: 5th-order Butterworth low-pass, 10 Hz, zero initial state (MATLAB filter) ----
        internal static double[][] ButterLowpass(int order, double fc, double fs)
        {
            double fs2 = 4.0, wc = fs2 * Math.Tan(Math.PI * (fc / (fs / 2)) / 2);
            var poles = new List<Complex>();
            for (int m = -order + 1; m < order; m += 2)
                poles.Add(-Complex.Exp(new Complex(0, Math.PI * m / (2.0 * order))) * wc);
            Complex den = Complex.One;
            var zp = poles.Select(p => { den *= fs2 - p; return (fs2 + p) / (fs2 - p); }).ToList();
            double k = (Math.Pow(wc, order) / den).Real;
            var sections = new List<double[]>();
            foreach (var p in zp.Where(p => p.Imaginary > 1e-12))
                sections.Add(new[] { 1.0, 2, 1, 1, -2 * p.Real, p.Magnitude * p.Magnitude });
            foreach (var p in zp.Where(p => Math.Abs(p.Imaginary) <= 1e-12))
                sections.Add(new[] { 1.0, 1, 0, 1, -p.Real, 0 });
            for (int i = 0; i < 3; i++) sections[0][i] *= k;
            return sections.ToArray();
        }

        internal static double[] LFilter(double[][] sos, double[] x)
        {
            var y = (double[])x.Clone();
            foreach (var s in sos)
            {
                double z0 = 0, z1 = 0;
                for (int i = 0; i < y.Length; i++)
                {
                    double xi = y[i], yi = s[0] * xi + z0;
                    z0 = s[1] * xi - s[4] * yi + z1;
                    z1 = s[2] * xi - s[5] * yi;
                    y[i] = yi;
                }
            }
            return y;
        }

        // ---- MATLAB resample(x, p, q): Kaiser-windowed FIR (n = 10, beta = 5) via upfirdn ----
        static readonly Dictionary<(int, int, bool), double[]> filterCache = new Dictionary<(int, int, bool), double[]>();

        public static double[] Resample(double[] x, int p, int q, bool kaiserOnly)
        {
            int g = Gcd(p, q); p /= g; q /= g;
            double[] h;
            lock (filterCache)
            {
                if (!filterCache.TryGetValue((p, q, kaiserOnly), out h))
                {
                    int pqmax = Math.Max(p, q), L = 2 * 10 * pqmax + 1;
                    double fc = 1.0 / 2 / pqmax, M = (L - 1) / 2.0;
                    h = new double[L];
                    double sum = 0;
                    for (int i = 0; i < L; i++)
                    {
                        double nn = i - M;
                        double sinc = nn == 0 ? 1 : Math.Sin(Math.PI * 2 * fc * nn) / (Math.PI * 2 * fc * nn);
                        double kw = BesselI0(5 * Math.Sqrt(Math.Max(0, 1 - (nn / M) * (nn / M)))) / BesselI0(5);
                        h[i] = (kaiserOnly ? 1 : sinc) * kw;
                        sum += h[i];
                    }
                    for (int i = 0; i < L; i++) h[i] = p * h[i] / sum;
                    filterCache[(p, q, kaiserOnly)] = h;
                }
            }
            int Lh = h.Length;
            double lhalf = (Lh - 1) / 2.0;
            int nz = (int)Math.Floor(q - (lhalf % q));
            lhalf += nz;
            int delay = (int)Math.Floor(Math.Ceiling(lhalf) / q);
            int Lx = x.Length, Ly = (int)Math.Ceiling(Lx * (double)p / q);
            var y = new double[Ly];
            for (int m = 0; m < Ly; m++)
            {
                // output sample (m + delay) of upfirdn with the filter delayed by nz zeros
                long t = (long)(m + delay) * q;   // index in the upsampled, filtered signal
                double acc = 0;
                // y[t] = sum_i hpad[i] * xup[t - i], hpad[i] = h[i - nz]; xup nonzero only at multiples of p
                long iMin = Math.Max(0, t - (long)(Lx - 1) * p), iMax = Math.Min(t, nz + Lh - 1);
                for (long i = iMin; i <= iMax; i++)
                {
                    long u = t - i;
                    if (u % p != 0 || i < nz) continue;
                    acc += h[i - nz] * x[u / p];
                }
                y[m] = acc;
            }
            return y;
        }

        static int Gcd(int a, int b) { while (b != 0) { int t = a % b; a = b; b = t; } return a; }

        static double BesselI0(double x)
        {
            double sum = 1, term = 1, q = x * x / 4;
            for (int k = 1; k < 200; k++) { term *= q / (k * (double)k); sum += term; if (term < 1e-17 * sum) break; }
            return sum;
        }
    }
}
