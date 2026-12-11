// MvepRealtimeProcessor.cs
// Realtime mVEP: feed it one amplifier sample at a time (the same rows the game logs to CSV) and it
// raises OnStimulusDetected with the predicted lane (1-5) once all flashes of a selection have been seen.
// It is the live counterpart of MvepOnline.Replay: samples are grouped into ChunkSamples-row blocks
// and passed to MvepOnlineClassifier, so a live run gives the same predictions a replay of the
// recorded CSV would give. No Unity dependency, so it can also be tested outside Unity.
//
// Sample layout (FlexEEG game): [0-7] EEG, [8] classifier output, [9] trigger.
//   trigger codes stimBase+1..+5 (11-15) = flashes of stimuli 1-5
//   trigger codes cueBase+1..+5  (51-55) = the game's cue for the next selection (used for scoring and,
//                                          with resetOnCue, to start a fresh selection)

using System;
using System.Collections.Generic;

namespace Mvep
{
    public class MvepRealtimeProcessor
    {
        /// <summary>Predicted stimulus 1-5 (0 if no stimulus could be scored).</summary>
        public event Action<int> OnStimulusDetected;
        /// <summary>Full prediction (scores per stimulus) and the cued target at that time (0 = none seen).</summary>
        public event Action<OnlinePrediction, int> OnPrediction;

        readonly MvepOnlineClassifier clf;
        readonly int trigIndex, stimBase, cueBase, chunk;
        readonly bool resetOnCue;
        readonly List<double[]> rows = new List<double[]>();
        readonly List<int> codes = new List<int>();
        readonly object gate = new object();
        int prevCue;

        public OnlineModel Model { get; }
        public int CuedTarget { get; private set; }
        public OnlinePrediction LastPrediction { get; private set; }
        public int Predictions { get; private set; }
        public int Scored { get; private set; }     // predictions made while a cue was known
        public int Correct { get; private set; }
        public long SamplesReceived { get; private set; }

        /// <param name="trigIndex">0-based index of the trigger in each sample (FlexEEG game: 9).</param>
        /// <param name="stimBase">Flash codes stimBase+1..+5 are stimuli 1-5 (game: 10).</param>
        /// <param name="cueBase">Cue codes cueBase+1..+5 give the next selection's target (game: 50); -1 = none.</param>
        /// <param name="resetOnCue">Start counting flashes afresh at each cue.</param>
        public MvepRealtimeProcessor(OnlineModel model, OnlineSettings settings = null, int trigIndex = 9,
                                     int stimBase = 10, int cueBase = 50, bool resetOnCue = true)
        {
            Model = model;
            settings = settings ?? new OnlineSettings();
            clf = new MvepOnlineClassifier(model, settings);
            this.trigIndex = trigIndex;
            this.stimBase = stimBase;
            this.cueBase = cueBase;
            this.resetOnCue = resetOnCue;
            chunk = Math.Max(1, settings.ChunkSamples);
        }

        public OnlinePrediction AddSample(float[] sample)
        {
            if (sample == null) return null;
            var row = new double[sample.Length];
            for (int i = 0; i < sample.Length; i++) row[i] = sample[i];
            return AddRow(row);
        }

        public OnlinePrediction AddSample(double[] sample) => sample == null ? null : AddRow((double[])sample.Clone());

        /// <summary>Forgets the flashes counted so far (e.g. when a trial is aborted).</summary>
        public void ResetTrial()
        {
            lock (gate) clf.ResetTrial();
        }

        OnlinePrediction AddRow(double[] row)
        {
            OnlinePrediction p = null;
            int cued;
            lock (gate)
            {
                SamplesReceived++;
                double v = trigIndex < row.Length ? row[trigIndex] : 0;
                if (cueBase >= 0)
                {
                    int cue = MvepTrainer.StimCode(v, cueBase);
                    if (cue != 0 && cue != prevCue)
                    {
                        CuedTarget = cue;
                        if (resetOnCue) clf.ResetTrial();
                    }
                    prevCue = cue;
                }
                rows.Add(row);
                codes.Add(MvepTrainer.StimCode(v, stimBase));
                if (rows.Count < chunk) return null;

                p = clf.PushRows(rows, codes);
                rows.Clear();
                codes.Clear();
                if (p == null) return null;

                cued = CuedTarget;
                LastPrediction = p;
                Predictions++;
                if (cued > 0) { Scored++; if (p.Predicted == cued) Correct++; }
            }
            // raised outside the lock so handlers can call back in safely
            OnPrediction?.Invoke(p, cued);
            OnStimulusDetected?.Invoke(p.Predicted);
            return p;
        }
    }
}
