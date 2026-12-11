#nullable enable annotations
using System.Text.Json;
using Mvep;

namespace AI4NG.MVEP.Core;

// Thin host-independent adapter. The five Legacy files are unmodified.
public sealed record TrainingOutput(
    string Paradigm, int SchemaVersion, string AlgorithmVersion,
    ModelParameters Parameters, TrainingMetrics Metrics);
public sealed record ModelParameters(
    int[] Channels, double[] Weights, int CType, double Fs,
    int[] EegColumns, int TriggerColumn, int StimBase, int CueBase,
    int LabelColumn, int[]? TargetOrder, double TrialGapSeconds,
    int FlashesPerStimulus, int AveragingCount, int NumBestChannels,
    bool FilterAcrossChannels, bool KaiserOnlyResample);
public sealed record TrainingMetrics(double BinaryLooAccuracy,
    double[] LooPerChannel, int Selections, int[] TargetsUsed);

public static class TrainingService
{
    public static TrainerSettings GameSettings(double fs) => new()
    {
        Fs = fs, EegColumns = new[] { 3, 4, 5, 6, 7 }, TrigColumn = 9,
        StimBase = 10, CueBase = 50, LabelColumn = -1, TrialGapSeconds = 1.5,
        FlashesPerStimulus = 5, AvOver = 5, NumBestChannels = 3,
        FilterAcrossChannels = true, KaiserOnlyResample = false
    };

    public static TrainingOutput Train(string csvPath, TrainerSettings settings)
    {
        var columns = settings.EegColumns ?? Enumerable.Range(0, settings.NumEegChannels).ToArray();
        if (!double.IsFinite(settings.Fs) || settings.Fs != Math.Round(settings.Fs) || settings.Fs <= 20 ||
            columns.Length == 0 || columns.Any(c => c < 0 || c == settings.TrigColumn || c == settings.LabelColumn) ||
            columns.Distinct().Count() != columns.Length || settings.TrigColumn < 0 || settings.LabelColumn < -1 ||
            settings.NumBestChannels < 1 || settings.NumBestChannels > columns.Length ||
            settings.FlashesPerStimulus < 1 || settings.AvOver < 1 ||
            !double.IsFinite(settings.TrialGapSeconds) || settings.TrialGapSeconds <= 0)
            throw new ArgumentException("Invalid training configuration.");
        var rows = MvepPredictor.LoadCsv(csvPath);
        int maxCol = Math.Max(columns.Max(), Math.Max(settings.TrigColumn, settings.LabelColumn));
        if (rows.Length == 0 || rows.Any(r => r.Length <= maxCol || r.Any(v => !double.IsFinite(v))))
            throw new InvalidDataException("Empty CSV, missing required columns or non-finite EEG values.");
        var result = MvepTrainer.Train(rows, settings);
        if (result.Selections <= 0 || result.Model.Chan.Length != settings.NumBestChannels ||
            result.Model.Weights.Length != 1 + 9 * result.Model.Chan.Length ||
            result.Model.Weights.Any(w => !double.IsFinite(w)) ||
            !double.IsFinite(result.LooAccuracy) || result.LooPerChannel.Any(a => !double.IsFinite(a)))
            throw new InvalidDataException("Training produced an invalid model or accuracy. Check data and covariance.");
        return new TrainingOutput("MVEP", 1, "attempt4-ld2-v1",
            new ModelParameters(result.Model.Chan, result.Model.Weights, result.Model.CType, result.Model.Fs,
                columns, settings.TrigColumn, settings.StimBase, settings.CueBase, settings.LabelColumn,
                settings.TargetOrder, settings.TrialGapSeconds, settings.FlashesPerStimulus, settings.AvOver,
                settings.NumBestChannels, settings.FilterAcrossChannels, settings.KaiserOnlyResample),
            new TrainingMetrics(result.LooAccuracy, result.LooPerChannel, result.Selections, result.TargetsUsed));
    }

    public static OnlineModel ToOnlineModel(TrainingOutput output) => new()
    {
        Chan = output.Parameters.Channels, Weights = output.Parameters.Weights,
        CType = output.Parameters.CType, Fs = output.Parameters.Fs
    };

    public static void Save(TrainingOutput output, string jsonPath, string pmPath)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(jsonPath))!);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(pmPath))!);
        File.WriteAllText(jsonPath, JsonSerializer.Serialize(output, new JsonSerializerOptions
        {
            WriteIndented = true, PropertyNamingPolicy = JsonNamingPolicy.CamelCase
        }));
        ToOnlineModel(output).Save(pmPath, output.Metrics.BinaryLooAccuracy);
    }
}
