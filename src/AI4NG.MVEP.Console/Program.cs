using System.Globalization;
using AI4NG.MVEP.Core;
using Mvep;

try
{
    if (args.Length == 0 || args[0] is "--help" or "-h")
    {
        System.Console.WriteLine("""
        AI4NG.MVEP — Attempt4 training wrapper
        train --input data.csv --fs 250 [--output classifier.json] [--pm classifier_PM.csv]
              [--channels 3,4,5,6,7] [--trigger-column 9] [--stim-base 10] [--cue-base 50]
              [--label-column -1] [--target-order 1,2,3,4,5] [--trial-gap 1.5]
              [--best-channels 3] [--flashes 5] [--average 5]
              [--filter-across-channels true] [--kaiser-only-resample false]
              [--reference-pm original_PM.csv] [--atol 1e-10] [--rtol 1e-8]
        Input EEG and trigger columns are zero-based. Exported model channels are one-based.
        The reference PM, if given, is compared for channel order, fs, ctype, weights and LOO (if present).
        """);
        return 0;
    }
    if (args[0] != "train" || (args.Length - 1) % 2 != 0)
        throw new ArgumentException("Use train followed by --name value pairs.");
    var allowed = new HashSet<string> { "input", "fs", "output", "pm", "channels", "trigger-column", "stim-base", "cue-base", "label-column", "target-order", "trial-gap", "best-channels", "flashes", "average", "filter-across-channels", "kaiser-only-resample", "reference-pm", "atol", "rtol" };
    var options = new Dictionary<string, string>(StringComparer.Ordinal);
    for (int i = 1; i < args.Length; i += 2)
    {
        if (!args[i].StartsWith("--") || !allowed.Contains(args[i][2..]) || !options.TryAdd(args[i][2..], args[i+1]))
            throw new ArgumentException($"Unknown or repeated option: {args[i]}");
    }
    string Required(string k) => options.TryGetValue(k, out var v) ? v : throw new ArgumentException($"Missing --{k}.");
    string Get(string k, string v) => options.GetValueOrDefault(k, v);
    double D(string s) => double.Parse(s, CultureInfo.InvariantCulture);
    int I(string s) => int.Parse(s, CultureInfo.InvariantCulture);
    int[] Ints(string s) => s.Split(',').Select(I).ToArray();
    var input = Required("input");
    var settings = TrainingService.GameSettings(D(Required("fs")));
    settings.EegColumns = Ints(Get("channels", "3,4,5,6,7"));
    settings.TrigColumn = I(Get("trigger-column", "9"));
    settings.StimBase = I(Get("stim-base", "10"));
    settings.CueBase = I(Get("cue-base", "50"));
    settings.LabelColumn = I(Get("label-column", "-1"));
    settings.TargetOrder = options.TryGetValue("target-order", out var order) ? Ints(order) : null;
    settings.TrialGapSeconds = D(Get("trial-gap", "1.5"));
    settings.NumBestChannels = I(Get("best-channels", "3"));
    settings.FlashesPerStimulus = I(Get("flashes", "5"));
    settings.AvOver = I(Get("average", "5"));
    settings.FilterAcrossChannels = bool.Parse(Get("filter-across-channels", "true"));
    settings.KaiserOnlyResample = bool.Parse(Get("kaiser-only-resample", "false"));
    string jsonPath = Get("output", "classifier.json");
    string pmPath = Get("pm", Path.Combine(Path.GetDirectoryName(jsonPath) ?? "", Path.GetFileNameWithoutExtension(jsonPath) + "_PM.csv"));
    var paths = new[] { input, jsonPath, pmPath }.Select(Path.GetFullPath).ToList();
    if (options.TryGetValue("reference-pm", out var refPath)) paths.Add(Path.GetFullPath(refPath));
    if (paths.Distinct(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal).Count() != paths.Count)
        throw new ArgumentException("Input, reference and output paths must be distinct.");
    var watch = System.Diagnostics.Stopwatch.StartNew();
    var output = TrainingService.Train(input, settings);
    watch.Stop();
    TrainingService.Save(output, jsonPath, pmPath);
    System.Console.WriteLine($"Selections: {output.Metrics.Selections}; channels: [{string.Join(",", output.Parameters.Channels)}]; coefficients: {output.Parameters.Weights.Length}");
    System.Console.WriteLine($"Legacy binary LOO: {output.Metrics.BinaryLooAccuracy:P4}; elapsed: {watch.Elapsed.TotalSeconds:F3}s");
    System.Console.WriteLine($"JSON: {jsonPath}\nPM: {pmPath}");
    if (refPath is not null)
    {
        var reference = OnlineModel.Load(refPath);
        double atol = D(Get("atol", "1e-10")), rtol = D(Get("rtol", "1e-8"));
        if (!double.IsFinite(atol) || !double.IsFinite(rtol) || atol < 0 || rtol < 0) throw new ArgumentException("Invalid tolerances.");
        bool Near(double a, double b) => double.IsFinite(a) && double.IsFinite(b) && Math.Abs(a-b) <= atol + rtol*Math.Abs(b);
        var actual = TrainingService.ToOnlineModel(output);
        bool channelsMatch = actual.Chan.SequenceEqual(reference.Chan);
        bool weightsMatch = actual.Weights.Length == reference.Weights.Length && actual.Weights.Zip(reference.Weights).All(p => Near(p.First, p.Second));
        bool fsMatch = actual.Fs == reference.Fs, typeMatch = actual.CType == reference.CType;
        var looLine = File.ReadLines(refPath).FirstOrDefault(l => l.StartsWith("looacc,", StringComparison.OrdinalIgnoreCase));
        bool looMatch = looLine is null || Near(output.Metrics.BinaryLooAccuracy * 100, D(looLine.Split(',')[1]));
        System.Console.WriteLine($"Parity: channels={channelsMatch}, weights={weightsMatch}, fs={fsMatch}, ctype={typeMatch}, loo={(looLine is null ? "not supplied" : looMatch.ToString())}");
        if (actual.Weights.Length == reference.Weights.Length)
            System.Console.WriteLine($"Max absolute weight difference: {actual.Weights.Zip(reference.Weights).Max(p => Math.Abs(p.First-p.Second)):G17}");
        return channelsMatch && weightsMatch && fsMatch && typeMatch && looMatch ? 0 : 2;
    }
    return 0;
}
catch (Exception ex)
{
    System.Console.Error.WriteLine($"Training failed: {ex.Message}");
    return 1;
}
