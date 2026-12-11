namespace AI4NG.MVEP.Lambda;

public sealed class SessionMetadata
{
    public string SessionName { get; set; } = "";

    public string SessionType { get; set; } = "";

    public string GameName { get; set; } = "";

    public double Frequency { get; set; }

    public int EEGChannels { get; set; }

    public int TriggerChannels { get; set; }

    public bool RunClassifier { get; set; }
}
