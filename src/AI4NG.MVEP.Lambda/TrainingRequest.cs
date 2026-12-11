using System.Text.Json.Serialization;

namespace AI4NG.MVEP.Lambda;

public class TrainingRequest
{
    public string S3Bucket { get; set; } = "";
    public string S3Key { get; set; } = "";

    public double Fs { get; set; }

    public bool PersistClassifier { get; set; }

    [JsonNumberHandling(JsonNumberHandling.AllowReadingFromString)]
    public long? ClassifierId { get; set; }

    [JsonNumberHandling(JsonNumberHandling.AllowReadingFromString)]
    public long? SessionId { get; set; }

    public string? UserId { get; set; }
    public string? SessionName { get; set; }
    public string? TrainingJobId { get; set; }
}
