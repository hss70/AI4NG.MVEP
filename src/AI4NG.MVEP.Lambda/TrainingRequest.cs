namespace AI4NG.MVEP.Lambda;

public class TrainingRequest
{
    public string S3Bucket { get; set; } = "";
    public string S3Key { get; set; } = "";

    public double Fs { get; set; }
}