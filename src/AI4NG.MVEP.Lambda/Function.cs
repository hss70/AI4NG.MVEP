using System.Diagnostics;
using Amazon.Lambda.Core;
using Amazon.S3;
using AI4NG.MVEP.Core;

[assembly: LambdaSerializer(
    typeof(Amazon.Lambda.Serialization.SystemTextJson
        .DefaultLambdaJsonSerializer))]

namespace AI4NG.MVEP.Lambda;

public class Function
{
    private readonly IAmazonS3 _s3Client;

    public Function()
    {
        _s3Client = new AmazonS3Client();
    }

    public async Task<TrainingOutput> FunctionHandler(
        TrainingRequest request,
        ILambdaContext context)
    {
        if (string.IsNullOrWhiteSpace(request.S3Bucket) ||
            string.IsNullOrWhiteSpace(request.S3Key))
        {
            throw new ArgumentException(
                "S3 bucket and key are required.");
        }

        if (request.Fs != 125 && request.Fs != 250)
        {
            throw new ArgumentException(
                "Expected sampling frequency of 125 or 250 Hz.");
        }

        string localPath = Path.Combine(
            Path.GetTempPath(),
            $"{Guid.NewGuid()}.csv");

        try
        {
            using var response =
                await _s3Client.GetObjectAsync(
                    request.S3Bucket,
                    request.S3Key);

            using (var stream = File.Create(localPath))
            {
                await response.ResponseStream
                    .CopyToAsync(stream);
            }

            var settings =
                TrainingService.GameSettings(request.Fs);

            var stopwatch = Stopwatch.StartNew();

            var result = TrainingService.Train(
                localPath,
                settings);

            stopwatch.Stop();

            context.Logger.LogLine(
                $"Training completed in " +
                $"{stopwatch.Elapsed.TotalSeconds:F3}s");

            context.Logger.LogLine(
                $"Selections: {result.Metrics.Selections}");

            context.Logger.LogLine(
                $"Channels: " +
                $"{string.Join(",", result.Parameters.Channels)}");

            return result;
        }
        finally
        {
            if (File.Exists(localPath))
            {
                File.Delete(localPath);
            }
        }
    }
}