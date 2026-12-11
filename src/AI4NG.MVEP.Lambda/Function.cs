using System.Diagnostics;
using System.Security.Cryptography;
using Amazon.DynamoDBv2;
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

        string? tableName = null;
        ClassifierArtifactKeys? artifactKeys = null;
        if (request.PersistClassifier)
        {
            ClassifierRepository.ValidateRequest(request);
            tableName = Environment.GetEnvironmentVariable("MVEP_CLASSIFIER_TABLE");
            if (string.IsNullOrWhiteSpace(tableName))
            {
                throw new InvalidOperationException(
                    "MVEP_CLASSIFIER_TABLE is not configured.");
            }

            var resultsBucket = Environment.GetEnvironmentVariable("MVEP_RESULTS_BUCKET");
            if (string.IsNullOrWhiteSpace(resultsBucket))
            {
                throw new InvalidOperationException(
                    "MVEP_RESULTS_BUCKET is not configured.");
            }

            artifactKeys = ClassifierArtifactRepository.GetKeys(
                resultsBucket, request);
        }

        var extension = Path.GetExtension(request.S3Key)
            .ToLowerInvariant();

        if (extension != ".zip" && extension != ".csv")
        {
            throw new ArgumentException(
                "Expected a ZIP or CSV file.");
        }

        string workingDirectory = Path.Combine(
            Path.GetTempPath(),
            Guid.NewGuid().ToString());

        Directory.CreateDirectory(workingDirectory);

        try
        {
            string inputPath = Path.Combine(
                workingDirectory,
                $"input{extension}");

            using (var response =
                await _s3Client.GetObjectAsync(
                    request.S3Bucket,
                    request.S3Key))
            {
                if (response.ContentLength > 100L * 1024 * 1024)
                {
                    throw new InvalidDataException(
                        "Input file exceeds maximum size.");
                }

                using var stream = File.Create(inputPath);

                await response.ResponseStream
                    .CopyToAsync(stream);
            }

            string csvPath;
            double fs;

            if (extension == ".zip")
            {
                csvPath = Path.Combine(
                    workingDirectory,
                    "data.csv");

                var metadata = SessionFileReader.Extract(
                    inputPath,
                    csvPath);

                if (request.PersistClassifier &&
                    !string.Equals(metadata.SessionName, request.SessionName,
                        StringComparison.Ordinal))
                {
                    throw new InvalidDataException(
                        "Session name does not match recording metadata.");
                }

                fs = metadata.Frequency;

                context.Logger.LogLine(
                    $"Session metadata loaded. Fs: {fs}");
            }
            else
            {
                csvPath = inputPath;
                fs = request.Fs;
            }

            if (fs != 125 && fs != 250)
            {
                throw new ArgumentException(
                    "Expected sampling frequency of 125 or 250 Hz.");
            }

            var settings = TrainingService.GameSettings(fs);

            var stopwatch = Stopwatch.StartNew();

            var result = TrainingService.Train(
                csvPath,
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

            if (request.PersistClassifier)
            {
                using var inputStream = File.OpenRead(inputPath);
                var inputSha256 = Convert.ToHexString(
                    await SHA256.HashDataAsync(inputStream));

                using var dynamoClient = new AmazonDynamoDBClient();
                var repository = new ClassifierRepository(
                    dynamoClient, tableName!);

                await repository.ReserveAsync(
                    request, result, inputSha256, artifactKeys!);

                var artifactRepository = new ClassifierArtifactRepository(_s3Client);
                await artifactRepository.SaveAsync(
                    result, artifactKeys!, workingDirectory);

                await repository.CompleteAsync(
                    request, inputSha256, artifactKeys!);

                context.Logger.LogLine(
                    $"Classifier {request.ClassifierId} and artifacts persisted.");
            }

            return result;
        }
        finally
        {
            if (Directory.Exists(workingDirectory))
            {
                Directory.Delete(
                    workingDirectory,
                    recursive: true);
            }
        }
    }
}
