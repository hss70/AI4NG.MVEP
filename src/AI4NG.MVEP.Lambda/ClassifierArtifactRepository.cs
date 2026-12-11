using System.Globalization;
using System.Net;
using System.Security.Cryptography;
using Amazon.S3;
using Amazon.S3.Model;
using AI4NG.MVEP.Core;

namespace AI4NG.MVEP.Lambda;

public sealed record ClassifierArtifactKeys(
    string Bucket, string JsonKey, string PmKey);

public sealed class ClassifierArtifactRepository
{
    private readonly IAmazonS3 _client;

    public ClassifierArtifactRepository(IAmazonS3 client)
    {
        _client = client;
    }

    public static ClassifierArtifactKeys GetKeys(
        string bucket, TrainingRequest request)
    {
        ClassifierRepository.ValidateRequest(request);
        var prefix = "results/mvep/" +
            EncodeSegment(request.UserId!) + "/" +
            EncodeSegment(request.SessionName!) + "/" +
            request.ClassifierId!.Value.ToString(CultureInfo.InvariantCulture);

        if (System.Text.Encoding.UTF8.GetByteCount(prefix + "/classifier.json") > 1024)
        {
            throw new ArgumentException("Classifier artifact key exceeds the S3 key limit.");
        }

        return new ClassifierArtifactKeys(
            bucket, prefix + "/classifier.json", prefix + "/PM.csv");
    }

    public async Task SaveAsync(
        TrainingOutput output,
        ClassifierArtifactKeys keys,
        string workingDirectory)
    {
        var jsonPath = Path.Combine(workingDirectory, "classifier.json");
        var pmPath = Path.Combine(workingDirectory, "PM.csv");

        TrainingService.Save(output, jsonPath, pmPath);

        await PutIfAbsentAsync(keys.Bucket, keys.JsonKey, jsonPath, "application/json");
        await PutIfAbsentAsync(keys.Bucket, keys.PmKey, pmPath, "text/csv");
    }

    private async Task PutIfAbsentAsync(
        string bucket, string key, string path, string contentType)
    {
        try
        {
            await _client.PutObjectAsync(new PutObjectRequest
            {
                BucketName = bucket,
                Key = key,
                FilePath = path,
                ContentType = contentType,
                IfNoneMatch = "*"
            });
        }
        catch (AmazonS3Exception ex)
            when (ex.StatusCode == HttpStatusCode.PreconditionFailed)
        {
            // An earlier invocation may have uploaded this artifact.
            // Never overwrite it; verify its actual bytes instead.
            using var local = File.OpenRead(path);
            using var existing = await _client.GetObjectAsync(bucket, key);
            var expectedHash = await SHA256.HashDataAsync(local);
            var actualHash = await SHA256.HashDataAsync(existing.ResponseStream);

            if (!CryptographicOperations.FixedTimeEquals(expectedHash, actualHash))
            {
                throw new InvalidOperationException(
                    "An existing classifier artifact has different content.", ex);
            }
        }
        // Other errors, including S3 conditional-write conflicts (409),
        // propagate so the orchestrator can retry transient failures.
    }

    private static string EncodeSegment(string value)
    {
        if (string.IsNullOrWhiteSpace(value) || value == "." || value == "..")
        {
            throw new ArgumentException("Invalid classifier artifact path segment.");
        }

        return Uri.EscapeDataString(value);
    }
}
