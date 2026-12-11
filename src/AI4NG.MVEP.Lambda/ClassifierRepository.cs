using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Amazon.DynamoDBv2;
using Amazon.DynamoDBv2.Model;
using AI4NG.MVEP.Core;

namespace AI4NG.MVEP.Lambda;

public sealed class ClassifierRepository
{
    // Keep numeric identifiers safe for the existing JavaScript pipeline.
    private const long MaxSafeInteger = 9007199254740991L;

    private readonly IAmazonDynamoDB _client;
    private readonly string _tableName;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public ClassifierRepository(IAmazonDynamoDB client, string tableName)
    {
        _client = client;
        _tableName = tableName;
    }

    public static void ValidateRequest(TrainingRequest request)
    {
        if (request.ClassifierId is not long classifierId ||
            classifierId <= 0 || classifierId > MaxSafeInteger ||
            request.SessionId is not long sessionId ||
            sessionId < 0 || sessionId > MaxSafeInteger ||
            string.IsNullOrWhiteSpace(request.UserId) ||
            string.IsNullOrWhiteSpace(request.SessionName) ||
            string.IsNullOrWhiteSpace(request.TrainingJobId))
        {
            throw new ArgumentException(
                "Persistence requires stable numeric classifierId and sessionId, " +
                "userId, sessionName and trainingJobId.");
        }
    }

    public async Task ReserveAsync(
        TrainingRequest request,
        TrainingOutput output,
        string inputSha256,
        ClassifierArtifactKeys keys)
    {
        ValidateRequest(request);

        var item = new Dictionary<string, AttributeValue>
        {
            ["classifierId"] = Number(request.ClassifierId!.Value),
            ["sessionId"] = Number(request.SessionId!.Value),
            ["userId"] = new() { S = request.UserId! },
            ["sessionName"] = new() { S = request.SessionName! },
            ["timestamp"] = Number(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()),
            ["paradigm"] = new() { S = output.Paradigm },
            ["schemaVersion"] = Number(output.SchemaVersion),
            ["algorithmVersion"] = new() { S = output.AlgorithmVersion },
            ["mvep"] = ToAttribute(JsonSerializer.SerializeToElement(
                output.Parameters, JsonOptions)),
            ["metrics"] = ToAttribute(JsonSerializer.SerializeToElement(
                output.Metrics, JsonOptions)),
            ["inputS3Bucket"] = new() { S = request.S3Bucket },
            ["inputS3Key"] = new() { S = request.S3Key },
            ["inputSha256"] = new() { S = inputSha256 },
            ["trainingJobId"] = new() { S = request.TrainingJobId! },
            ["artifactStatus"] = new() { S = "PENDING" },
            ["artifactBucket"] = new() { S = keys.Bucket },
            ["s3Key"] = new() { S = keys.JsonKey },
            ["pmS3Key"] = new() { S = keys.PmKey },
            ["fileName"] = new() { S = "classifier.json" }
        };

        try
        {
            await _client.PutItemAsync(new PutItemRequest
            {
                TableName = _tableName,
                Item = item,
                ConditionExpression = "attribute_not_exists(classifierId)"
            });
        }
        catch (ConditionalCheckFailedException)
        {
            // A retry must reuse the same upstream classifier ID.
            var response = await _client.GetItemAsync(new GetItemRequest
            {
                TableName = _tableName,
                Key = new Dictionary<string, AttributeValue>
                {
                    ["classifierId"] = item["classifierId"]
                },
                ConsistentRead = true
            });

            var existing = response.Item;
            string[] identityFields =
            {
                "classifierId", "sessionId", "userId", "sessionName",
                "paradigm", "schemaVersion", "algorithmVersion",
                "inputS3Bucket", "inputS3Key", "inputSha256", "trainingJobId"
            };

            if (existing is null ||
                identityFields.Any(name =>
                    !existing.TryGetValue(name, out var value) ||
                    value.S != item[name].S ||
                    value.N != item[name].N) ||
                !existing.TryGetValue("mvep", out var model) ||
                !Equivalent(model, item["mvep"]) ||
                !existing.TryGetValue("metrics", out var metrics) ||
                !Equivalent(metrics, item["metrics"]) ||
                new[] { "artifactBucket", "s3Key", "pmS3Key", "fileName" }
                    .Any(name => existing.TryGetValue(name, out var stored) &&
                        stored.S != item[name].S))
            {
                throw new InvalidOperationException(
                    "Classifier ID is already assigned to a different training job.");
            }

            // Identical logical job: keep the original item and timestamp.
            // Older records without artifact keys can be completed in place.
        }
    }

    public async Task CompleteAsync(
        TrainingRequest request,
        string inputSha256,
        ClassifierArtifactKeys keys)
    {
        // Publish completion only after both artifacts exist. Never replace
        // the model, metrics, or original timestamp.
        await _client.UpdateItemAsync(new UpdateItemRequest
        {
            TableName = _tableName,
            Key = new Dictionary<string, AttributeValue>
            {
                ["classifierId"] = Number(request.ClassifierId!.Value)
            },
            UpdateExpression =
                "SET artifactStatus = :complete, artifactBucket = :bucket, " +
                "s3Key = :json, pmS3Key = :pm, fileName = :file",
            ConditionExpression =
                "trainingJobId = :job AND inputSha256 = :hash AND " +
                "userId = :user AND sessionId = :session AND sessionName = :name AND " +
                "(attribute_not_exists(artifactBucket) OR artifactBucket = :bucket) AND " +
                "(attribute_not_exists(s3Key) OR s3Key = :json) AND " +
                "(attribute_not_exists(pmS3Key) OR pmS3Key = :pm) AND " +
                "(attribute_not_exists(fileName) OR fileName = :file)",
            ExpressionAttributeValues = new Dictionary<string, AttributeValue>
            {
                [":complete"] = new() { S = "COMPLETE" },
                [":bucket"] = new() { S = keys.Bucket },
                [":json"] = new() { S = keys.JsonKey },
                [":pm"] = new() { S = keys.PmKey },
                [":file"] = new() { S = "classifier.json" },
                [":job"] = new() { S = request.TrainingJobId! },
                [":hash"] = new() { S = inputSha256 },
                [":user"] = new() { S = request.UserId! },
                [":session"] = Number(request.SessionId!.Value),
                [":name"] = new() { S = request.SessionName! }
            }
        });
    }

    private static bool Equivalent(AttributeValue actual, AttributeValue expected)
    {
        // DynamoDB can normalise number strings. Compare numeric values,
        // not their textual representation, while preserving list order.
        if (expected.N is not null)
        {
            return actual.N is not null &&
                double.TryParse(actual.N, NumberStyles.Float,
                    CultureInfo.InvariantCulture, out var actualNumber) &&
                double.TryParse(expected.N, NumberStyles.Float,
                    CultureInfo.InvariantCulture, out var expectedNumber) &&
                actualNumber == expectedNumber;
        }

        if (expected.S is not null)
        {
            return actual.S == expected.S;
        }

        if (expected.M is not null)
        {
            return actual.M is not null &&
                actual.M.Count == expected.M.Count &&
                expected.M.All(pair =>
                    actual.M.TryGetValue(pair.Key, out var value) &&
                    Equivalent(value, pair.Value));
        }

        if (expected.L is not null)
        {
            return actual.L is not null &&
                actual.L.Count == expected.L.Count &&
                expected.L.Select((value, i) =>
                    Equivalent(actual.L[i], value)).All(match => match);
        }

        return actual.N is null && actual.S is null &&
            actual.M is null && actual.L is null &&
            actual.BOOL == expected.BOOL;
    }

    private static AttributeValue Number(long value) =>
        new() { N = value.ToString(CultureInfo.InvariantCulture) };

    private static AttributeValue ToAttribute(JsonElement element) =>
        element.ValueKind switch
        {
            JsonValueKind.Object => new AttributeValue
            {
                M = element.EnumerateObject().ToDictionary(
                    p => p.Name, p => ToAttribute(p.Value))
            },
            JsonValueKind.Array => new AttributeValue
            {
                L = element.EnumerateArray().Select(ToAttribute).ToList()
            },
            JsonValueKind.Number => new AttributeValue { N = element.GetRawText() },
            JsonValueKind.String => new AttributeValue { S = element.GetString() },
            JsonValueKind.True => new AttributeValue { BOOL = true },
            JsonValueKind.False => new AttributeValue { BOOL = false },
            _ => throw new InvalidDataException(
                $"Unsupported classifier attribute: {element.ValueKind}")
        };
}
