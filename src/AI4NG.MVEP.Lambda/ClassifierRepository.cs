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

    public async Task SaveAsync(
        TrainingRequest request,
        TrainingOutput output,
        string inputSha256)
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
            ["trainingJobId"] = new() { S = request.TrainingJobId! }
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
                model.M is null ||
                !model.M.TryGetValue("fs", out var storedFs) ||
                storedFs.N != item["mvep"].M["fs"].N)
            {
                throw new InvalidOperationException(
                    "Classifier ID is already assigned to a different training job.");
            }

            // Identical logical job: keep the original item and timestamp.
        }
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
