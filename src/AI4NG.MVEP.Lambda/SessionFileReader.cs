using System.IO.Compression;
using System.Text.Json;

namespace AI4NG.MVEP.Lambda;

public static class SessionFileReader
{
    public static SessionMetadata Extract(
        string zipPath,
        string csvPath)
    {
        using var archive = ZipFile.OpenRead(zipPath);

        var csvEntry = archive.GetEntry("data.csv")
            ?? throw new InvalidDataException(
                "Session ZIP does not contain data.csv.");

        var metadataEntry = archive.GetEntry("metadata.json")
            ?? throw new InvalidDataException(
                "Session ZIP does not contain metadata.json.");

        if (metadataEntry.Length > 1024 * 1024)
        {
            throw new InvalidDataException(
                "Metadata file exceeds maximum size.");
        }

        if (csvEntry.Length > 100 * 1024 * 1024)
        {
            throw new InvalidDataException(
                "EEG recording exceeds maximum size.");
        }

        SessionMetadata metadata;

        using (var stream = metadataEntry.Open())
        {
            metadata = JsonSerializer.Deserialize<SessionMetadata>(
                stream,
                new JsonSerializerOptions
                {
                    PropertyNameCaseInsensitive = true
                })
                ?? throw new InvalidDataException(
                    "Invalid session metadata.");
        }

        ValidateMetadata(metadata);

        csvEntry.ExtractToFile(csvPath, overwrite: true);

        return metadata;
    }

    private static void ValidateMetadata(
        SessionMetadata metadata)
    {
        if (metadata.Frequency != 125 &&
            metadata.Frequency != 250)
        {
            throw new InvalidDataException(
                $"Unsupported frequency: {metadata.Frequency}");
        }

        if (metadata.EEGChannels != 8)
        {
            throw new InvalidDataException(
                "Expected eight EEG channels.");
        }

        if (metadata.TriggerChannels != 1)
        {
            throw new InvalidDataException(
                "Expected one trigger channel.");
        }

        var sessionType = metadata.SessionType?.Trim();
        if (!string.Equals(sessionType, "MVEP", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(sessionType, "NeuroMVEP", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"Unexpected session type: {metadata.SessionType}");
        }
    }
}
