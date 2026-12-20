using System.Text.Json.Serialization;

namespace XivFaceCap.Core.Profiles;

/// <summary>
/// Serialized local bone transform delta entry inside a <see cref="RigPoseProfile"/>.
/// </summary>
public sealed record BoneDeltaEntry
{
    [JsonPropertyName("boneName")]
    public string BoneName { get; init; } = string.Empty;

    [JsonPropertyName("translation")]
    public float[] Translation { get; init; } = [0f, 0f, 0f];

    [JsonPropertyName("rotation")]
    public float[] Rotation { get; init; } = [0f, 0f, 0f, 1f];
}

/// <summary>
/// JSON-serializable pose-delta profile keyed by canonical ARKit blendshape name.
/// </summary>
public sealed record RigPoseProfile
{
    public const int CurrentSchemaVersion = 1;

    [JsonPropertyName("schemaVersion")]
    public int SchemaVersion { get; init; } = CurrentSchemaVersion;

    [JsonPropertyName("id")]
    public string Id { get; init; } = string.Empty;

    [JsonPropertyName("name")]
    public string Name { get; init; } = string.Empty;

    [JsonPropertyName("raceId")]
    public byte RaceId { get; init; }

    [JsonPropertyName("tribeId")]
    public byte TribeId { get; init; }

    [JsonPropertyName("gender")]
    public byte Gender { get; init; }

    [JsonPropertyName("headId")]
    public byte HeadId { get; init; }

    [JsonPropertyName("referenceHeadScale")]
    public float ReferenceHeadScale { get; init; } = 1.0f;

    [JsonPropertyName("source")]
    public string Source { get; init; } = "template";

    [JsonPropertyName("createdUtc")]
    public DateTimeOffset CreatedUtc { get; init; } = DateTimeOffset.UtcNow;

    [JsonPropertyName("entries")]
    public Dictionary<string, List<BoneDeltaEntry>> Entries { get; init; } = new(StringComparer.Ordinal);
}
