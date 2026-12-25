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
/// Per-bone rest transform, game-legal local rotation/translation bounds, and learned
/// translation-to-rotation coupling matrix captured from a character's facial <c>.pap</c> corpus.
/// </summary>
public sealed record FaceRigBone
{
    [JsonPropertyName("name")]
    public string Name { get; init; } = string.Empty;

    [JsonPropertyName("parentIndex")]
    public int ParentIndex { get; init; } = -1;

    [JsonPropertyName("refTranslation")]
    public float[] RefTranslation { get; init; } = [0f, 0f, 0f];

    [JsonPropertyName("refRotation")]
    public float[] RefRotation { get; init; } = [0f, 0f, 0f, 1f];

    [JsonPropertyName("rotMin")]
    public float[] RotMin { get; init; } = [0f, 0f, 0f];

    [JsonPropertyName("rotMax")]
    public float[] RotMax { get; init; } = [0f, 0f, 0f];

    [JsonPropertyName("transMin")]
    public float[] TransMin { get; init; } = [0f, 0f, 0f];

    [JsonPropertyName("transMax")]
    public float[] TransMax { get; init; } = [0f, 0f, 0f];

    [JsonPropertyName("transToRot")]
    public float[] TransToRot { get; init; } = [0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f];
}

/// <summary>
/// Posegraph-style geometric face rig payload containing skeleton hierarchy, per-bone limits,
/// <c>tr_to_rot</c> linear coupling matrices, and extreme rotation frames (<c>close_l/r</c>,
/// <c>wide_l/r</c>, <c>squint_l/r</c>, <c>jaw</c>).
/// </summary>
public sealed record FaceRigData
{
    [JsonPropertyName("bones")]
    public List<FaceRigBone> Bones { get; init; } = [];

    [JsonPropertyName("extremes")]
    public Dictionary<string, List<BoneDeltaEntry>> Extremes { get; init; } = new(StringComparer.Ordinal);

    [JsonPropertyName("animationsSampled")]
    public int AnimationsSampled { get; init; }

    [JsonPropertyName("framesSampled")]
    public int FramesSampled { get; init; }

    [JsonPropertyName("skeletonPath")]
    public string SkeletonPath { get; init; } = string.Empty;
}

/// <summary>
/// JSON-serializable pose-delta profile keyed by canonical ARKit blendshape name,
/// optionally carrying a Posegraph-style geometric <see cref="FaceRigData"/> rig.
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

    [JsonPropertyName("faceRig")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public FaceRigData? FaceRig { get; init; }

    [JsonIgnore]
    public bool HasFaceRig => FaceRig is { Bones.Count: > 0 };
}
